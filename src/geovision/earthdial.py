"""A second opinion in words on remote sensing imagery with EarthDial, through edcl.

edcl is a separate package (sources: https://github.com/YannChemin/earthdial_opencl):
a C + OpenCL port of EarthDial (Dudhane et al., CVPR 2025; InternViT-300M image
encoder and Phi-3-mini language model), installed by the user before geovision
uses it. geovision only finds it, runs it and reads its JSON; it never installs
it and never lets it download weights: every run passes ``--no-download`` and
sets ``EDCL_OFFLINE=1``, so a missing variant is reported, not fetched. There is
no PyTorch fallback. edcl reports its own progress to MetaMonitor
(https://github.com/YannChemin/MetaMonitor).

Command: ``edcl -m RGB|MS -i <image> [-i <after>] -t <task> [-q <question>]
-f json --no-download``. The JSON holds ``answer``, ``timings`` (vit, prefill,
decode, tokens_per_s), ``device``, ``profile``, ``tiles`` and ``boxes`` (each
with ``label``, ``pixels`` corners and, for a georeferenced image, ``map`` and
``lonlat`` corners).

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from shutil import which

from .util import CACHE_DIR

ENABLE = (
    "install the edcl packages (sources: https://github.com/YannChemin/earthdial_opencl), "
    "then convert the weights already in ~/models/earthdial with 'edcl convert' "
    "(geovision never downloads them)"
)
TASKS = ("caption", "grounding", "refer", "identify", "classify", "vqa", "changedet", "treeclassify", "uhi")
# Tasks edcl runs only with a question: the question itself (vqa), the object
# (refer, identify) or, as in EarthDial's evaluation, the closed set of classes
# to choose from (classify, changedet, treeclassify, uhi).
NEEDS_QUESTION = {"vqa", "refer", "identify", "classify", "changedet", "treeclassify", "uhi"}
HINTS = {
    "classify": "give the classes to choose from, e.g. 'Classify the image in one of: forest, river, farmland, residential'",
    "changedet": "ask a closed question, e.g. 'Which disaster occurred? Options: flood, fire, earthquake, none'",
    "refer": "name the object, e.g. 'the airplane'; for boxes, task grounding is more reliable",
}
# Multispectral normalisations edcl knows; the MS model needs one of them.
MS_NORMS = ("s2_l2a", "s2_norm", "l8_norm", "rgbm_norm", "tree_norm", "s1")


def exe() -> str | None:
    """The edcl command: GEOVISION_EDCL, else edcl on PATH."""
    return os.environ.get("GEOVISION_EDCL") or which("edcl")


def _env() -> dict:
    return {**os.environ, "EDCL_OFFLINE": "1"}


def _info(command: str) -> dict | None:
    """``edcl info --json``: version and the state of each variant and weight format."""
    try:
        r = subprocess.run([command, "info", "--json"], capture_output=True, text=True, timeout=60, check=False, env=_env())
        return json.loads(r.stdout) if r.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def variants(info: dict | None) -> dict[str, list[str]]:
    """Variants with converted weights, e.g. {"RGB": ["q8", "bf16"], "MS": ["q8"]}."""
    out: dict[str, list[str]] = {}
    for key, state in ((info or {}).get("weights") or {}).items():
        name, _, fmt = key.rpartition("-")
        if name and state == "present":
            out.setdefault(name, []).append(fmt)
    return out


def status() -> dict:
    e = exe()
    info = _info(e) if e else None
    v = variants(info)
    return {
        "ready": bool(e and v),
        "command": e,
        "version": (info or {}).get("version"),
        "variants": v,
        "unconverted": sorted(k for k, s in ((info or {}).get("weights") or {}).items() if s == "unconverted"),
        "enable": ENABLE,
    }


def _band_count(path: Path) -> int | None:
    from osgeo import gdal

    ds = gdal.Open(str(path))
    return ds.RasterCount if ds is not None else None


def pixel_size_m(path: Path) -> float | None:
    """Ground pixel size in metres, from the geotransform (None without georeferencing)."""
    from osgeo import gdal, osr

    ds = gdal.Open(str(path))
    gt = ds.GetGeoTransform(can_return_null=True) if ds is not None else None
    if not gt or not ds.GetProjection():
        return None
    size = (abs(gt[1]) * abs(gt[5])) ** 0.5
    srs = osr.SpatialReference(wkt=ds.GetProjection())
    if srs.IsGeographic():
        size *= 111_320.0  # Degrees to metres, at the scale of a pixel.
    elif srs.GetLinearUnits():
        size *= srs.GetLinearUnits()
    return size


def rgb_sensor(path: Path, task: str) -> str | None:
    """EarthDial's RGB sensor token for the pixel size: [s2_rgb_10] near 10 m, [l8_rgb_30] near
    30 m; None (edcl's default, [hr_rgb_0.5]) for fine or ungeoreferenced imagery and for change pairs."""
    gsd = pixel_size_m(path)
    if gsd is None or task == "changedet" or gsd < 5:
        return None
    return "s2_rgb_10" if gsd < 20 else "l8_rgb_30"


def _cache_path(paths: list[Path], key: str) -> Path:
    parts = [key]
    for p in paths:
        st = p.stat()
        parts.append(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}")
    return CACHE_DIR / "earthdial" / hashlib.sha1("|".join(parts).encode()).hexdigest()[:16] / "answer.json"


def _boxes(raw: list) -> list[dict]:
    """Boxes as geovision reports them: label, pixel corners, WGS84 corners when georeferenced."""
    out = []
    for b in raw or []:
        box = {"label": b.get("label") or None, "image": b.get("image", 0), "pixels": b.get("pixels")}
        if b.get("oriented"):
            box["angle"] = b.get("angle")
        if b.get("lonlat"):
            box["lonlat"] = b["lonlat"]
        out.append(box)
    return out


def ask(
    path: Path,
    task: str = "caption",
    question: str | None = None,
    after: Path | None = None,
    bands: list[int] | None = None,
    norm: str | None = None,
    max_new_tokens: int = 60,
    weights: str | None = None,
    timeout: int = 1800,
) -> dict:
    """Ask EarthDial about an image (or a before/after pair); cached per file, task and question."""
    st = status()
    if not st["ready"]:
        missing = "edcl not found" if not st["command"] else "no EarthDial weights converted"
        return {"status": "unavailable", "reason": missing, "enable": ENABLE}
    if task not in TASKS:
        return {"status": "error", "error": f"unknown task {task!r}", "tasks": list(TASKS)}
    if after is not None and task != "changedet":
        task = "changedet"
    if task in NEEDS_QUESTION and not question:
        return {"status": "error", "error": f"task {task} needs a question", "hint": HINTS.get(task, "")}
    if task == "changedet" and after is None:
        return {"status": "error", "error": "changedet needs two images (path, then after)"}
    if norm and norm not in MS_NORMS and norm != "imagenet":
        return {"status": "error", "error": f"unknown norm {norm!r}", "norms": ["imagenet", *MS_NORMS]}
    paths = [path] + ([after] if after else [])
    for p in paths:
        if _band_count(p) is None:
            return {"status": "error", "error": f"GDAL cannot open {p.name}"}
    # The MS model only with an explicit multispectral normalisation, as edcl
    # itself requires; anything else goes through the RGB model.
    variant = "MS" if norm in MS_NORMS else "RGB"
    if variant not in st["variants"]:
        return {
            "status": "unavailable",
            "reason": f"EarthDial {variant} weights not converted",
            "converted": st["variants"],
            "enable": ENABLE,
        }
    fmts = st["variants"][variant]
    weights = weights or ("q8" if "q8" in fmts else fmts[0])
    if weights not in fmts:
        return {"status": "unavailable", "reason": f"{variant}-{weights} not converted", "converted": st["variants"]}
    if variant == "RGB" and bands is None and (_band_count(path) or 0) not in (1, 3):
        bands = [1, 2, 3]  # The first three bands as R, G, B; the caller may choose others.
    cmd = [st["command"], "-m", variant, "-w", weights, "--no-download", "-f", "json", "-t", task]
    cmd += ["--max-new-tokens", str(max(1, min(int(max_new_tokens), 400)))]
    for p in paths:
        cmd += ["-i", str(p)]
    if question:
        cmd += ["-q", question]
    if bands:
        cmd += ["-b", ",".join(str(b) for b in bands)]
    if norm:
        cmd += ["--norm", norm]
    sensor = rgb_sensor(path, task) if variant == "RGB" else None
    if sensor:
        cmd += ["-s", sensor]
    out = _cache_path(paths, json.dumps(cmd[1:]))
    t0 = time.monotonic()
    cached = out.is_file()
    if not cached:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False, env=_env())
        except subprocess.TimeoutExpired:
            return {"status": "error", "model": f"EarthDial {variant}", "error": f"edcl took more than {timeout} s"}
        try:
            data = json.loads(r.stdout) if r.returncode == 0 else None
        except ValueError:
            data = None
        if data is None:
            msg = (r.stderr or r.stdout).strip().splitlines()
            return {"status": "error", "model": f"EarthDial {variant}", "error": msg[-1] if msg else f"exit {r.returncode}"}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data))
    data = json.loads(out.read_text())
    res = {
        "status": "ok",
        "model": f"EarthDial {variant} ({weights}, edcl {st['version']})",
        "task": task,
        "sensor": sensor or "edcl default",
        "answer": data.get("answer", ""),
        "device": data.get("device"),
        "profile": data.get("profile"),
        "timings_s": data.get("timings"),
        "cached": cached,
        "seconds": round(time.monotonic() - t0, 2),
        "note": "EarthDial's reading of the image, a second opinion to weigh against your own; "
        "boxes are its guesses (pixel corners, WGS84 corners when the image is georeferenced).",
    }
    boxes = _boxes(data.get("boxes"))
    if boxes:
        res["boxes"] = boxes
    return res
