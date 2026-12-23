"""Agricultural field boundaries with Delineate Anything, through delineatecl.

delineatecl is a separate package (sources:
https://github.com/YannChemin/delineate_opencl): a C + OpenCL port of the
Delineate-Anything pipeline, installed by the user before geovision uses it.
geovision only finds it, runs it and reads its GeoPackage; it never installs
it or fetches its models, and there is no PyTorch fallback. delineatecl
reports its own progress to MetaMonitor
(https://github.com/YannChemin/MetaMonitor).

Command: ``delineatecl -q -m <model> -c <conf> -o <out>.gpkg --overwrite
<input>``. The input must be a georeferenced, north-up raster. The output
layer ``fields`` holds one polygon per field with ``id``, ``bg`` (background
class under the field) and ``area`` (m2, equal-area); ``<out>.simp.gpkg``
holds the simplified fields.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from shutil import which

from .util import CACHE_DIR

ENABLE = (
    "install the delineatecl package (sources: https://github.com/YannChemin/delineate_opencl), "
    "then run delineatecl-fetch to convert the models (delineatecl-fetch --from ~/models/delineate "
    "uses the checkpoints already there)"
)
# Model names delineatecl accepts, best first, with the file each one needs.
MODELS = {"large_v2": "DelineateAnythingv2", "large": "DelineateAnything", "small": "DelineateAnything-S"}


def exe() -> str | None:
    """The delineatecl command: GEOVISION_DELINEATECL, else delineatecl on PATH."""
    return os.environ.get("GEOVISION_DELINEATECL") or which("delineatecl")


def model_dirs() -> list[Path]:
    """Folders delineatecl 0.2 searches, in its own order (used when ``info --json`` fails)."""
    dirs = [Path(d) for d in os.environ.get("DELINEATECL_MODEL_PATH", "").split(":") if d]
    data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return dirs + [Path.home() / "models" / "delineate", data / "delineatecl" / "models", Path("/usr/share/delineatecl/models")]


def _info(command: str) -> dict | None:
    """``delineatecl info --json``: the models it finds itself, its device and profile."""
    try:
        r = subprocess.run([command, "info", "--json"], capture_output=True, text=True, timeout=60, check=False)
        return json.loads(r.stdout) if r.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def models() -> list[str]:
    """Model names delineatecl can load, best first: from ``info --json``, else from its folders."""
    e = exe()
    info = _info(e) if e else None
    if info and isinstance(info.get("models"), dict):
        return [n for n in MODELS if info["models"].get(n)]
    return [n for n, stem in MODELS.items() if any((d / f"{stem}.yolocl").is_file() for d in model_dirs())]


def status() -> dict:
    e, ms = exe(), models()
    return {"ready": bool(e and ms), "command": e, "models": ms, "enable": ENABLE}


def _georeferenced(path: Path) -> str | None:
    """None when delineatecl can read it, else the reason it cannot."""
    from osgeo import gdal

    ds = gdal.Open(str(path))
    if ds is None:
        return "GDAL cannot open it"
    gt = ds.GetGeoTransform(can_return_null=True)
    if not ds.GetProjection() or gt is None:
        return "it has no georeferencing (delineatecl needs a georeferenced raster)"
    if gt[2] or gt[4]:
        return "it is not north-up (rotated geotransform)"
    return None


def _out_path(path: Path, model: str, conf: float) -> Path:
    st = path.stat()
    key = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{model}|{conf}"
    return CACHE_DIR / "delineate" / hashlib.sha1(key.encode()).hexdigest()[:16] / "fields.gpkg"


def _summary(gpkg: Path) -> dict:
    """Field count and areas from the delineatecl GeoPackage."""
    from osgeo import ogr

    ds = ogr.Open(str(gpkg))
    if ds is None:
        raise RuntimeError(f"cannot read {gpkg}")
    layer = ds.GetLayerByName("fields") or ds.GetLayer(0)
    areas, on_bg = [], 0
    for f in layer:
        a = f.GetField("area")
        if a is not None:
            areas.append(float(a))
        if f.GetField("bg"):
            on_bg += 1
    out = {"field_instances": len(areas), "on_background_class": on_bg}
    if areas:
        out["area_ha"] = {
            "total": round(sum(areas) / 1e4, 2),
            "median": round(statistics.median(areas) / 1e4, 3),
            "min": round(min(areas) / 1e4, 4),
            "max": round(max(areas) / 1e4, 2),
        }
    return out


def fields(path: Path, conf: float = 0.15, model: str | None = None, timeout: int = 3600) -> dict:
    """Delineate the fields of a georeferenced raster; cached per file, model and confidence."""
    st = status()
    if not st["ready"]:
        missing = "delineatecl not found" if not st["command"] else "no delineatecl model installed"
        return {"status": "unavailable", "reason": missing, "enable": st["enable"]}
    model = model or st["models"][0]
    if model not in st["models"]:
        return {"status": "unavailable", "reason": f"model {model} not installed", "installed": st["models"], "enable": ENABLE}
    why = _georeferenced(path)
    if why:
        return {"status": "unavailable", "reason": f"{path.name}: {why}"}
    out = _out_path(path, model, conf)
    t0 = time.monotonic()
    cached = out.is_file()
    if not cached:
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [st["command"], "-q", "-m", model, "-c", str(conf), "-o", str(out), "--overwrite", str(path)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if r.returncode != 0 or not out.is_file():
            out.unlink(missing_ok=True)
            msg = (r.stderr or r.stdout).strip().splitlines()
            return {"status": "error", "detector": f"delineatecl ({model})", "error": msg[-1] if msg else f"exit {r.returncode}"}
    res = {
        "status": "ok",
        "detector": f"delineatecl ({model})",
        **_summary(out),
        "fields_gpkg": str(out),
        "cached": cached,
        "seconds": round(time.monotonic() - t0, 2),
        "note": "Field parcels from Delineate Anything (designed for 1-10 m overhead imagery); "
        "areas in m2 on an equal-area projection, layer 'fields'.",
    }
    simp = out.with_suffix(".simp.gpkg")
    if simp.is_file():
        res["simplified_gpkg"] = str(simp)
    return res
