"""Land cover of French aerial imagery with IGN FLAIR-HUB, through flairhubcl.

flairhubcl is a separate package (sources:
https://github.com/YannChemin/flairhub_opencl): a C + OpenCL port of the
FLAIR-HUB single-modality Swin-UperNet models, installed by the user before
geovision uses it. geovision only finds it, prepares the input, runs it with
``--no-download`` and reads its class map; it never installs it or fetches
its weights (``flairhubcl fetch`` does, once, at the user's request), and
there is no PyTorch fallback. flairhubcl reports its own progress to
MetaMonitor (https://github.com/YannChemin/MetaMonitor).

FLAIR-HUB was trained on IGN's BD ORTHO: 8-bit R, G, B, NIR at 0.2 m over
metropolitan France. The input is brought to that form first: a raster that
is not 8-bit is stretched per band (2-98 % percentiles), and a raster finer
than 0.15 m is averaged to 0.2 m. The NIR-R-G models read bands 4, 1, 2 of
that layout, the RGB models bands 1, 2, 3.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from shutil import which

from .util import CACHE_DIR

ENABLE = (
    "install the flairhubcl package (sources: https://github.com/YannChemin/flairhub_opencl), "
    "then fetch a model once with 'flairhubcl fetch LC-A_IR_swintiny-upernet' "
    "(weights go to ~/models/flair-hub)"
)
# Single-modality models, best first within each input kind.
IR_MODELS = [f"FLAIR-HUB_LC-A_IR_swin{s}-upernet" for s in ("large", "base", "small", "tiny")]
RGB_MODELS = [f"FLAIR-HUB_LC-A_RGB_swin{s}-upernet" for s in ("large", "base", "small", "tiny")]
TRAIN_RES = 0.2  # m, BD ORTHO
FINE_LIMIT = 0.15  # m; finer inputs are averaged to TRAIN_RES


def exe() -> str | None:
    """The flairhubcl command: GEOVISION_FLAIRHUBCL, else flairhubcl on PATH."""
    return os.environ.get("GEOVISION_FLAIRHUBCL") or which("flairhubcl")


@lru_cache(maxsize=4)
def _info(command: str) -> dict:
    r = subprocess.run([command, "info", "--json"], capture_output=True, text=True, timeout=120, check=False)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip() or f"flairhubcl info: exit {r.returncode}")
    return json.loads(r.stdout)


def models() -> list[str]:
    """Supported models whose weights are downloaded (NIR-R-G first, then RGB; best first)."""
    e = exe()
    if not e:
        return []
    try:
        have = {m["repo"] for m in _info(e).get("models", []) if m.get("supported") and m.get("weights")}
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired):
        return []
    return [m for m in IR_MODELS + RGB_MODELS if m in have]


def status() -> dict:
    e = exe()
    out = {"ready": False, "command": e, "models": [], "enable": ENABLE}
    if not e:
        return out
    try:
        info = _info(e)
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {**out, "error": str(exc)}
    out["models"] = models()
    out["ready"] = bool(out["models"])
    out.update({k: info.get(k) for k in ("version", "device", "profile", "models_dir")})
    return out


def _prepare(path: Path, workdir: Path) -> tuple[Path, list[str]]:
    """An 8-bit copy at about 0.2 m when the input is not already like BD ORTHO."""
    import numpy as np
    from osgeo import gdal

    gdal.UseExceptions()
    ds = gdal.Open(str(path))
    gt = ds.GetGeoTransform(can_return_null=True)
    steps, src = [], str(path)
    if gt and abs(gt[1]) < FINE_LIMIT:
        out = workdir / "avg.tif"
        gdal.Warp(str(out), ds, xRes=TRAIN_RES, yRes=TRAIN_RES, resampleAlg="average", targetAlignedPixels=True)
        steps.append(f"averaged from {abs(gt[1]):.3g} m to {TRAIN_RES} m (FLAIR-HUB's training resolution)")
        src = str(out)
    sds = gdal.Open(src)
    if any(sds.GetRasterBand(b + 1).DataType != gdal.GDT_Byte for b in range(sds.RasterCount)):
        out = workdir / "byte.tif"
        drv = gdal.GetDriverByName("GTiff")
        dst = drv.Create(str(out), sds.RasterXSize, sds.RasterYSize, sds.RasterCount, gdal.GDT_Byte, ["COMPRESS=DEFLATE"])
        dst.SetGeoTransform(sds.GetGeoTransform())
        dst.SetProjection(sds.GetProjection())
        for b in range(1, sds.RasterCount + 1):
            band = sds.GetRasterBand(b)
            a = band.ReadAsArray().astype("float64")
            nd = band.GetNoDataValue()
            ok = np.isfinite(a) & ((a != nd) if nd is not None else True)
            lo, hi = np.percentile(a[ok], (2, 98)) if ok.any() else (0.0, 1.0)
            scaled = np.clip((a - lo) / max(hi - lo, 1e-12) * 255.0, 0, 255)
            dst.GetRasterBand(b).WriteArray(np.where(ok, np.round(scaled), 0).astype("uint8"))
        dst = None
        steps.append("stretched to 8 bits per band (2-98 % percentiles), as BD ORTHO is 8-bit")
        src = str(out)
    return Path(src), steps


def _check(path: Path) -> tuple[str | None, int]:
    """(reason flairhubcl cannot use it, or None; band count)."""
    from osgeo import gdal

    gdal.UseExceptions()
    try:
        ds = gdal.Open(str(path))
    except RuntimeError:
        return "GDAL cannot open it", 0
    gt = ds.GetGeoTransform(can_return_null=True)
    if not ds.GetProjection() or gt is None:
        return "it has no georeferencing (flairhubcl needs a georeferenced raster)", ds.RasterCount
    if gt[2] or gt[4]:
        return "it is not north-up (rotated geotransform)", ds.RasterCount
    return None, ds.RasterCount


def _shares(tif: Path, names: list[str]) -> list[dict]:
    import numpy as np
    from osgeo import gdal

    ds = gdal.Open(str(tif))  # Kept alive while its band is read.
    a = ds.GetRasterBand(1).ReadAsArray()
    vals, counts = np.unique(a, return_counts=True)
    total = counts.sum()
    out = [
        {"class": names[v] if v < len(names) else str(int(v)), "percent": round(100.0 * c / total, 2)}
        for v, c in zip(vals.tolist(), counts.tolist(), strict=True)
    ]
    return sorted(out, key=lambda d: -d["percent"])


def _min_tile(model: str) -> int:
    """Smallest tile flairhubcl accepts: 416 px for window-12 Swin (base, large), else 256."""
    return 416 if ("swinbase" in model or "swinlarge" in model) else 256


def _fit_tile(src: Path, work: Path, model: str) -> tuple[Path, list[str], tuple[int, int], list[str]]:
    """Pad a small image and choose a tile no larger than it.

    flairhubcl 0.1.0 writes class 0 everywhere when the image is narrower
    than its tile (default 2048 px; fixed in 0.1.1, which also fits the tile
    itself), so the tile is the largest multiple of 32 that fits. An image
    smaller than the model's smallest tile is mirrored out to that size, which
    gives the network more context than flairhubcl's zero padding, and the
    map is cropped back afterwards.
    """
    import numpy as np
    from osgeo import gdal

    gdal.UseExceptions()
    ds = gdal.Open(str(src))
    w, h = ds.RasterXSize, ds.RasterYSize
    need = _min_tile(model)
    steps = []
    if min(w, h) < need:
        pw, ph = max(w, need), max(h, need)
        out = work / "padded.tif"
        dst = gdal.GetDriverByName("GTiff").Create(str(out), pw, ph, ds.RasterCount, gdal.GDT_Byte)
        dst.SetGeoTransform(ds.GetGeoTransform())
        dst.SetProjection(ds.GetProjection())
        for b in range(1, ds.RasterCount + 1):
            a = ds.GetRasterBand(b).ReadAsArray()
            dst.GetRasterBand(b).WriteArray(np.pad(a, ((0, ph - h), (0, pw - w)), mode="symmetric"))
        dst = None
        steps.append(f"mirrored from {w} x {h} to {pw} x {ph} px (the model's smallest tile), map cropped back")
        src = out
    else:
        pw, ph = w, h
    tile = min(2048, (min(pw, ph) // 32) * 32)
    return src, ["--tile", str(tile), "--margin", str(tile // 4)], (w, h), steps


def _crop(tif: Path, size: tuple[int, int]) -> Path:
    from osgeo import gdal

    gdal.UseExceptions()
    ds = gdal.Open(str(tif))
    if (ds.RasterXSize, ds.RasterYSize) == size:
        return tif
    out = tif.with_name(tif.stem + "_crop.tif")
    gdal.Translate(str(out), ds, srcWin=[0, 0, size[0], size[1]], creationOptions=["COMPRESS=DEFLATE"])
    return out


def landcover(path: Path, model: str | None = None, bands: list[int] | None = None, timeout: int = 3600) -> dict:
    """Land-cover map of a georeferenced raster; cached per file and model.

    :param path: raster in IGN's band order: R, G, B (and NIR as band 4 for
        the NIR-R-G models)
    :param model: a FLAIR-HUB repository name (with or without "FLAIR-HUB_");
        default: the best installed NIR-R-G model for 4+ bands, else RGB
    :param bands: 1-based bands of path to use as R, G, B[, NIR]
    """
    st = status()
    if not st["ready"]:
        reason = "flairhubcl not found" if not st["command"] else st.get("error") or "no FLAIR-HUB model downloaded"
        return {"status": "unavailable", "reason": reason, "enable": ENABLE}
    path = Path(path)
    why, nbands = _check(path)
    if why:
        return {"status": "unavailable", "reason": f"{path.name}: {why}"}
    nuse = len(bands) if bands else nbands
    if model:
        model = model if model.startswith("FLAIR-HUB_") else f"FLAIR-HUB_{model}"
        if model not in st["models"]:
            return {
                "status": "unavailable",
                "reason": f"model {model} not downloaded",
                "installed": st["models"],
                "enable": ENABLE,
            }
    else:
        fit = [m for m in st["models"] if ("_IR_" in m) == (nuse >= 4)] or [m for m in st["models"] if "_RGB_" in m]
        if not fit:
            return {
                "status": "unavailable",
                "reason": "no model fits a raster with fewer than 4 bands",
                "installed": st["models"],
            }
        model = fit[0]
    if "_IR_" in model and nuse < 4:
        return {"status": "unavailable", "reason": f"{model} needs R, G, B, NIR (4 bands); the input has {nuse}"}

    s = path.stat()
    key = f"{path.resolve()}|{s.st_size}|{s.st_mtime_ns}|{model}|{bands}"
    work = CACHE_DIR / "flairhub" / hashlib.sha1(key.encode()).hexdigest()[:16]
    summary_file = work / "summary.json"
    t0 = time.monotonic()
    cached = summary_file.is_file()
    if not cached:
        work.mkdir(parents=True, exist_ok=True)
        src = path
        if bands:
            from osgeo import gdal

            gdal.UseExceptions()
            gdal.Translate(str(work / "bands.vrt"), str(path), bandList=bands)
            src = work / "bands.vrt"
        src, steps = _prepare(src, work)
        src, tiling, size, more = _fit_tile(src, work, model)
        steps += more
        cmd = [st["command"], "-q", "--no-download", "-i", str(src), "-m", model, "-o", str(work), "-n", "lc", "--json"]
        cmd += tiling
        r = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False, env={**os.environ, "FLAIRHUBCL_OFFLINE": "1"}
        )
        if r.returncode != 0:
            msg = (r.stderr or r.stdout).strip().splitlines()
            return {"status": "error", "model": model, "error": msg[-1] if msg else f"exit {r.returncode}"}
        doc = json.loads(r.stdout)
        for o in doc.get("outputs", []):
            o["path"] = str(_crop(Path(o["path"]), size))
        doc["preparation"] = steps
        doc["tiling"] = tiling
        summary_file.write_text(json.dumps(doc))
    doc = json.loads(summary_file.read_text())
    tasks = []
    for o in doc.get("outputs", []):
        tif = Path(o["path"])
        names = o.get("classes", [])
        tasks.append({"task": o["task"], "classes": _shares(tif, names), "class_names": names, "map": str(tif)})
    return {
        "status": "ok",
        "model": doc.get("model", model),
        "device": doc.get("device"),
        "profile": doc.get("profile"),
        "power": doc.get("power"),
        "preparation": doc.get("preparation", []),
        "tasks": tasks,
        "cached": cached,
        "seconds": round(time.monotonic() - t0, 2),
        "model_seconds": doc.get("seconds"),
        "note": "IGN FLAIR-HUB land cover (COSIA classes), trained on 0.2 m BD ORTHO over metropolitan France; "
        "class values in the map are 0-based indices into the class list.",
    }
