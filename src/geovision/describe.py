"""Describe an image in words, for language models that cannot take images.

The description is assembled from measurements, never from a caption model:

- the layout of the scene on a 3 x 3 grid: land-cover-like classes for colour
  pictures (sky, vegetation, water, bare soil, built or grey surfaces, snow or
  cloud, shadow), or relative levels for single-quantity data (warmer/cooler
  for thermal, strong/weak echoes for SAR, higher/lower for elevation and
  LiDAR heights);
- straight-line structure (roads, field and plot edges, buildings);
- objects from a YOLO detector: counts, where they are, size in metres when
  the ground resolution is known, and whether oriented objects are aligned;
- text read on signs, and the GeoNames places it names;
- type, place and time from the geovision report.

Detectors, first available wins: the ``yolocl`` OpenCL engine (command from
GEOVISION_YOLOCL, else ``yolocl`` on PATH; ``.yolocl`` models from
``~/models/yolo``, $YOLOCL_MODEL_PATH, ``~/.local/share/yolocl/models`` and
``/usr/share/yolocl/models``), else none, with the packages to install; the
rest of the description works without a detector. There is no PyTorch
fallback: yolocl is a separate package the user installs first. With yolocl, ground
photos also get a street-scene class map (Cityscapes classes) per cell and
whole-image ImageNet guesses.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import io
import json
import math
import os
import shlex
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from .concepts import vehicle_summary
from .util import models_dir, which

CELL = [
    ["upper left", "top centre", "upper right"],
    ["left", "centre", "right"],
    ["lower left", "bottom centre", "lower right"],
]
COLOUR_MODALITIES = {
    "ground_photo",
    "panorama_360",
    "aerial_photo",
    "aerial_or_satellite_rgb",
    "multispectral",
    "hyperspectral",
    "nir_photo",
}
LEVEL_WORDS = {
    "thermal": ("cooler", "warmer", "temperature"),
    "sar": ("weak echoes (smooth or water)", "strong echoes (built or rough)", "backscatter"),
    "sar_complex": ("weak echoes (smooth or water)", "strong echoes (built or rough)", "backscatter"),
    "dem": ("lower", "higher", "elevation"),
    "lidar": ("low or ground", "objects above 2 m", "height above ground"),
}
OVERHEAD = {"aerial_photo", "aerial_or_satellite_rgb", "multispectral", "hyperspectral", "sar", "lidar", "thermal", "dem"}


# Layout.


def _cells(h: int, w: int):
    for r in range(3):
        for c in range(3):
            yield r, c, slice(r * h // 3, (r + 1) * h // 3), slice(c * w // 3, (c + 1) * w // 3)


def colour_classes(rgb: np.ndarray, ground: bool) -> np.ndarray:
    """Coarse per-pixel classes from colour alone (0 unclassified)."""
    f = rgb.astype(np.float32) / 255
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    v = f.max(-1)
    mn = f.min(-1)
    s = np.where(v > 0, (v - mn) / np.maximum(v, 1e-6), 0)
    tot = r + g + b + 1e-6
    exg = (2 * g - r - b) / tot
    cls = np.zeros(r.shape, np.uint8)
    cls[(v > 0.2) & (s < 0.18)] = 5  # built or grey
    cls[(r > g) & (g > b) & (s > 0.2) & (v > 0.2)] = 4  # bare soil
    cls[(b > r) & (b >= g * 0.95) & (v < 0.6) & (s > 0.12)] = 3  # water
    cls[exg > 0.06] = 2  # vegetation
    if ground:
        rows = np.arange(r.shape[0])[:, None] < r.shape[0] * 0.6
        cls[rows & (b > r) & (b > g * 0.95) & (v > 0.45)] = 1  # sky
    cls[(v > 0.85) & (s < 0.12)] = 6  # snow, cloud or bright roof
    cls[v < 0.12] = 7  # shadow or dark
    return cls


CLASS_NAMES = {
    0: "mixed",
    1: "sky",
    2: "vegetation",
    3: "water",
    4: "bare soil",
    5: "built or grey surfaces",
    6: "white (snow, cloud or bright roofs)",
    7: "dark or shadow",
}


def fill_mask(rgb: np.ndarray, min_share: float = 0.05) -> np.ndarray | None:
    """Pixels of an undeclared fill colour: one exact colour covering a large
    share of the image and present in at least two corners (the outside of an
    orthomosaic or a strip footprint, often 0, 1 or 255 whatever the declared
    nodata). None when there is none."""
    h, w = rgb.shape[:2]
    flat = rgb.reshape(-1, 3)
    keys = (flat[:, 0].astype(np.uint32) << 16) | (flat[:, 1].astype(np.uint32) << 8) | flat[:, 2]
    vals, cnt = np.unique(keys, return_counts=True)
    k = vals[np.argmax(cnt)]
    if cnt.max() / keys.size < min_share:
        return None
    km = keys.reshape(h, w) == k
    if sum(bool(km[y, x]) for y, x in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1))) < 2:
        return None
    return km


def layout_colour(rgb: np.ndarray, ground: bool) -> dict:
    cls = colour_classes(rgb, ground)
    fill = None if ground else fill_mask(rgb)
    if fill is not None:
        cls[fill] = 255
    h, w = cls.shape
    valid = cls != 255
    nv = max(int(valid.sum()), 1)
    overall = {CLASS_NAMES[k]: round(float((cls == k).sum() / nv), 3) for k in range(8) if (cls == k).sum() / nv >= 0.02}
    cells = {}
    for r, c, rs, cs in _cells(h, w):
        sub = cls[rs, cs].ravel()
        cnt = Counter(sub[sub != 255].tolist())
        n = sum(cnt.values())
        if n < 0.05 * sub.size:
            cells[CELL[r][c]] = "no data"
            continue
        top = [(CLASS_NAMES[k], v / n) for k, v in cnt.most_common(2) if v / n >= 0.15]
        cells[CELL[r][c]] = ", ".join(f"{name} {share:.0%}" for name, share in top) or "mixed"
    out = {"overall": dict(sorted(overall.items(), key=lambda x: -x[1])), "cells": cells}
    if fill is not None:
        out["no_data_share"] = round(float(fill.mean()), 3)
    return out


def layout_levels(arr: np.ndarray, words: tuple[str, str, str], unit: str = "", high_abs: float | None = None) -> dict:
    """Per cell: the share of high and low values (global 90th and 10th percentiles), and the mean.

    With ``high_abs`` (e.g. 2 m for LiDAR heights) "high" means above that value instead.
    """
    a = arr.astype(np.float64)
    if not np.isfinite(a).any():
        return {}
    p10, p90 = np.nanpercentile(a, 10), np.nanpercentile(a, 90)
    hi_t = high_abs if high_abs is not None else p90
    h, w = a.shape
    cells = {}
    for r, c, rs, cs in _cells(h, w):
        sub = a[rs, cs]
        ok = np.isfinite(sub)
        if not ok.any():
            cells[CELL[r][c]] = "no data"
            continue
        v = sub[ok]
        hi, lo = float((v > hi_t).mean()), float((v < p10).mean()) if high_abs is None else 0.0
        bits = []
        if hi >= 0.05:
            bits.append(f"{words[1]} {hi:.0%}")
        if lo >= 0.05:
            bits.append(f"{words[0]} {lo:.0%}")
        top = f", top {np.percentile(v, 98):.3g}{unit}" if high_abs is not None else ""
        cells[CELL[r][c]] = (", ".join(bits) or "mostly intermediate") + f" (mean {v.mean():.3g}{unit}{top})"
    out = {"quantity": words[2], "unit": unit, "cells": cells}
    out["thresholds"] = (
        {"high": round(float(hi_t), 3)} if high_abs is not None else {"p10": round(float(p10), 3), "p90": round(float(p90), 3)}
    )
    return out


def line_structure(gray: np.ndarray) -> dict:
    import cv2

    edges = cv2.Canny(gray, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 60, minLineLength=max(20, gray.shape[1] // 25), maxLineGap=4)
    if lines is None:
        return {"straight_lines": 0}
    seg = lines[:, 0, :].astype(float)
    ang = (np.degrees(np.arctan2(seg[:, 3] - seg[:, 1], seg[:, 2] - seg[:, 0])) + 180) % 180
    hist = np.histogram(ang, bins=12, range=(0, 180))[0]
    top = np.argsort(hist)[::-1][:2]
    dirs = [int(t * 15 + 7.5) for t in top if hist[t] >= 0.15 * len(ang)]
    out: dict = {"straight_lines": len(seg), "edge_density": round(float((edges > 0).mean()), 3)}
    if dirs:
        out["dominant_directions_deg"] = dirs
    if len(dirs) == 2 and abs(((dirs[0] - dirs[1]) % 180) - 90) <= 15:
        out["pattern"] = "two perpendicular families of lines: a grid (streets, plots, fields or buildings)"
    elif len(dirs) >= 1 and hist[top[0]] >= 0.4 * len(ang):
        out["pattern"] = "one dominant direction: parallel features (rows, furrows, runways, roads)"
    return out


# Detectors.


YOLOCL_ENABLE = (
    "install the yolocl and yolocl-export packages (sources: https://github.com/YannChemin/yolo_opencl), "
    "then export models with yolocl-export into ~/.local/share/yolocl/models"
)
YOLOCL_SUFFIX = {"detect": ("", "-seg"), "obb": ("-obb",), "semantic": ("-sem",), "classify": ("-cls",)}
SIZE_ORDER = {"m": 0, "s": 1, "l": 2, "x": 3, "n": 4}


def _yolocl_dirs() -> list[Path]:
    """Model folders, in the order yolocl itself searches them, after ~/models/yolo."""
    dirs = [models_dir() / "yolo"]
    dirs += [Path(d) for d in os.environ.get("YOLOCL_MODEL_PATH", "").split(":") if d]
    dirs += [Path.home() / ".local/share/yolocl/models", Path("/usr/share/yolocl/models")]
    return dirs


def _task_of(stem: str) -> tuple[str, str]:
    """(task, size letter) from a model name such as yolo26m-obb or yolo11x."""
    base, _, suffix = stem.partition("-")
    suffix = f"-{suffix}" if suffix else ""
    task = next((t for t, sufs in YOLOCL_SUFFIX.items() if suffix in sufs), "other")
    return task, base[-1:]


def _yolocl_models(task: str) -> list[Path]:
    """Exported models for one task, medium size first (a good speed on an iGPU or a CPU)."""
    seen: dict[str, Path] = {}
    for d in _yolocl_dirs():
        if d.is_dir():
            for m in sorted(d.glob("*.yolocl")):
                seen.setdefault(m.stem, m)
    pick = [m for m in seen.values() if _task_of(m.stem)[0] == task]
    # Plain detection heads before segmentation heads of the same size.
    return sorted(pick, key=lambda m: (SIZE_ORDER.get(_task_of(m.stem)[1], 5), "-seg" in m.stem, m.stem))


def _parse_detections(doc) -> list[dict]:
    """Accept the usual JSON shapes: a list, {"objects": [...]}, {"detections": [...]}, or GeoJSON.

    yolocl writes {"objects": [{"class", "confidence", "box": [x1, y1, x2, y2],
    "obb": {"cx", "cy", "w", "h", "angle_deg"}}]} with boxes in pixels.
    """
    if isinstance(doc, dict):
        if "features" in doc:
            items = [f.get("properties", {}) for f in doc["features"]]
        else:
            items = doc.get("objects") or doc.get("detections") or doc.get("results") or []
    else:
        items = doc
    out = []
    for it in items:
        name = it.get("class_name") or it.get("name") or it.get("label") or it.get("class")
        conf = it.get("conf", it.get("confidence", it.get("score")))
        box = it.get("box") or it.get("bbox") or it.get("xyxy")
        if name is None or box is None:
            continue
        o = {"cls": str(name), "conf": float(conf or 0), "box": [float(x) for x in box[:4]]}
        ob = it.get("obb")
        if isinstance(ob, dict):
            o["angle_deg"] = float(ob.get("angle_deg", math.degrees(float(ob.get("angle", 0)))))
            o["len_px"] = max(float(ob.get("w", 0)), float(ob.get("h", 0)))
        elif ob:
            o["angle_deg"] = math.degrees(float(ob[4]))
            o["len_px"] = max(float(ob[2]), float(ob[3]))
        elif it.get("angle") is not None:
            o["angle_deg"] = float(it["angle"])
        out.append(o)
    return out


def _yolocl_exe() -> str | None:
    return os.environ.get("GEOVISION_YOLOCL") or which("yolocl")


def run_yolocl(model: Path, image: Path, conf: float = 0.3, extra: str = "", timeout: int = 300) -> dict:
    """Run the yolocl command on one image and return its JSON document.

    GEOVISION_YOLOCL_ARGS overrides the command template; it may use {exe},
    {model}, {conf}, {extra} and {image}. The OpenCL device follows yolocl's
    own YOLOCL_DEVICE variable.
    """
    exe = _yolocl_exe()
    if not exe:
        raise FileNotFoundError("yolocl not found")
    tmpl = os.environ.get("GEOVISION_YOLOCL_ARGS", "{exe} -m {model} -f json -c {conf} -q {extra} {image}")
    cmd = shlex.split(tmpl.format(exe=exe, model=shlex.quote(str(model)), conf=conf, extra=extra, image=shlex.quote(str(image))))
    r = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip()[:300] or f"exit status {r.returncode}")
    return json.loads(r.stdout)


def _tiles(image: Path, input_px: int = 1024, target_gsd_m: float = 0.2) -> int:
    """Tiles per side for an overhead detector.

    With a georeferenced pixel size, tiles are chosen so that each detector
    input pixel covers about ``target_gsd_m`` on the ground, near the 0.1-0.5 m
    of DOTA's training images: on a 3 cm drone mosaic, finer tiles make cars
    and buildings 5 to 10 times larger than anything the detector has seen,
    and it answers with sub-metre "storage tanks" and "planes". Without a
    pixel size, tiles keep small objects above a few pixels.
    """
    try:
        w, h = PILImage.open(image).size
    except OSError:
        return 1
    px = _pixel_m(image)
    if px:
        return max(1, min(4, math.ceil(max(w, h) * px / (input_px * target_gsd_m))))
    return max(1, min(4, math.ceil(max(w, h) / (1.5 * input_px))))


def _is_rgb8(image: Path) -> bool:
    try:
        from osgeo import gdal

        ds = gdal.Open(str(image))
        return ds is not None and ds.RasterCount >= 3 and ds.GetRasterBand(1).DataType == gdal.GDT_Byte
    except Exception:  # Not a GDAL raster.
        return False


def _pixel_m(image: Path) -> float | None:
    """Ground pixel size in metres of a georeferenced raster, else None."""
    try:
        from osgeo import gdal

        from .raster import pixel_size_m

        ds = gdal.Open(str(image))
        return pixel_size_m(ds) if ds is not None and ds.GetProjection() else None
    except Exception:  # Not a GDAL raster: plain photo.
        return None


def _tile_px(image: Path, n: int) -> int:
    """yolocl's --tile takes a tile size in pixels (at least 32), not a count."""
    w, h = PILImage.open(image).size
    return max(32, math.ceil(max(w, h) / n))


def _n_wavelengths(path: Path) -> int:
    """Bands with a known wavelength: enough to build composites of a cube."""
    try:
        from osgeo import gdal

        from .raster import band_wavelengths

        ds = gdal.Open(str(path))
        return 0 if ds is None else sum(w is not None for w in band_wavelengths(ds, path))
    except Exception:  # Not a GDAL raster.
        return 0


def _add_coco_vehicles(det: dict, image: Path, conf: float, extra: str) -> None:
    """Every vehicle type by default: on an overhead image, the COCO model's vehicles too.

    DOTA knows planes, helicopters, ships and small or large vehicles; COCO
    adds cars, trucks, buses, motorcycles, bicycles, trains and boats seen
    from a drone. Only its vehicle classes are kept, and a box already found
    by the overhead model is not counted twice.
    """
    from .composites import _iou
    from .concepts import COCO_VEHICLES

    models = _yolocl_models("detect")
    if not models:
        return
    try:
        doc = run_yolocl(models[0], image, conf, extra)
    except (OSError, RuntimeError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        det["note"] = (det.get("note", "") + f" COCO vehicle pass failed: {exc}").strip()
        return
    added = 0
    for o in _parse_detections(doc):
        if o["cls"] in COCO_VEHICLES and not any(_iou(o["box"], q["box"]) >= 0.3 for q in det["objects"]):
            o["source"] = "coco"
            det["objects"].append(o)
            added += 1
    det["detector"] += f" + {models[0].stem} vehicles"
    det["coco_vehicles_added"] = added


def detect(image: Path, overhead: bool, conf: float = 0.3) -> dict:
    """Run yolocl on an image file; without it, say which packages to install.

    Overhead images use oriented-box models (DOTA classes: planes, ships,
    vehicles, storage tanks, courts, bridges...), tiled when large; ground
    photos use the COCO detection or segmentation models.
    """
    note = ""
    if _yolocl_exe():
        task = "obb" if overhead else "detect"
        models = _yolocl_models(task)
        if models:
            n = _tiles(image) if overhead else 1
            extra = "--no-masks" + (f" --tile {_tile_px(image, n)}" if n > 1 else "")
            try:
                doc = run_yolocl(models[0], image, conf, extra)
                det = {"detector": f"yolocl ({models[0].stem})", "objects": _parse_detections(doc)}
                if n > 1:
                    det["tiles"] = f"{n} x {n}"
                if overhead:
                    _add_coco_vehicles(det, image, conf, extra)
                return det
            except (OSError, RuntimeError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
                note = f"yolocl failed: {exc}"
        else:
            note = f"no {task} .yolocl model in " + ", ".join(str(d) for d in _yolocl_dirs())
    else:
        note = "yolocl not found"
    return {"detector": None, "objects": [], "note": f"{note}: no object detection; {YOLOCL_ENABLE}."}


def scene_parts(image: Path, min_share: float = 0.15) -> dict | None:
    """Street-scene class map (Cityscapes classes) of a ground photo, per 3 x 3 cell.

    Uses a yolocl semantic model; None when none is available.
    """
    models = _yolocl_models("semantic") if _yolocl_exe() else []
    if not models:
        return None
    with tempfile.TemporaryDirectory(prefix="geovision-sem-") as td:
        cmap = Path(td) / "classes.tif"
        try:
            doc = run_yolocl(models[0], image, extra=f"-r {shlex.quote(str(cmap))}")
            arr = np.asarray(PILImage.open(cmap))
        except (OSError, RuntimeError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            return {"note": f"yolocl semantic failed: {exc}"}
    names = {c["class_id"]: c["class"] for c in doc.get("classes", [])}
    overall = {c["class"]: round(c["fraction"], 3) for c in sorted(doc.get("classes", []), key=lambda c: -c["fraction"])}
    cells = {}
    for r, c, rs, cs in _cells(*arr.shape[:2]):
        name = CELL[r][c]
        ids, cnt = np.unique(arr[rs, cs], return_counts=True)
        share = cnt / cnt.sum()
        order = np.argsort(-share)
        parts = [f"{names.get(int(ids[i]), int(ids[i]))} {share[i]:.0%}" for i in order[:3] if share[i] >= min_share]
        cells[name] = ", ".join(parts) or "mixed"
    return {
        "model": models[0].stem,
        "overall": {k: v for k, v in overall.items() if v >= 0.01},
        "cells": cells,
    }


def scene_class(image: Path, k: int = 3) -> dict | None:
    """ImageNet top-k guesses for the whole photo (scene words such as seashore, valley, church)."""
    models = _yolocl_models("classify") if _yolocl_exe() else []
    if not models:
        return None
    try:
        doc = run_yolocl(models[0], image, extra=f"--topk {k}")
    except (OSError, RuntimeError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        return {"note": f"yolocl classify failed: {exc}"}
    return {
        "model": models[0].stem,
        "top": [(t["class"].replace("_", " "), round(t["probability"], 2)) for t in doc.get("top", [])],
    }


# Plausible lengths in metres of the DOTA classes; a detection far outside
# is a false positive (e.g. a 1.4 m "plane" on a 4 cm drone image).
LENGTH_RANGE_M = {
    "plane": (7, 90),
    "helicopter": (6, 35),
    "ship": (4, 400),
    "large vehicle": (5, 25),
    "small vehicle": (2.5, 7),
    "storage tank": (2, 120),
    "bridge": (8, 2000),
    "harbor": (10, 2000),
    "roundabout": (8, 300),
    "tennis court": (15, 45),
    "basketball court": (15, 40),
    "soccer ball field": (40, 130),
    "ground track field": (60, 250),
    "baseball diamond": (25, 150),
    "swimming pool": (3, 60),
    # COCO vehicles, added to overhead passes (concepts.COCO_VEHICLES).
    "car": (2.5, 7),
    "truck": (4, 25),
    "bus": (7, 20),
    "motorcycle": (1.5, 3),
    "bicycle": (1.4, 2.3),
    "train": (10, 400),
    "boat": (2, 120),
    "airplane": (7, 90),
    # SAM 3 default concepts (concepts.py): vehicles, roofs (one roof face or a whole roof), context.
    "van": (4, 7),
    "pickup truck": (4.5, 6.5),
    "lorry with trailer": (10, 25),
    "tractor": (2.5, 8),
    "agricultural machinery": (3, 15),
    "construction machinery": (3, 20),
    "excavator": (4, 15),
    "trailer": (2, 16),
    "caravan": (4, 9),
    "camper van": (5, 9),
    "quad bike": (1.6, 2.6),
    "tram": (15, 50),
    "military vehicle": (3, 12),
    "armoured vehicle": (4, 10),
    "sailing boat": (3, 60),
    "motor boat": (3, 40),
    "yacht": (8, 120),
    "fishing boat": (5, 80),
    "kayak": (2.5, 6),
    "canoe": (3, 7),
    "inflatable boat": (2, 8),
    "jet ski": (2.2, 4),
    "barge": (20, 200),
    "pontoon": (2, 100),
    "aeroplane": (7, 90),
    "light aircraft": (6, 15),
    "glider": (6, 30),
    "ultralight aircraft": (5, 12),
    "drone": (0.2, 3),
    "hot-air balloon": (10, 30),
    "paraglider": (6, 15),
    **{
        r: (2, 300)
        for r in (
            "flat roof",
            "gable roof",
            "hip roof",
            "shed roof",
            "mansard roof",
            "gambrel roof",
            "dome roof",
            "vaulted roof",
            "sawtooth roof",
            "pyramid roof",
            "butterfly roof",
            "clay tile roof",
            "slate roof",
            "metal sheet roof",
            "corrugated roof",
            "asphalt shingle roof",
            "concrete roof",
            "thatched roof",
            "green roof",
            "glass roof",
            "greenhouse roof",
            "membrane roof",
        )
    },
    "paved terrace": (2, 200),
    "sports court": (15, 120),
    "pond": (3, 2000),
}


def summarise_objects(objs: list[dict], w: int, h: int, gsd_m: float | None) -> list[dict]:
    by = defaultdict(list)
    for o in objs:
        by[o["cls"]].append(o)
    out = []
    for cls, os_ in sorted(by.items(), key=lambda x: -len(x[1])):
        where = Counter()
        sizes = []
        for o in os_:
            x1, y1, x2, y2 = o["box"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            where[CELL[min(2, int(3 * cy / h))][min(2, int(3 * cx / w))]] += 1
            sizes.append(o.get("len_px") or max(x2 - x1, y2 - y1))
        s: dict = {
            "class": cls,
            "count": len(os_),
            "mean_confidence": round(float(np.mean([o["conf"] for o in os_])), 2),
            "where": dict(where.most_common(4)),
        }
        if gsd_m:
            m = np.array(sizes) * gsd_m
            s["length_m"] = [
                round(float(np.percentile(m, 10)), 1),
                round(float(np.median(m)), 1),
                round(float(np.percentile(m, 90)), 1),
            ]
            rng = LENGTH_RANGE_M.get(cls.split(" (")[0])
            if rng and not rng[0] / 1.5 <= s["length_m"][1] <= rng[1] * 1.5:
                s["implausible"] = (
                    f"median length {s['length_m'][1]} m is outside {rng[0]}-{rng[1]} m for a {cls}: likely false positives"
                )
        angs = [o["angle_deg"] for o in os_ if "angle_deg" in o]
        if len(angs) >= 4:
            # Axial (180 degree) circular spread of orientations.
            a = np.radians(np.array(angs) * 2)
            spread = math.degrees(math.sqrt(-2 * math.log(max(abs(np.mean(np.exp(1j * a))), 1e-9)))) / 2
            if spread < 12:
                s["arrangement"] = f"aligned (orientations within about {spread:.0f} degrees): parked or stored in rows"
        out.append(s)
    return out


# Assembly.


def _render_array(path: Path, modality: str, style: str, max_px: int) -> tuple[np.ndarray, str]:
    from .render import render

    png, caption = render(path, modality, style, max_px)
    return np.asarray(PILImage.open(io.BytesIO(png)).convert("RGB")), caption


def _levels(path: Path, modality: str, size: tuple[int, int]) -> tuple[np.ndarray | None, str]:
    """The measured quantity for single-quantity data, at about the rendering size."""
    try:
        if modality == "lidar":
            from .lidar import rasterise, read_header
            from .render import height_above_ground

            grid = rasterise(path, max(size), "elevation")
            if grid is None:
                return None, ""
            b = read_header(path)["bounds"]
            return height_above_ground(grid, max(b[3] - b[0], b[4] - b[1]) / max(grid.shape)), " m"
        from .raster import open_raster, read_sample

        a = read_sample(open_raster(path), max(size), [1], nearest=modality == "dem")[0]
        if modality == "dem":
            from .analysis import DEM_SENTINELS

            a[np.isin(a, DEM_SENTINELS) | (a < -1e30)] = np.nan
            return a, " m"
        if modality in ("sar", "sar_complex") and np.nanmedian(a) > 0:
            return 10 * np.log10(np.where(a > 0, a, np.nan)), " dB"
        return a, ""
    except Exception:
        return None, ""


def _native_gsd(path: Path, modality: str, rep: dict, render_w: int) -> float | None:
    try:
        if modality == "lidar":
            b = rep.get("lidar", {}).get("header", {}).get("bounds")
            return (b[3] - b[0]) / render_w if b else None
        fp = (rep.get("camera_metadata") or {}).get("footprint") or {}
        if fp.get("gsd_m") and rep.get("raster", {}).get("size"):
            return fp["gsd_m"] * rep["raster"]["size"][0] / render_w
        from .raster import open_raster, pixel_size_m

        ds = open_raster(path)
        px = pixel_size_m(ds)
        return px * ds.RasterXSize / render_w if px else None
    except Exception:
        return None


def describe(path: Path, detect_objects: bool = True, ocr: bool = True, max_px: int = 1280) -> dict:
    """Measured, text-only description of an image of any supported type."""
    from .report import analyse

    rep = analyse(path)
    mod = rep["type"]["modality"]
    if mod in ("vector", "unknown"):
        # Nothing to look at: say what the file is instead.
        if mod == "vector":
            v = rep["vector"]
            lyr = "; ".join(
                f"{x['name']}: {x['features']} {x['geometry']} features, fields {', '.join(x['fields'][:8])}" for x in v["layers"]
            )
            text = f"Not an image: {v['driver']} vector data ({lyr})."
            if rep.get("place"):
                text += f" Place: {_place_line(rep['place'])}."
        else:
            text = "Not an image GDAL or OGR can read: " + "; ".join(rep["type"].get("evidence", [])) + "."
        return {"modality": mod, "text": text, "report": {"type": rep["type"]}}
    rgb, caption = _render_array(path, mod, "auto", max_px)
    h, w = rgb.shape[:2]
    out: dict = {"modality": mod, "rendering": caption, "size_px": [w, h]}
    gsd = _native_gsd(path, mod, rep, w)
    if gsd:
        out["ground_resolution_m_per_px_of_this_description"] = round(gsd, 3)

    if mod in LEVEL_WORDS:
        arr, unit = _levels(path, mod, (w, h))
        if arr is not None:
            out["layout"] = layout_levels(arr, LEVEL_WORDS[mod], unit, 2.0 if mod == "lidar" else None)
    else:
        out["layout"] = layout_colour(rgb, ground=mod in ("ground_photo", "panorama_360"))
    import cv2

    out["lines"] = line_structure(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))

    # A photo with no camera EXIF and no georeferencing may as well be an
    # orthophoto or a screenshot of one: run both detectors and say so.
    view_unknown = mod == "ground_photo" and rep["type"].get("confidence", 1) < 0.5
    if view_unknown:
        out["view"] = "unknown: no camera EXIF and no georeferencing, so it may be a ground photo or an overhead image"
    if detect_objects and mod not in ("dem",):
        overhead = mod in OVERHEAD or rep["type"].get("platform") not in (None, "ground", "unknown")
        photo = path.suffix.lower() in (".jpg", ".jpeg", ".png") and mod in ("ground_photo", "aerial_photo", "panorama_360")
        cube = mod in ("hyperspectral", "multispectral") and _n_wavelengths(path) >= 6
        if cube:
            # True colour first, then a dozen band triplets over the whole range:
            # objects of the same colour as their background show up there.
            from .composites import detect_cube, for_summary

            det = detect_cube(path, overhead)
            iw, ih = det["size_px"]
            out["objects"] = {
                "detector": det["detector"],
                "summary": summarise_objects(for_summary(det["objects"]), iw, ih, det["pixel_m"] or gsd),
                "composites": det["composites"],
                "false_colour_only": [
                    {"cls": o["cls"], "found_in": o["found_in"]} for o in det["objects"] if o["false_colour_only"]
                ][:20],
                "note": det["note"],
                "vehicles": vehicle_summary(det["objects"]),
            }
        with tempfile.TemporaryDirectory(prefix="geovision-") as td:
            img = path
            # A georeferenced 8-bit RGB raster goes to the detector as it is,
            # so that tiles follow its ground resolution (_tiles); anything
            # else goes through the rendered preview.
            native = not photo and overhead and _pixel_m(path) is not None and _is_rgb8(path)
            if not photo and not native:
                img = Path(td) / "render.png"
                PILImage.fromarray(rgb).save(img)
            iw, ih = PILImage.open(img).size if (photo or native) else (w, h)
            scale = (gsd * w / iw) if (gsd and (photo or native)) else gsd
            views = [("objects", overhead)] + ([("objects_if_overhead", True)] if view_unknown else [])
            for key, ovh in [] if cube else views:
                det = detect(img, overhead=ovh)
                ob = {
                    "detector": det["detector"] + (f", {det['tiles']} tiles" if det.get("tiles") else "")
                    if det.get("detector")
                    else None,
                    "summary": summarise_objects(det["objects"], iw, ih, scale),
                }
                if det.get("note"):
                    ob["note"] = det["note"]
                if ovh:
                    ob["vehicles"] = vehicle_summary(det["objects"])
                if mod in ("thermal", "sar", "sar_complex", "lidar"):
                    ob["caveat"] = "Detectors are trained on colour photographs; on this data their classes are unreliable."
                out[key] = ob
    if detect_objects and mod in ("ground_photo", "panorama_360"):
        parts = scene_parts(path)
        if parts:
            out["scene_parts"] = parts
        cls = scene_class(path)
        if cls:
            out["scene_class"] = cls
    if ocr and mod in ("ground_photo", "panorama_360") and which("tesseract"):
        from .photo import ocr as run_ocr

        place = rep.get("place") or {}
        t = run_ocr(path, lat=place.get("lat"), lon=place.get("lon"))
        if t.get("text"):
            out["text_in_image"] = {"text": t["text"][:600], "places_named": (t.get("place_names") or {}).get("matches", [])[:5]}
    sp = rep.get("spectral") or {}
    if sp.get("fractions"):
        out["spectral_cover"] = {
            "indices": {k: v.get("mean") for k, v in sp.get("indices", {}).items()},
            "fractions": sp["fractions"],
            "residuals": (sp.get("absorption") or {}).get("water_vapour_residuals"),
        }
    out["report"] = {k: rep.get(k) for k in ("type", "capture_utc", "sun_at_capture") if rep.get(k)}
    if rep.get("place"):
        out["report"]["place"] = _place_line(rep["place"])
    out["text"] = to_text(out)
    return out


def _place_line(p: dict) -> str:
    gn = p.get("geonames") or {}
    loc = gn.get("locality") or {}
    bits = []
    if loc:
        bits.append(f"{loc.get('distance')} {loc.get('direction')} of {loc.get('name')}")
    adm = p.get("admin1", {}) or {}
    name = adm.get("name") if isinstance(adm, dict) else adm
    if name:
        bits.append(str(name))
    country = p.get("country", {})
    cname = (country.get("NAME_EN") or country.get("ADMIN") or country.get("name")) if isinstance(country, dict) else country
    if cname:
        bits.append(str(cname))
    return ", ".join(bits)


def to_text(d: dict) -> str:
    lines = []
    t = d.get("report", {}).get("type", {})
    lines.append(
        f"Image type: {d['modality']} ({t.get('platform', 'unknown platform')}), {d['size_px'][0]} x {d['size_px'][1]} px as described"
        + (
            f", about {d['ground_resolution_m_per_px_of_this_description']} m per pixel."
            if d.get("ground_resolution_m_per_px_of_this_description")
            else "."
        )
    )
    if d.get("report", {}).get("place"):
        lines.append(f"Place: {d['report']['place']}.")
    if d.get("report", {}).get("capture_utc"):
        sun = d["report"].get("sun_at_capture") or {}
        lines.append(f"Time: {d['report']['capture_utc']} UTC" + (f", sun {sun.get('elevation_deg')} deg high." if sun else "."))
    if d.get("view"):
        lines.append(f"View: {d['view']}.")
    lay = d.get("layout") or {}
    if lay.get("no_data_share"):
        lines.append(f"No data (fill outside the footprint, excluded below): {lay['no_data_share']:.0%} of the frame.")
    if "overall" in lay:
        lines.append("Cover: " + ", ".join(f"{k} {v:.0%}" for k, v in lay["overall"].items()) + ".")
    sc = d.get("spectral_cover")
    if sc:
        lines.append(
            "Spectral cover (from band indices, more reliable than the colour classes): "
            + ", ".join(f"{k} {v:.0%}" for k, v in sc["fractions"].items() if v >= 0.01)
            + "; mean "
            + ", ".join(f"{k} {v}" for k, v in sc["indices"].items() if v is not None)
            + "."
        )
        for r in sc.get("residuals") or []:
            lines.append(
                f"Correction residual: {r['reading']} at {r['window_nm']} nm ({r['peak_to_shoulders']} x the shoulders)."
            )
    if lay.get("cells"):
        q = lay.get("quantity")
        lines.append(
            ("Layout" + (f" of {q}" if q else "") + ": ") + "; ".join(f"{k}: {v}" for k, v in lay["cells"].items()) + "."
        )
    ln = d.get("lines") or {}
    if ln.get("pattern"):
        lines.append(f"Structure: {ln['straight_lines']} straight edges; {ln['pattern']}.")
    elif ln.get("straight_lines") is not None:
        lines.append(f"Structure: {ln['straight_lines']} straight edges (edge density {ln.get('edge_density', 0)}).")
    sp = d.get("scene_parts") or {}
    if sp.get("overall"):
        lines.append(
            f"Scene parts ({sp['model']}, street-scene classes"
            + (", valid only for a ground view" if d.get("view") else "")
            + "): "
            + ", ".join(f"{k} {v:.0%}" for k, v in list(sp["overall"].items())[:8])
            + "; by cell: "
            + "; ".join(f"{k}: {v}" for k, v in sp["cells"].items())
            + "."
        )
    sc = d.get("scene_class") or {}
    if sc.get("top"):
        lines.append(
            f"Whole-image guesses ({sc['model']}, ImageNet classes): " + ", ".join(f"{n} {p}" for n, p in sc["top"]) + "."
        )
    for key, label in (("objects", "Objects"), ("objects_if_overhead", "Objects if seen from above")):
        ob = d.get(key)
        if not ob:
            continue
        if ob.get("summary"):
            parts = []
            for s in ob["summary"][:10]:
                where = ", ".join(f"{n} {k}" for k, n in s["where"].items())
                size = (
                    f", {s['length_m'][1]} m long (10-90 %: {s['length_m'][0]}-{s['length_m'][2]} m)" if s.get("length_m") else ""
                )
                arr = f", {s['arrangement']}" if s.get("arrangement") else ""
                arr += f"; IMPLAUSIBLE SIZE: {s['implausible']}" if s.get("implausible") else ""
                parts.append(f"{s['count']} {s['class']} (confidence {s['mean_confidence']}; {where}{size}{arr})")
            lines.append(f"{label} ({ob['detector']}): " + "; ".join(parts) + ".")
        elif ob.get("detector"):
            lines.append(f"{label} ({ob['detector']}): none above the confidence threshold.")
        else:
            lines.append(f"{label}: not detected ({ob.get('note', 'no detector')}).")
        if ob.get("caveat"):
            lines.append(ob["caveat"])
        v = ob.get("vehicles")
        if v:
            parts = [f"{dom} " + (", ".join(f"{n} {c}" for c, n in v[dom].items()) or "none") for dom in ("ground", "sea", "air")]
            lines.append(f"Vehicles ({v['total']}): " + "; ".join(parts) + f". Roofs: {v['roofs']}")
        if ob.get("composites"):
            found = ", ".join(f"{c['composite']} {c['objects']}" for c in ob["composites"] if c["objects"])
            lines.append(
                f"{ob['note']} Detections per composite: {found or 'none'}. "
                f"{len(ob['false_colour_only'])} objects were found only in false colour: "
                "a shuffled composite shows shapes, not classes, so check their sizes."
            )
    tx = d.get("text_in_image")
    if tx:
        lines.append(f"Text read: {tx['text'][:300]!r}.")
        if tx.get("places_named"):
            lines.append(
                "Places named: " + "; ".join(f"{p['name']} ({p['country']}, {p['feature']})" for p in tx["places_named"]) + "."
            )
    lines.append(
        "This description is measured, not seen: colour classes are approximate and the detector only knows its training classes."
    )
    return "\n".join(lines)
