# SPDX-License-Identifier: Unlicense
"""Three-band composites of a spectral cube, for image detectors.

Detectors trained on photographs (YOLO, SAM 3) see three channels. On a cube,
true colour alone hides every object whose colour matches its background: a
green sheet on grass, a sand sheet on bare soil. The same object often stands
out in another triplet of wavelengths, so detection runs on true colour first
and then on about a dozen composites spread over the cube's range, at least
five of them one band each from the visible, the NIR and the SWIR. The
detections are then merged across composites, and each object says in which
composites it was found.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# (name, (R, G, B) in nm, what the composite shows). True colour comes first;
# the VIS/NIR/SWIR triplets follow, then other combinations.
RECIPES: list[tuple[str, tuple[float, float, float], str]] = [
    ("true_colour", (650, 550, 460), "as the eye sees it"),
    ("swir1_nir_red", (1650, 860, 650), "VIS/NIR/SWIR: soil, rock and plastics against vegetation"),
    ("swir2_nir_green", (2200, 860, 560), "VIS/NIR/SWIR: clays, carbonates, dry matter"),
    ("swir1_nir_blue", (1650, 800, 480), "VIS/NIR/SWIR: water and shadow dark, materials bright"),
    ("swir2_nir1050_green", (2100, 1050, 530), "VIS/NIR/SWIR: cellulose and lignin against green leaves"),
    ("swir1250_rededge_orange", (1250, 750, 600), "VIS/NIR/SWIR: leaf water and red edge"),
    ("swir2300_nir_blue", (2300, 900, 450), "VIS/NIR/SWIR: C-H and carbonate features"),
    ("colour_infrared", (860, 650, 550), "vegetation red, built-up cyan"),
    ("red_edge", (740, 705, 670), "plant stress and the red edge"),
    ("swir_only", (2200, 1650, 1250), "mineral and moisture contrasts, no visible light"),
    ("narrow_visible", (610, 530, 430), "fine colour differences within the visible"),
    ("nir_only", (1050, 900, 780), "canopy structure and leaf layers"),
    ("hydrocarbon", (1730, 1210, 2310), "C-H overtones of plastics, tar and oil"),
]
MIN_VIS_NIR_SWIR = 5
TARGET_COUNT = 13
# Water-vapour absorption: no composite band is taken there.
ABSORPTION = ((1340.0, 1460.0), (1790.0, 1960.0), (2450.0, 1e9))


def _band(wl: np.ndarray, ok: np.ndarray, nm: float, tol: float) -> list[int] | None:
    """Indices of the usable bands within ``tol`` of ``nm`` (at least one)."""
    if any(a <= nm <= b for a, b in ABSORPTION):
        return None
    d = np.abs(wl - nm)
    d[~ok] = np.inf
    j = int(np.argmin(d))
    if not math.isfinite(d[j]) or d[j] > tol:
        return None
    near = np.nonzero(ok & (d <= max(10.0, d[j])))[0]
    return [int(i) for i in near]


def _filler(wl: np.ndarray, ok: np.ndarray, n: int) -> list[tuple[str, tuple[float, float, float], str]]:
    """Evenly spread triplets over the usable range, when recipes are missing."""
    good = wl[ok]
    lo, hi = float(good.min()), float(good.max())
    out = []
    for k in range(n):
        # Triplets that shift and widen, so each one differs from the others.
        f = (k + 1) / (n + 1)
        span = (hi - lo) * (0.25 + 0.5 * f)
        start = lo + (hi - lo - span) * ((k * 0.618) % 1.0)
        trip = (start + span, start + span / 2, start)
        out.append((f"spread_{k + 1}", tuple(round(t) for t in trip), "spread over the cube's range"))
    return out


def plan(wavelengths: list[float | None], bad: list[bool] | None = None, tol: float | None = None) -> list[dict]:
    """Choose the composites a cube allows: name, wavelengths, band indices (0-based).

    True colour first; at least five VIS/NIR/SWIR triplets when the cube
    reaches the SWIR; spread triplets fill up to about a dozen when it does not.
    """
    wl = np.array([np.nan if w is None else float(w) for w in wavelengths], dtype=float)
    ok = np.isfinite(wl)
    if bad is not None:
        ok &= ~np.asarray(bad, dtype=bool)
    if ok.sum() < 3:
        raise ValueError("fewer than three bands with a wavelength: no composites")
    spacing = float(np.median(np.diff(np.sort(wl[ok])))) if ok.sum() > 1 else 10.0
    tol = tol or max(25.0, 3 * spacing)
    chosen: list[dict] = []
    seen: set[tuple[int, int, int]] = set()

    def add(name, trip, note):
        idx = [_band(wl, ok, t, tol) for t in trip]
        if any(i is None for i in idx):
            return
        key = tuple(i[len(i) // 2] for i in idx)
        if len(set(key)) < 3 or key in seen:
            return
        seen.add(key)
        chosen.append(
            {
                "name": name,
                "nm": [round(float(np.mean(wl[i])), 1) for i in idx],
                "bands": idx,
                "note": note,
                "vis_nir_swir": note.startswith("VIS/NIR/SWIR"),
            }
        )

    for r in RECIPES:
        add(*r)
    if len(chosen) < TARGET_COUNT:
        for r in _filler(wl, ok, 2 * TARGET_COUNT):
            if len(chosen) >= TARGET_COUNT:
                break
            add(*r)
    return chosen


def _stretch(a: np.ndarray) -> np.ndarray:
    v = a[np.isfinite(a)]
    if v.size == 0:
        return np.zeros(a.shape, np.uint8)
    lo, hi = np.percentile(v, (2, 98))
    out = np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1) * 255
    return np.nan_to_num(out, nan=0).astype(np.uint8)


def write(path: Path, out_dir: Path, max_px: int = 4096) -> list[dict]:
    """Write each planned composite as an 8-bit georeferenced GeoTIFF.

    Each channel is the mean of the usable bands within 10 nm of its
    wavelength (less noise than one narrow band), stretched 2-98 %. The
    geotransform is kept (scaled when decimated), so the detector's tiling
    still follows the ground resolution.
    """
    from osgeo import gdal

    from .raster import band_wavelengths, read_sample

    ds = gdal.Open(str(path))
    if ds is None:
        raise ValueError(f"GDAL cannot open {path}")
    wl = band_wavelengths(ds, path)
    comps = plan(wl)
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = ds.RasterXSize, ds.RasterYSize
    scale = max(W, H) / max_px if max(W, H) > max_px else 1.0
    gt = ds.GetGeoTransform(can_return_null=True)
    cache: dict[int, np.ndarray] = {}
    for c in comps:
        chans = []
        for idx in c["bands"]:
            for i in idx:
                if i not in cache:
                    cache[i] = read_sample(ds, max_px, [i + 1])[0]
            chans.append(_stretch(np.nanmean(np.stack([cache[i] for i in idx]), axis=0)))
        rgb = np.stack(chans)
        f = out_dir / f"{c['name']}.tif"
        o = gdal.GetDriverByName("GTiff").Create(str(f), rgb.shape[2], rgb.shape[1], 3, gdal.GDT_Byte)
        if gt is not None:
            sx, sy = W / rgb.shape[2], H / rgb.shape[1]
            o.SetGeoTransform((gt[0], gt[1] * sx, gt[2] * sy, gt[3], gt[4] * sx, gt[5] * sy))
            o.SetProjection(ds.GetProjection())
        for k in range(3):
            o.GetRasterBand(k + 1).WriteArray(rgb[k])
        o = None
        c["file"] = str(f)
        c["decimation"] = round(scale, 2)
    return comps


def _iou(a: list[float], b: list[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def merge(per_composite: dict[str, list[dict]], iou: float = 0.3) -> list[dict]:
    """Merge detections of the same object across composites.

    Boxes overlapping by at least ``iou`` are one object, whatever class each
    composite gave it. The object keeps the box and class of its most
    confident detection, the composites it was found in, and the classes each
    gave. ``false_colour_only`` marks objects true colour did not find: the
    ones the band shuffle was for.
    """
    objs: list[dict] = []
    for name, dets in per_composite.items():
        for d in dets:
            if "box" not in d:
                continue
            for o in objs:
                if _iou(o["box"], d["box"]) >= iou:
                    o["found_in"].setdefault(name, d["cls"])
                    if d.get("conf", 0) > o["conf"]:
                        o.update({k: v for k, v in d.items() if k != "found_in"})
                    break
            else:
                objs.append({**d, "conf": d.get("conf", 0), "found_in": {name: d["cls"]}})
    for o in objs:
        o["n_composites"] = len(o["found_in"])
        o["false_colour_only"] = "true_colour" not in o["found_in"]
    objs.sort(key=lambda o: (-o["n_composites"], -o["conf"]))
    return objs


def for_summary(objs: list[dict]) -> list[dict]:
    """Objects for the per-class summary, false-colour-only ones under their own label.

    Otherwise a real 15 m pool found in true colour shares its size statistics
    with 1.5 m "pools" seen only in a shuffled composite, and the size check
    rejects them all.
    """
    return [{**o, "cls": o["cls"] + " (false colour only)"} if o["false_colour_only"] else o for o in objs]


def detect_cube(path: Path, overhead: bool = True, conf: float = 0.3, max_px: int = 4096) -> dict:
    """Run the image detector on true colour and on every composite, then merge."""
    import tempfile
    from collections import Counter

    from .describe import detect

    per: dict[str, list[dict]] = {}
    runs = []
    detector = None
    with tempfile.TemporaryDirectory(prefix="geovision-comp-") as td:
        comps = write(path, Path(td), max_px)
        for c in comps:
            det = detect(Path(c["file"]), overhead, conf)
            detector = detector or det.get("detector")
            per[c["name"]] = det.get("objects", [])
            runs.append(
                {
                    "composite": c["name"],
                    "nm": c["nm"],
                    "vis_nir_swir": c["vis_nir_swir"],
                    "objects": len(per[c["name"]]),
                    "classes": dict(Counter(o["cls"] for o in per[c["name"]]).most_common(5)),
                    **({"note": det["note"]} if det.get("note") and not det.get("detector") else {}),
                }
            )
            if not det.get("detector"):
                break  # No detector: one note is enough.
        from PIL import Image as PILImage

        from .describe import _pixel_m

        size = PILImage.open(comps[0]["file"]).size
        px_m = _pixel_m(Path(comps[0]["file"]))
    merged = merge(per)
    n_vns = sum(c["vis_nir_swir"] for c in comps)
    return {
        "detector": detector,
        "composites": runs,
        "vis_nir_swir_composites": n_vns,
        "objects": merged,
        "size_px": list(size),
        "pixel_m": px_m,
        "decimation": comps[0]["decimation"],
        "false_colour_only": sum(o["false_colour_only"] for o in merged),
        "note": (
            f"Detected on true colour and {len(comps) - 1} other composites ({n_vns} VIS/NIR/SWIR); "
            "objects found only in false colour match their background in true colour."
            + ("" if n_vns >= MIN_VIS_NIR_SWIR else " The cube does not reach the SWIR, so spread triplets stand in.")
        ),
    }
