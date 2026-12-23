"""Render any supported input as a PNG an LLM can look at.

Non-visual data (multispectral, hyperspectral, thermal, SAR, DEM, LiDAR) is
turned into an interpretable picture: true or false colour composites,
colour-mapped temperature, backscatter in dB, hillshade, elevation grids.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image as PILImage
from PIL import ImageOps

from .analysis import band_roles

STYLES = ("auto", "true", "cir", "swir", "ndvi", "thermal", "sar", "hillshade", "elevation", "height", "classification", "bands")


def _stretch(a: np.ndarray, lo: float = 2, hi: float = 98) -> np.ndarray:
    v = a[np.isfinite(a)]
    if v.size == 0:
        return np.zeros(a.shape, np.uint8)
    p0, p1 = np.percentile(v, lo), np.percentile(v, hi)
    if p1 <= p0:
        p1 = p0 + 1e-6
    out = np.clip((a - p0) / (p1 - p0), 0, 1)
    out[~np.isfinite(out)] = 0
    return (out * 255).astype(np.uint8)


def _cmap(a8: np.ndarray, cmap: int, mask: np.ndarray | None = None) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.applyColorMap(a8, cmap), cv2.COLOR_BGR2RGB)
    if mask is not None:
        rgb[mask] = 0
    return rgb


def hillshade(z: np.ndarray, px: float = 1.0, az: float = 315, alt: float = 45) -> np.ndarray:
    zf = np.nan_to_num(z, nan=float(np.nanmean(z)) if np.isfinite(z).any() else 0)
    gy, gx = np.gradient(zf, px)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    azr, altr = np.radians(360 - az + 90), np.radians(alt)
    hs = np.sin(altr) * np.sin(slope) + np.cos(altr) * np.cos(slope) * np.cos(azr - aspect)
    return (np.clip(hs, 0, 1) * 255).astype(np.uint8)


def _png(rgb: np.ndarray, max_px: int) -> bytes:
    im = PILImage.fromarray(rgb)
    im.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def height_above_ground(grid: np.ndarray, px: float) -> np.ndarray:
    """Height above local ground: the max-z grid minus a smoothed 30 m minimum filter of it."""
    import cv2

    k = max(3, int(30 / max(px, 1e-6)) | 1)
    filled = np.nan_to_num(grid, nan=float(np.nanmax(grid)))
    ground = cv2.GaussianBlur(cv2.erode(filled, np.ones((k, k), np.uint8)), (k, k), 0)
    return np.clip(grid - ground, 0, None)


def render(
    path: Path,
    modality: str,
    style: str = "auto",
    max_px: int = 1024,
    window: tuple[float, float, float, float] | None = None,
    bands: list[int] | None = None,
) -> tuple[bytes, str]:
    """Return (png_bytes, caption). ``window`` is (x0, y0, x1, y1) in 0-1 image fractions."""
    if style not in STYLES:
        raise ValueError(f"Unknown style '{style}'; choose one of {', '.join(STYLES)}.")
    if modality == "lidar":
        from .lidar import rasterise, read_header

        mode = "classification" if style == "classification" else "elevation"
        grid = rasterise(path, max_px, mode)
        if grid is None:
            raise ValueError("Compressed LAZ: install PDAL or laspy[lazrs] to render it.")
        if mode == "classification":
            g = np.nan_to_num(grid, nan=0).astype(np.uint8)
            pal = np.zeros((256, 3), np.uint8)
            pal[1] = (150, 150, 150)
            pal[2] = (165, 120, 70)
            pal[3] = (170, 220, 120)
            pal[4] = (90, 180, 60)
            pal[5] = (20, 110, 30)
            pal[6] = (220, 40, 40)
            pal[9] = (40, 90, 220)
            pal[17] = (240, 200, 0)
            pal[14] = pal[15] = (255, 0, 255)
            pal[64] = (255, 140, 0)
            pal[67] = (200, 80, 160)
            return (
                _png(pal[g], max_px),
                "LiDAR dominant class per cell: brown ground, greens vegetation (light to dark = low to high), red building, blue water, yellow bridge, magenta wires/towers.",
            )
        hd = read_header(path)
        b = hd["bounds"]
        px = max(b[3] - b[0], b[4] - b[1]) / max(grid.shape)
        if style == "height":
            hag = height_above_ground(grid, px)
            a8 = (np.clip(np.nan_to_num(hag) / max(float(np.nanpercentile(hag, 99.5)), 1.0), 0, 1) * 255).astype(np.uint8)
            return (
                _png(_cmap(a8, cv2.COLORMAP_MAGMA, ~np.isfinite(grid)), max_px),
                f"LiDAR height above local ground (magma: black 0 m to yellow {float(np.nanpercentile(hag, 99.5)):.0f} m); cell {px:.2f} units.",
            )
        hs = hillshade(grid, px).astype(np.float32) / 255
        col = _cmap(_stretch(grid), cv2.COLORMAP_TURBO, ~np.isfinite(grid)).astype(np.float32)
        rgb = (col * (0.45 + 0.55 * hs[..., None])).astype(np.uint8)
        return _png(
            rgb, max_px
        ), f"LiDAR max-height grid (turbo colours, blue low to red high) with hillshade; cell {px:.2f} units."

    from . import emit

    if emit.is_emit(path):
        dsc = emit.describe(path)
        wl = [float(w) if g else None for w, g in zip(dsc["wavelengths"], dsc["good"], strict=False)]
        roles = band_roles(wl)
        rows, cols, _ = dsc["shape"]
        win = None
        if window:
            x0, y0, x1, y1 = window
            win = (int(x0 * cols), int(y0 * rows), max(1, int((x1 - x0) * cols)), max(1, int((y1 - y0) * rows)))
        combos = {"true": ("red", "green", "blue"), "cir": ("nir", "red", "green"), "swir": ("swir2", "nir", "red")}
        st = "true" if style == "auto" else style
        if bands:
            idx, caption = [b - 1 for b in bands], f"EMIT bands {bands} as RGB."
        elif st in combos:
            idx = [roles[r] for r in combos[st]]
            caption = f"EMIT {st} composite ({', '.join(f'{wl[i]:.0f} nm' for i in idx)}), swath geometry (not north-up)."
        else:
            raise ValueError(f"Style '{style}' is not available for EMIT; use true, cir, swir or bands.")
        arr = emit.sample(path, max_px, idx, win)
        rgb = np.dstack([_stretch(a) for a in arr])
        return _png(rgb, max_px), caption

    from .raster import band_wavelengths, open_raster, pixel_size_m, read_sample

    ds = open_raster(path)
    win = None
    if window:
        x0, y0, x1, y1 = window
        W, H = ds.RasterXSize, ds.RasterYSize
        win = (int(x0 * W), int(y0 * H), max(1, int((x1 - x0) * W)), max(1, int((y1 - y0) * H)))
    wl = band_wavelengths(ds, path)
    roles = band_roles(wl)
    nb = ds.RasterCount

    if style == "auto":
        style = {
            "thermal_radiometric": "thermal",
            "thermal_rendered": "true",
            "sar": "sar",
            "sar_complex": "sar",
            "dem": "hillshade",
            "night_lights": "thermal",
        }.get(modality, "true")
        if modality in ("multispectral", "hyperspectral") and not {"red", "green", "blue"} <= set(roles):
            style = "cir" if {"nir", "red", "green"} <= set(roles) else "bands"
    caption = ""
    if style in ("true", "cir", "swir", "bands"):
        if bands:
            idx = bands
            caption = f"Bands {idx} as RGB, 2-98 % stretch."
        elif style == "true" and {"red", "green", "blue"} <= set(roles):
            idx = [roles["red"] + 1, roles["green"] + 1, roles["blue"] + 1]
            caption = "True colour (R, G, B), 2-98 % stretch."
        elif style == "cir" and {"nir", "red", "green"} <= set(roles):
            idx = [roles["nir"] + 1, roles["red"] + 1, roles["green"] + 1]
            caption = "Colour infrared (NIR, R, G): vegetation red, water dark, built-up cyan/grey."
        elif style == "swir" and {"swir2", "nir", "red"} <= set(roles):
            idx = [roles["swir2"] + 1, roles["nir"] + 1, roles["red"] + 1]
            caption = (
                "SWIR composite (SWIR2, NIR, R): bare soil/rock pink-brown, vegetation green, burn scars dark red, water black."
            )
        elif nb >= 3:
            idx = [1, 2, 3]
            caption = "Bands 1, 2, 3 as RGB."
        else:
            idx = [1]
            caption = "Band 1 in grey levels."
        arr = read_sample(ds, max_px, idx, win)
        if ds.GetRasterBand(1).DataType == 1 and not bands and style == "true" and nb in (3, 4):
            rgb = np.nan_to_num(np.moveaxis(arr[:3], 0, -1), nan=0).astype(np.uint8)
            caption = "Image as delivered (8-bit)."
        else:
            chans = [_stretch(a) for a in arr]
            rgb = np.dstack(chans if len(chans) == 3 else chans * 3)
        if path.suffix.lower() in (".jpg", ".jpeg") and win is None:
            im = ImageOps.exif_transpose(PILImage.open(path).convert("RGB"))
            im.thumbnail((max_px, max_px))
            rgb = np.asarray(im)
        return _png(rgb, max_px), caption
    if style == "ndvi":
        if not {"nir", "red"} <= set(roles):
            raise ValueError("No red/NIR bands identified for NDVI.")
        arr = read_sample(ds, max_px, [roles["nir"] + 1, roles["red"] + 1], win)
        with np.errstate(divide="ignore", invalid="ignore"):
            nd = (arr[0] - arr[1]) / (arr[0] + arr[1])
        a8 = (np.clip((np.nan_to_num(nd, nan=-1) + 0.2) / 1.1, 0, 1) * 255).astype(np.uint8)
        return (
            _png(_cmap(a8, cv2.COLORMAP_SUMMER, ~np.isfinite(nd)), max_px),
            "NDVI from -0.2 (dark green-blue) to 0.9 (yellow); no data black.",
        )
    b = (bands or [roles.get("tir", 0) + 1 if "tir" in roles else 1])[:1]
    arr = read_sample(ds, max_px, b, win)[0]
    if style == "thermal":
        return _png(
            _cmap(_stretch(arr, 1, 99.5), cv2.COLORMAP_INFERNO, ~np.isfinite(arr)), max_px
        ), "Thermal, inferno colour map: black cold, yellow-white hot (1-99.5 % stretch)."
    if style == "sar":
        with np.errstate(divide="ignore", invalid="ignore"):
            db = (
                arr
                if np.nanmedian(arr) < 0
                else 10 * np.log10(np.where(arr > 0, arr, np.nan) ** (1 if np.nanmedian(arr) < 5 else 2))
            )
        return _png(
            np.dstack([_stretch(db)] * 3), max_px
        ), "SAR backscatter in dB (grey): dark = smooth (water, tarmac, slicks), bright = rough/metal/buildings."
    if style in ("hillshade", "elevation"):
        px = pixel_size_m(ds) or 1.0
        px *= max(ds.RasterXSize, ds.RasterYSize) / max(arr.shape)
        hs = hillshade(arr, px).astype(np.float32) / 255
        col = _cmap(
            _stretch(arr), cv2.COLORMAP_TURBO if style == "elevation" else cv2.COLORMAP_VIRIDIS, ~np.isfinite(arr)
        ).astype(np.float32)
        rgb = (col * (0.4 + 0.6 * hs[..., None])).astype(np.uint8)
        return _png(
            rgb, max_px
        ), f"Elevation colours with hillshade (sun NW 45 deg); low dark blue/purple, high yellow. Cell about {px:.1f} m."
    raise ValueError(f"Style '{style}' does not apply to this input.")
