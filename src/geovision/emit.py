"""NASA EMIT L1B/L2A NetCDF (swath geometry with lat/lon and GLT arrays).

Reflectance is stored as (downtrack, crosstrack, bands), wavelengths and the
good-band mask in ``sensor_band_parameters``, per-pixel lon/lat in
``location``. GDAL's band model does not fit this layout, so the cube is read
with netCDF4 directly.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_VARS = ("reflectance", "radiance", "mask")


def is_emit(path: Path) -> bool:
    return path.suffix.lower() == ".nc" and re.match(r"EMIT_L[12][AB]_", path.name) is not None


def _open(path: Path):
    import netCDF4

    return netCDF4.Dataset(str(path))


def describe(path: Path) -> dict:
    with _open(path) as d:
        var = next(v for v in _VARS if v in d.variables)
        rows, cols, nb = d.variables[var].shape
        wl = np.asarray(d.groups["sensor_band_parameters"].variables["wavelengths"][:], float)
        good = (
            np.asarray(d.groups["sensor_band_parameters"].variables["good_wavelengths"][:]).astype(bool)
            if "good_wavelengths" in d.groups["sensor_band_parameters"].variables
            else np.ones(nb, bool)
        )
        lat = np.asarray(d.groups["location"].variables["lat"][::8, ::8], float)
        lon = np.asarray(d.groups["location"].variables["lon"][::8, ::8], float)
        start = getattr(d, "time_coverage_start", None)
    return {
        "variable": var,
        "shape": [rows, cols, nb],
        "wavelengths": wl,
        "good": good,
        "center_lonlat": [float(np.nanmean(lon)), float(np.nanmean(lat))],
        "bbox_wgs84": [float(np.nanmin(lon)), float(np.nanmin(lat)), float(np.nanmax(lon)), float(np.nanmax(lat))],
        "time_coverage_start": start,
        "pixel_size_m": 60.0,
    }


def sample(
    path: Path, max_px: int = 256, bands: list[int] | None = None, window: tuple[int, int, int, int] | None = None
) -> np.ndarray:
    """(bands, rows, cols) float32 with fill values as NaN; ``bands`` are 0-based."""
    with _open(path) as d:
        var = next(v for v in _VARS if v in d.variables)
        v = d.variables[var]
        rows, cols, nb = v.shape
        x0, y0, w, h = window or (0, 0, cols, rows)
        step = max(1, int(np.ceil(max(w, h) / max_px)))
        b = list(range(nb)) if bands is None else bands
        a = np.asarray(v[y0 : y0 + h : step, x0 : x0 + w : step, :], dtype=np.float32)[:, :, b]
    a[(a <= -9000) | ~np.isfinite(a)] = np.nan
    return np.moveaxis(a, -1, 0)


def pixel_of(path: Path, lon: float, lat: float) -> tuple[int, int]:
    with _open(path) as d:
        la = np.asarray(d.groups["location"].variables["lat"][:], float)
        lo = np.asarray(d.groups["location"].variables["lon"][:], float)
    dist = (la - lat) ** 2 + ((lo - lon) * np.cos(np.radians(lat))) ** 2
    r, c = np.unravel_index(np.nanargmin(dist), dist.shape)
    if dist[r, c] > (0.002) ** 2:
        raise ValueError("The point is outside the EMIT scene.")
    return int(c), int(r)
