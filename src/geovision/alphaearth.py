# SPDX-License-Identifier: Unlicense
"""Context at 10 m from AlphaEarth Foundations annual embeddings, read from local files.

Each 10 m pixel of a year carries a 64-dimensional unit vector that
summarises what optical, radar, LiDAR and climate data saw there during that
year. Two pixels with similar vectors are similar places; one pixel whose
vector turns between two years has changed. Three queries:

- ``profile``: the vector at a place for every local year, and how far each
  year turned from the one before (1 - cosine);
- ``similar``: where else in the local file the place's vector recurs;
- ``change``: how much every pixel turned between two years.

Nothing is downloaded here: the embeddings are read from GeoTIFFs saved once
under ~/GISDATA/AlphaEarth (``GEOVISION_AEF`` overrides), named
``aef_<year>_*.tif`` (int8, 64 bands, no data -128, as distributed). The
Satellite Embedding dataset is produced by Google and Google DeepMind
(CC-BY 4.0); see Brown et al., AlphaEarth Foundations, arXiv:2507.22291 (2025).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from .util import CACHE_DIR

NODATA = -128


def root() -> Path:
    return Path(os.environ.get("GEOVISION_AEF", Path.home() / "GISDATA" / "AlphaEarth"))


def dequantise(a: np.ndarray) -> np.ndarray:
    """int8 -> float, as documented by Google: (v / 127.5)^2 * sign(v); no data -> NaN."""
    a = np.asarray(a)
    f = (a.astype(np.float32) / 127.5) ** 2 * np.sign(a)
    f[a == NODATA] = np.nan
    return f


def files_at(lon: float, lat: float) -> dict[int, Path]:
    """Local embedding files covering a point, by year."""
    from osgeo import gdal

    from .raster import lonlat_to_pixel

    out: dict[int, Path] = {}
    for f in sorted(root().rglob("aef_*.tif")):
        m = re.match(r"aef_(\d{4})_", f.name)
        if not m or ".part" in f.name or ".raw" in f.name:
            continue
        ds = gdal.Open(str(f))
        px = lonlat_to_pixel(ds, lon, lat) if ds is not None else None
        if px and 0 <= px[0] < ds.RasterXSize and 0 <= px[1] < ds.RasterYSize:
            out.setdefault(int(m.group(1)), f)
    return out


def _read(f: Path, window: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """(rows, cols, 64) unit vectors, NaN where no data."""
    from osgeo import gdal

    ds = gdal.Open(str(f))
    x0, y0, w, h = window or (0, 0, ds.RasterXSize, ds.RasterYSize)
    return np.moveaxis(dequantise(ds.ReadAsArray(x0, y0, w, h)), 0, -1)


def _vector_at(f: Path, lon: float, lat: float, half: int = 1) -> np.ndarray:
    from osgeo import gdal

    from .raster import lonlat_to_pixel

    ds = gdal.Open(str(f))
    c, r = (int(v) for v in lonlat_to_pixel(ds, lon, lat))
    x0, y0 = max(0, c - half), max(0, r - half)
    v = _read(f, (x0, y0, min(ds.RasterXSize, c + half + 1) - x0, min(ds.RasterYSize, r + half + 1) - y0))
    v = np.nanmean(v.reshape(-1, v.shape[-1]), axis=0)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n == 0:
        raise ValueError(f"No embedding at {lon}, {lat} in {f.name}.")
    return v / n


def _need(lon: float, lat: float) -> dict[int, Path]:
    fs = files_at(lon, lat)
    if not fs:
        raise FileNotFoundError(
            f"No AlphaEarth embedding file covers {lat:.5f}, {lon:.5f} under {root()}. Ask the user to download "
            "the area once (Source Cooperative, tge-labs/aef/v1/annual; index aef_index_stac_geoparquet.parquet), "
            "as aef_<year>_<name>.tif."
        )
    return fs


def profile(lon: float, lat: float) -> dict:
    """The place's vector in every local year and how much it turned year to year."""
    fs = _need(lon, lat)
    years = sorted(fs)
    vecs = {y: _vector_at(fs[y], lon, lat) for y in years}
    steps = [
        {"from": a, "to": b, "change": round(float(1 - vecs[a] @ vecs[b]), 4)} for a, b in zip(years, years[1:], strict=False)
    ]
    last = vecs[years[-1]]
    return {
        "years": years,
        "change_year_to_year": steps,
        "similarity_to_latest": {y: round(float(vecs[y] @ last), 4) for y in years},
        "guide": "change = 1 - cosine of the 64-d embeddings: below about 0.05 the place stayed the same kind of "
        "place; above about 0.2 something changed there (land cover, building, water, cultivation). Compare with "
        "neighbours through query=change before reading meaning into one pixel.",
    }


def _blobs(score: np.ndarray, thr: float, ds, top: int, larger: bool = True) -> list[dict]:
    from scipy import ndimage

    from .raster import pixel_to_lonlat

    m = (score >= thr) if larger else (score <= thr)
    lab, n = ndimage.label(m & np.isfinite(score))
    if not n:
        return []
    idx = np.arange(1, n + 1)
    size = ndimage.sum(np.ones_like(score), lab, idx)
    mean = ndimage.mean(np.nan_to_num(score), lab, idx)
    com = ndimage.center_of_mass(np.ones_like(score), lab, idx)
    px = abs(ds.GetGeoTransform()[1])
    out = []
    for i in np.argsort(-np.asarray(size))[:top]:
        r, c = com[i]
        ll = pixel_to_lonlat(ds, c + 0.5, r + 0.5)
        out.append(
            {
                "lon": round(ll[0], 6),
                "lat": round(ll[1], 6),
                "area_ha": round(float(size[i]) * px * px / 1e4, 2),
                "mean": round(float(mean[i]), 3),
            }
        )
    return out


def _write(name: str, arr: np.ndarray, ds) -> str:
    from osgeo import gdal

    d = CACHE_DIR / "alphaearth"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{name}.tif"
    o = gdal.GetDriverByName("GTiff").Create(str(out), arr.shape[1], arr.shape[0], 1, gdal.GDT_Float32, ["COMPRESS=DEFLATE"])
    o.SetGeoTransform(ds.GetGeoTransform())
    o.SetProjection(ds.GetProjection())
    o.GetRasterBand(1).WriteArray(np.nan_to_num(arr, nan=-9999))
    o.GetRasterBand(1).SetNoDataValue(-9999)
    o = None
    return str(out)


def similar(lon: float, lat: float, year: int | None = None, threshold: float = 0.9, top: int = 10) -> dict:
    """Where else the place's 10 m embedding recurs in the local file (cosine >= threshold)."""
    from osgeo import gdal

    fs = _need(lon, lat)
    year = year or max(fs)
    if year not in fs:
        raise ValueError(f"No local file for {year}; local years: {sorted(fs)}.")
    q = _vector_at(fs[year], lon, lat)
    ds = gdal.Open(str(fs[year]))
    cos = _read(fs[year]) @ q
    fin = cos[np.isfinite(cos)]
    return {
        "year": year,
        "file": fs[year].name,
        "share_of_area_at_or_above": round(float((fin >= threshold).mean()), 4),
        "cosine_p50_p99": [round(float(np.quantile(fin, p)), 3) for p in (0.5, 0.99)],
        "largest_similar_areas": _blobs(cos, threshold, ds, top),
        "similarity_raster": _write(f"similar_{year}_{lon:.5f}_{lat:.5f}", cos, ds),
        "guide": "Cosine of the embeddings, 1 = same kind of place. Similar areas share the year's land cover, "
        "texture and seasonal behaviour, not a name: read their places with name_place.",
    }


def change(lon: float, lat: float, year_a: int | None = None, year_b: int | None = None, top: int = 10) -> dict:
    """How much every pixel of the local file turned between two years (1 - cosine)."""
    from osgeo import gdal

    fs = _need(lon, lat)
    years = sorted(fs)
    year_a, year_b = year_a or years[0], year_b or years[-1]
    for y in (year_a, year_b):
        if y not in fs:
            raise ValueError(f"No local file for {y}; local years: {years}.")
    a, b = _read(fs[year_a]), _read(fs[year_b])
    if a.shape != b.shape:
        raise ValueError(f"{fs[year_a].name} and {fs[year_b].name} are on different grids.")
    ch = 1 - np.einsum("rcb,rcb->rc", a, b)
    ds = gdal.Open(str(fs[year_b]))
    fin = ch[np.isfinite(ch)]
    med = float(np.median(fin))
    # Robust: a change well above the year-to-year noise, whatever its extent.
    thr = max(0.2, med + 6 * 1.4826 * float(np.median(np.abs(fin - med))))
    here = profile(lon, lat)
    return {
        "years": [year_a, year_b],
        "change_p50_p90_p99": [round(float(np.quantile(fin, p)), 3) for p in (0.5, 0.9, 0.99)],
        "threshold": round(thr, 3),
        "share_changed": round(float((fin >= thr).mean()), 4),
        "largest_changed_areas": _blobs(ch, thr, ds, top),
        "at_the_place": next(
            (s for s in here["change_year_to_year"] if s["from"] == year_a and s["to"] == year_b),
            {
                "from": year_a,
                "to": year_b,
                "change": round(float(1 - _vector_at(fs[year_a], lon, lat) @ _vector_at(fs[year_b], lon, lat)), 4),
            },
        ),
        "change_raster": _write(f"change_{year_a}_{year_b}_{lon:.5f}_{lat:.5f}", ch, ds),
        "guide": "1 - cosine between the two years' embeddings; the threshold is the larger of 0.2 and the median "
        "plus six robust standard deviations. Years differ a little everywhere (weather, phenology): look for compact areas well above the "
        "median, then at the imagery.",
    }
