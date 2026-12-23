"""Raster reading through GDAL: geometry, band wavelengths, sampled pixels."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from osgeo import gdal, osr

from .util import load_data

gdal.UseExceptions()
osr.UseExceptions()

_WL_UNITS = {
    "nanometers": 1.0,
    "nm": 1.0,
    "micrometers": 1000.0,
    "um": 1000.0,
    "µm": 1000.0,
    "microns": 1000.0,
    "millimeters": 1e6,
}


def open_raster(path: str | Path) -> gdal.Dataset:
    """Open a raster; for containers (HDF, NetCDF, SAFE) pick the largest subdataset."""
    ds = gdal.Open(str(path))
    if ds.RasterCount == 0:
        subs = ds.GetSubDatasets()
        if not subs:
            raise ValueError(f"<{path}> has no raster bands and no subdatasets.")
        best, best_n = None, -1
        for name, _desc in subs:
            try:
                sd = gdal.Open(name)
            except RuntimeError:
                continue
            n = sd.RasterXSize * sd.RasterYSize * sd.RasterCount
            if n > best_n:
                best, best_n = sd, n
        if best is None:
            raise ValueError(f"None of the subdatasets of <{path}> could be opened.")
        return best
    return ds


def is_georeferenced(ds: gdal.Dataset) -> bool:
    gt = ds.GetGeoTransform(can_return_null=True)
    return bool(ds.GetProjection() or ds.GetGCPCount()) and (gt is not None and gt != (0, 1, 0, 0, 0, 1) or ds.GetGCPCount() > 0)


def _to_wgs84(ds: gdal.Dataset):
    srs = osr.SpatialReference()
    wkt = ds.GetProjection() or ds.GetGCPProjection()
    if not wkt:
        return None
    srs.ImportFromWkt(wkt)
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(4326)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return osr.CoordinateTransformation(srs, dst)


def pixel_to_lonlat(ds: gdal.Dataset, col: float, row: float) -> tuple[float, float] | None:
    tr = _to_wgs84(ds)
    if tr is None:
        return None
    gt = ds.GetGeoTransform(can_return_null=True)
    if gt is None or gt == (0, 1, 0, 0, 0, 1):
        if ds.GetGCPCount() == 0:
            return None
        t = gdal.Transformer(ds, None, ["METHOD=GCP_POLYNOMIAL"])
        ok, (x, y, _z) = t.TransformPoint(0, col, row)
        if not ok:
            return None
    else:
        x = gt[0] + col * gt[1] + row * gt[2]
        y = gt[3] + col * gt[4] + row * gt[5]
    lon, lat, _ = tr.TransformPoint(x, y)
    return lon, lat


def lonlat_to_pixel(ds: gdal.Dataset, lon: float, lat: float) -> tuple[float, float] | None:
    tr = _to_wgs84(ds)
    gt = ds.GetGeoTransform(can_return_null=True)
    if tr is None or gt is None:
        return None
    src = osr.SpatialReference()
    src.ImportFromEPSG(4326)
    src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    dst = osr.SpatialReference()
    dst.ImportFromWkt(ds.GetProjection())
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    inv = osr.CoordinateTransformation(src, dst)
    x, y, _ = inv.TransformPoint(lon, lat)
    igt = gdal.InvGeoTransform(gt)
    if igt is None:
        return None
    col = igt[0] + x * igt[1] + y * igt[2]
    row = igt[3] + x * igt[4] + y * igt[5]
    return col, row


def pixel_size_m(ds: gdal.Dataset) -> float | None:
    """Approximate ground pixel size in metres (geographic CRS handled)."""
    gt = ds.GetGeoTransform(can_return_null=True)
    if gt is None or gt == (0, 1, 0, 0, 0, 1):
        return None
    srs = osr.SpatialReference()
    if not ds.GetProjection():
        return None
    srs.ImportFromWkt(ds.GetProjection())
    px = abs(gt[1])
    if srs.IsGeographic():
        c = pixel_to_lonlat(ds, ds.RasterXSize / 2, ds.RasterYSize / 2)
        lat = c[1] if c else 0.0
        return px * 111320.0 * max(np.cos(np.radians(lat)), 0.01)
    return px * srs.GetLinearUnits()


def band_wavelengths(ds: gdal.Dataset, path: Path) -> list[float | None]:
    """Centre wavelength (nm) for each band, from metadata or known sensors."""
    n = ds.RasterCount
    out: list[float | None] = [None] * n
    for i in range(n):
        b = ds.GetRasterBand(i + 1)
        md = {k.lower(): v for k, v in (b.GetMetadata() or {}).items()}
        md.update({k.lower(): v for k, v in (b.GetMetadata("IMAGERY") or {}).items()})
        if "central_wavelength_um" in md:
            out[i] = float(md["central_wavelength_um"]) * 1000
            continue
        wl = md.get("wavelength") or md.get("center_wavelength") or md.get("wavelength_nm")
        if wl:
            unit = (md.get("wavelength_units") or md.get("wavelength_unit") or "").lower()
            try:
                v = float(re.findall(r"[\d.]+", wl)[0])
            except (IndexError, ValueError):
                continue
            scale = _WL_UNITS.get(unit, 1000.0 if v < 30 else 1.0)
            out[i] = v * scale
            continue
        desc = (b.GetDescription() or "").strip()
        m = re.search(r"(\d{3,4}(?:\.\d+)?)\s*(nm|nanomet)", desc, re.I)
        if m:
            out[i] = float(m.group(1))
            continue
        m = re.search(r"(\d+(?:\.\d+)?)\s*(um|µm|microm)", desc, re.I)
        if m:
            out[i] = float(m.group(1)) * 1000
            continue
        out[i] = _band_name_to_nm(desc) or _band_name_to_nm(path.stem if n == 1 else "")
    if all(v is None for v in out):
        out = _envi_header_wavelengths(path, n) or out
    return out


_COLOUR_NAMES = {
    "coastal": 443,
    "blue": 490,
    "green": 560,
    "yellow": 605,
    "red": 665,
    "rededge": 717,
    "red edge": 717,
    "re": 717,
    "nir": 842,
    "swir1": 1610,
    "swir 1": 1610,
    "swir2": 2190,
    "swir 2": 2190,
    "tir": 10900,
    "lwir": 11000,
    "thermal": 10900,
}


def _band_name_to_nm(name: str) -> float | None:
    if not name:
        return None
    s2 = load_data("sensors.json")["bands_nm"]["sentinel2"]
    m = re.search(r"(?:^|[_\-. ])B(\d\d|8A)(?:$|[_\-. ])", name, re.I)
    if m and m.group(1).upper() in s2:
        return float(s2[m.group(1).upper()])
    m = re.search(r"(?:^|_)(?:SR_|ST_)?B(\d{1,2})$", name, re.I)
    if m and re.search(r"L[CO]0[89]", name):
        return float(load_data("sensors.json")["bands_nm"]["landsat89"].get(f"B{int(m.group(1))}") or 0) or None
    low = name.lower()
    for key in sorted(_COLOUR_NAMES, key=len, reverse=True):
        if re.search(rf"(^|[^a-z]){re.escape(key)}($|[^a-z])", low):
            return float(_COLOUR_NAMES[key])
    return None


def _envi_header_wavelengths(path: Path, n: int) -> list[float | None] | None:
    for hdr in (path.with_suffix(".hdr"), Path(str(path) + ".hdr")):
        if hdr.exists():
            txt = hdr.read_text(errors="replace")
            m = re.search(r"wavelength\s*=\s*\{([^}]*)\}", txt, re.I)
            if not m:
                return None
            vals = [float(v) for v in re.findall(r"[-\d.eE]+", m.group(1))]
            unit = re.search(r"wavelength units\s*=\s*(\w+)", txt, re.I)
            scale = _WL_UNITS.get(unit.group(1).lower(), 1.0) if unit else (1000.0 if vals and max(vals) < 30 else 1.0)
            if len(vals) == n:
                return [v * scale for v in vals]
    return None


def envi_header_time(path: Path) -> tuple[str | None, str | None]:
    """Acquisition time from an ENVI header, as (ISO UTC, basis).

    Reads ``acquisition time = 2026-04-02T10:11:49Z`` (ISO with a zone), or the
    HySpex pair ``acquisition date`` / ``acquisition start time``, which the
    HySpex recorder writes in UTC.
    """
    for hdr in (path.with_suffix(".hdr"), Path(str(path) + ".hdr")):
        if not hdr.exists():
            continue
        txt = hdr.read_text(errors="replace")
        m = re.search(
            r"^\s*acquisition time\s*=\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?)(Z|[+-]\d{2}:?\d{2})?", txt, re.I | re.M
        )
        if m:
            return m.group(1) + (m.group(2) or "Z").replace("Z", "+00:00"), f"ENVI header {hdr.name}: acquisition time"
        d = re.search(r"^\s*acquisition date\s*=\s*(\d{4}-\d{2}-\d{2})", txt, re.I | re.M)
        t = re.search(r"^\s*acquisition start time\s*=\s*(\d{1,2}:\d{2}:\d{2})", txt, re.I | re.M)
        if d and t:
            return (
                f"{d.group(1)}T{t.group(1).zfill(8)}+00:00",
                f"ENVI header {hdr.name}: HySpex acquisition date and start time (UTC)",
            )
    return None, None


def read_sample(
    ds: gdal.Dataset,
    max_px: int = 768,
    bands: list[int] | None = None,
    window: tuple[int, int, int, int] | None = None,
    nearest: bool = False,
) -> np.ndarray:
    """Read a decimated (bands, rows, cols) float32 array; nodata becomes NaN.

    ``nearest`` samples instead of averaging, so that undeclared fill values
    are not blended with real ones (DEM sentinels such as -9999).
    """
    x0, y0, w, h = window or (0, 0, ds.RasterXSize, ds.RasterYSize)
    scale = max(w, h) / max_px if max(w, h) > max_px else 1.0
    bw, bh = max(1, int(w / scale)), max(1, int(h / scale))
    idx = bands or list(range(1, ds.RasterCount + 1))
    out = np.empty((len(idx), bh, bw), dtype=np.float32)
    for k, b in enumerate(idx):
        band = ds.GetRasterBand(b)
        arr = band.ReadAsArray(
            x0,
            y0,
            w,
            h,
            buf_xsize=bw,
            buf_ysize=bh,
            resample_alg=gdal.GRIORA_Average if scale > 1 and not nearest else gdal.GRIORA_NearestNeighbour,
        )
        if np.iscomplexobj(arr):
            arr = np.abs(arr)
        a = arr.astype(np.float32)
        nd = band.GetNoDataValue()
        if nd is not None:
            a[a == nd] = np.nan
        sc, off = band.GetScale(), band.GetOffset()
        if sc not in (None, 1.0) or off not in (None, 0.0):
            a = a * (sc or 1.0) + (off or 0.0)
        out[k] = a
    return out


def info(path: str | Path) -> dict:
    """Compact geometry and band description of a raster."""
    p = Path(path)
    ds = open_raster(p)
    d: dict = {
        "driver": ds.GetDriver().ShortName,
        "size": [ds.RasterXSize, ds.RasterYSize],
        "bands": ds.RasterCount,
        "dtype": gdal.GetDataTypeName(ds.GetRasterBand(1).DataType),
        "georeferenced": is_georeferenced(ds),
        "subdatasets": len(gdal.Open(str(p)).GetSubDatasets() or []),
        "description": ds.GetDescription(),
    }
    if d["georeferenced"]:
        srs = osr.SpatialReference()
        wkt = ds.GetProjection() or ds.GetGCPProjection()
        srs.ImportFromWkt(wkt)
        if not srs.GetAuthorityCode(None):
            try:
                srs.AutoIdentifyEPSG()
            except RuntimeError:
                pass
        d["crs"] = f"{srs.GetAuthorityName(None) or ''}:{srs.GetAuthorityCode(None) or ''} {srs.GetName()}"
        corners = [
            pixel_to_lonlat(ds, c, r)
            for c, r in ((0, 0), (ds.RasterXSize, 0), (ds.RasterXSize, ds.RasterYSize), (0, ds.RasterYSize))
        ]
        corners = [c for c in corners if c]
        if corners:
            lons = [c[0] for c in corners]
            lats = [c[1] for c in corners]
            d["bbox_wgs84"] = [round(min(lons), 6), round(min(lats), 6), round(max(lons), 6), round(max(lats), 6)]
            ctr = pixel_to_lonlat(ds, ds.RasterXSize / 2, ds.RasterYSize / 2)
            d["center_lonlat"] = [round(ctr[0], 6), round(ctr[1], 6)] if ctr else None
        px = pixel_size_m(ds)
        if px:
            d["pixel_size_m"] = round(px, 4)
            d["extent_km"] = [round(px * ds.RasterXSize / 1000, 3), round(px * ds.RasterYSize / 1000, 3)]
    wl = band_wavelengths(ds, p)
    if any(wl):
        d["wavelengths_nm"] = [round(v, 1) if v else None for v in wl]
    descs = [ds.GetRasterBand(i + 1).GetDescription() for i in range(min(ds.RasterCount, 12))]
    if any(descs):
        d["band_descriptions"] = descs
    ci = [
        gdal.GetColorInterpretationName(ds.GetRasterBand(i + 1).GetColorInterpretation()) for i in range(min(ds.RasterCount, 6))
    ]
    d["color_interp"] = ci
    d["has_color_table"] = ds.GetRasterBand(1).GetColorTable() is not None
    md = ds.GetMetadata() or {}
    keep = {k: v for k, v in md.items() if len(str(v)) < 200}
    if keep:
        d["metadata"] = dict(list(keep.items())[:40])
    return d
