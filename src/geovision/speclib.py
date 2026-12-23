"""Match a pixel spectrum against the local spectral library store.

The store is the Hive-partitioned Parquet library shared by the i.hyper.*
addons (default ~/grassdata/hyperspeclib, GEOVISION_SPECLIB to change it):
one row per spectrum with ``wavelengths`` and ``values`` lists. Library
spectra are linearly interpolated onto the query bands and ranked by the
Spectral Angle Mapper (SAM), optionally on continuum-removed spectra, which
compares absorption-feature shapes rather than brightness.
"""

from __future__ import annotations

import heapq
import json
import os
from pathlib import Path

import numpy as np

PUBLIC_SOURCES = ["usgs_splib07", "relab", "gsti", "zenodo"]
LARGE_SOURCES = ["ecosis", "ossl"]


def store_root() -> Path:
    """The local store: GEOVISION_SPECLIB, else ~/grassdata/hyperspeclib, else ~/DBDATA/hyperspeclib."""
    if os.environ.get("GEOVISION_SPECLIB"):
        return Path(os.environ["GEOVISION_SPECLIB"])
    for cand in (Path.home() / "grassdata" / "hyperspeclib", Path.home() / "DBDATA" / "hyperspeclib"):
        if cand.exists():
            return cand
    return Path.home() / "grassdata" / "hyperspeclib"


def default_sources() -> list[str]:
    """Public partitions plus every local (site) partition found in the store.

    A site's own field spectra sit in their own ``source_database=<name>``
    partition; GEOVISION_SPECLIB_SOURCES (comma list) replaces the whole default.
    """
    if os.environ.get("GEOVISION_SPECLIB_SOURCES"):
        return [s.strip() for s in os.environ["GEOVISION_SPECLIB_SOURCES"].split(",") if s.strip()]
    known = set(PUBLIC_SOURCES) | set(LARGE_SOURCES)
    local = sorted(
        d.name.split("=", 1)[1]
        for d in store_root().glob("source_database=*")
        if d.is_dir() and d.name.split("=", 1)[1] not in known
    )
    return PUBLIC_SOURCES + local


def _continuum_removed(wl: np.ndarray, v: np.ndarray) -> np.ndarray:
    from .analysis import _upper_hull

    hull = _upper_hull(wl, v)
    cont = np.interp(wl, wl[hull], v[hull])
    with np.errstate(divide="ignore", invalid="ignore"):
        cr = v / cont
    return np.nan_to_num(cr, nan=1.0)


def _sam_deg(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 90.0
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))))


def query_spectrum(
    path: Path, lonlat: list[float] | None = None, xy_frac: list[float] | None = None, radius_px: int = 1
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Mean spectrum of a (2r+1)^2 window, or of the whole scene when no position is given."""
    from . import emit

    if emit.is_emit(path):
        dsc = emit.describe(path)
        rows, cols, _ = dsc["shape"]
        if lonlat:
            col, row = emit.pixel_of(path, lonlat[0], lonlat[1])
        elif xy_frac:
            col, row = int(xy_frac[0] * cols), int(xy_frac[1] * rows)
        else:
            col = row = None
        if col is None:
            arr, where = emit.sample(path, 128), {"scope": "scene mean (decimated)"}
        else:
            x0, y0 = max(0, col - radius_px), max(0, row - radius_px)
            arr = emit.sample(path, 4096, None, (x0, y0, 2 * radius_px + 1, 2 * radius_px + 1))
            where = {"scope": "window", "col": col, "row": row}
        spec = np.nanmean(arr.reshape(arr.shape[0], -1), axis=1)
        good = dsc["good"] & np.isfinite(spec)
        return dsc["wavelengths"][good], spec[good], where

    from .raster import band_wavelengths, lonlat_to_pixel, open_raster, read_sample

    ds = open_raster(path)
    wl = band_wavelengths(ds, path)
    keep = [i for i, w in enumerate(wl) if w is not None]
    if len(keep) < 5:
        raise ValueError(f"<{path}> has fewer than five bands with known wavelengths; cannot match spectra.")
    where = {"scope": "scene mean (decimated)"}
    window = None
    if lonlat:
        cr = lonlat_to_pixel(ds, lonlat[0], lonlat[1])
        if cr is None:
            raise ValueError("The raster is not georeferenced; give xy_frac instead of lonlat.")
        col, row = int(cr[0]), int(cr[1])
    elif xy_frac:
        col, row = int(xy_frac[0] * ds.RasterXSize), int(xy_frac[1] * ds.RasterYSize)
    else:
        col = row = None
    if col is not None:
        if not (0 <= col < ds.RasterXSize and 0 <= row < ds.RasterYSize):
            raise ValueError(f"Position ({col}, {row}) lies outside the image.")
        x0, y0 = max(0, col - radius_px), max(0, row - radius_px)
        window = (x0, y0, min(ds.RasterXSize - x0, 2 * radius_px + 1), min(ds.RasterYSize - y0, 2 * radius_px + 1))
        where = {"scope": "window", "col": col, "row": row, "size": window[2:]}
    arr = read_sample(ds, 4096 if window else 256, [i + 1 for i in keep], window, nearest=True)
    from .analysis import _ranges, complete_mean, mask_fill, missing_bands, residual_bands

    arr, _ = mask_fill(arr)
    w = np.array([wl[i] for i in keep], dtype=float)
    order = np.argsort(w)
    w, arr = w[order], arr[order]
    # Bands missing in many spectra of the window (saturation written as
    # no-data) are left out, and the rest averaged over the same pixels.
    miss, real = missing_bands(arr)
    if not real.any():
        raise ValueError("No valid spectrum at this position (fill or no-data).")
    spec, _ = complete_mean(arr, miss <= 0.2)
    if (miss > 0.2).any():
        where["missing_bands_nm"] = _ranges([round(float(x)) for x in w[miss > 0.2]])
        where["missing_note"] = "Saturated or no-data inside the spectrum: left out of the match."
    good = np.isfinite(spec) & (spec > 0) & (miss <= 0.2) & ~(((w > 1330) & (w < 1490)) | ((w > 1760) & (w < 2000)) | (w > 2450))
    good, spikes, wv = residual_bands(w, spec, good)
    if spikes or wv:
        where["excluded_residuals"] = {"spikes_nm": spikes[:20], "windows": wv}
    if np.nanmax(spec[good]) > 2.0:
        where["note"] = "Values look scaled (DN or x10000): SAM is scale invariant, so ranking stays valid."
    return w[good], spec[good], where


def match(
    wl: np.ndarray,
    spec: np.ndarray,
    sources: list[str] | None = None,
    top_n: int = 10,
    continuum: bool = True,
    measurement: str = "reflectance",
    max_rows: int = 400_000,
) -> dict:
    import pyarrow.dataset as pads

    root = store_root()
    if not root.exists():
        return {"status": "unavailable", "reason": f"No spectral library store at {root} (set GEOVISION_SPECLIB)."}
    sources = sources or default_sources()
    files = []
    for s in sources:
        files += sorted((root / f"source_database={s}").glob("*.parquet"))
    if not files:
        return {"status": "unavailable", "reason": f"No Parquet files for sources {sources} under {root}."}
    q = _continuum_removed(wl, spec) if continuum else spec
    lo, hi = float(wl.min()), float(wl.max())
    heap: list = []
    scanned = skipped = 0
    cols = [
        "source_database",
        "dataset_title",
        "record_id",
        "measurement_type",
        "wavelength_unit",
        "wavelengths",
        "values",
        "extra_metadata",
    ]
    for f in files:
        part = f.parent.name.split("=", 1)[-1]
        dset = pads.dataset(str(f), format="parquet", partitioning=None)
        names = set(dset.schema.names)
        for batch in dset.to_batches(columns=[c for c in cols if c in names], batch_size=2048):
            d = batch.to_pydict()
            for i in range(batch.num_rows):
                scanned += 1
                mt = (d.get("measurement_type") or [None] * batch.num_rows)[i]
                if measurement and mt and measurement not in str(mt).lower():
                    skipped += 1
                    continue
                lw = np.asarray(d["wavelengths"][i] or [], dtype=float)
                lv = np.asarray(d["values"][i] or [], dtype=float)
                if lw.size < 10:
                    skipped += 1
                    continue
                unit = str((d.get("wavelength_unit") or ["nm"] * batch.num_rows)[i]).lower()
                if unit in ("um", "µm", "micrometers", "microns"):
                    lw = lw * 1000
                if lw.min() > lo + 50 or lw.max() < hi - 50:
                    skipped += 1
                    continue
                o = np.argsort(lw)
                lw, lv = lw[o], lv[o]
                ok = np.isfinite(lv)
                ref = np.interp(wl, lw[ok], lv[ok])
                ref_c = _continuum_removed(wl, ref) if continuum else ref
                ang = _sam_deg(q - (1 if continuum else 0), ref_c - (1 if continuum else 0)) if continuum else _sam_deg(q, ref_c)
                item = (
                    -ang,
                    scanned,
                    {
                        "sam_deg": round(ang, 2),
                        "source": (d.get("source_database") or [part] * batch.num_rows)[i] or part,
                        "record_id": d["record_id"][i],
                        "dataset": d.get("dataset_title", [None] * batch.num_rows)[i],
                        "meta": _short_meta(d.get("extra_metadata", [None] * batch.num_rows)[i]),
                    },
                )
                if len(heap) < top_n:
                    heapq.heappush(heap, item)
                elif item[0] > heap[0][0]:
                    heapq.heapreplace(heap, item)
                if scanned >= max_rows:
                    break
            if scanned >= max_rows:
                break
    best = [h[2] for h in sorted(heap, key=lambda t: -t[0])]
    return {
        "status": "ok",
        "method": "SAM on continuum-removed spectra" if continuum else "SAM",
        "query_range_nm": [round(lo), round(hi)],
        "query_bands": int(wl.size),
        "sources": sources,
        "scanned": scanned,
        "skipped (range/type)": skipped,
        "matches": best,
        "guide": "SAM below about 5 deg is a close shape match; 5-10 deg similar family; above 15 deg weak. "
        "Continuum removal compares absorption features (minerals, pigments); set continuum=false to include brightness/slope. "
        "A mixed pixel matches its dominant material only.",
    }


def _short_meta(raw) -> dict | None:
    if not raw:
        return None
    try:
        m = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    keep = (
        "mineral",
        "mineral_type",
        "formula",
        "material",
        "sample_name",
        "general_type1",
        "type1",
        "sub_type",
        "sample_description",
        "origin",
        "species",
        "plant_type",
        "phenological_stage",
        "common_name",
        "latin_genus",
        "object_observed",
        "material_class_called",
        "field_label",
        "substrate",
        "Target_Type",
        "Common_Name",
        "Latin_Genus",
        "Latin_Species",
        "Site_Country",
        "scan_domain",
        "category",
        "land_cover",
        "class",
        "description",
    )
    out = {k: (str(m[k])[:120]) for k in keep if k in m and m[k] not in (None, "")}
    return out or None


def get_records(ids: list[str], sources: list[str] | None = None, limit: int = 100) -> list[dict]:
    """Library records by record id; ``*`` and ``?`` match patterns (fnmatch, case-insensitive).

    Returns dicts with source, record_id, dataset, wavelengths (nm) and values;
    fails loudly when an id matches nothing.
    """
    import fnmatch

    import pyarrow.dataset as pads

    root = store_root()
    if not root.exists():
        raise FileNotFoundError(f"No spectral library store at {root} (set GEOVISION_SPECLIB).")
    sources = sources or default_sources()
    out, unmatched = [], []
    for pat in ids:
        found = []
        for s in sources:
            part = root / f"source_database={s}"
            if not part.exists():
                continue
            dset = pads.dataset(str(part), format="parquet", partitioning=None)
            rid = dset.to_table(columns=["record_id"]).column("record_id").to_pylist()
            hit = [r for r in dict.fromkeys(rid) if r and fnmatch.fnmatch(r.lower(), pat.lower())][:limit]
            if not hit:
                continue
            cols = [
                c for c in ("record_id", "dataset_title", "wavelength_unit", "wavelengths", "values") if c in dset.schema.names
            ]
            for row in dset.to_table(columns=cols, filter=pads.field("record_id").isin(hit)).to_pylist():
                if any(f["record_id"] == row["record_id"] and f["source"] == s for f in found):
                    continue
                wl = np.asarray(row["wavelengths"], float)
                if str(row.get("wavelength_unit") or "nm").lower() in ("um", "µm", "micrometers", "microns"):
                    wl = wl * 1000
                found.append(
                    {
                        "source": s,
                        "record_id": row["record_id"],
                        "dataset": row.get("dataset_title"),
                        "wavelengths": wl,
                        "values": np.asarray(row["values"], float),
                    }
                )
        if not found:
            unmatched.append(pat)
        out += found[:limit]
    if unmatched:
        raise KeyError(f"No library record matches {unmatched} in sources {sources}.")
    return out
