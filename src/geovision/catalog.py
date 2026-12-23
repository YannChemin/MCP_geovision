"""Catalogue of local GIS data, to answer "what do I already have here?".

Walks the data roots (GEOVISION_DATA_ROOTS, default ~/GISDATA, ~/RSDATA and ~/grassdata),
records the WGS84 bounding box of every raster (ENVI cubes included), vector
layer (GPX included), LAS/LAZ file and GRASS mapset (one entry each) in a
SQLite index (~/.cache/geovision/catalog.sqlite), and re-reads only files
whose size or mtime changed. Progress is reported to MetaMonitor
(https://github.com/YannChemin/MetaMonitor) through a slot file.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

from osgeo import gdal, ogr, osr

from .util import CACHE_DIR, env_paths, mm_slot

gdal.UseExceptions()
ogr.UseExceptions()

RASTER_EXT = {
    ".tif",
    ".tiff",
    ".vrt",
    ".jp2",
    ".img",
    ".nc",
    ".hdf",
    ".h5",
    ".dem",
    ".asc",
    ".bil",
    ".bsq",
    ".bip",
    ".sid",
    ".ecw",
}
VECTOR_EXT = {
    ".gpkg",
    ".shp",
    ".geojson",
    ".json",
    ".kml",
    ".kmz",
    ".gpx",
    ".fgb",
    ".gml",
    ".tab",
    ".parquet",
    ".sqlite",
    ".osm.pbf",
    ".pbf",
}
LIDAR_EXT = {".las", ".laz", ".copc"}
SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".cache"}


def _db() -> sqlite3.Connection:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(CACHE_DIR / "catalog.sqlite")
    con.execute("""CREATE TABLE IF NOT EXISTS items (path TEXT, layer TEXT, kind TEXT, size INTEGER, mtime REAL,
                   minx REAL, miny REAL, maxx REAL, maxy REAL, info TEXT, PRIMARY KEY (path, layer))""")
    con.execute("CREATE INDEX IF NOT EXISTS ibox ON items (minx, maxx, miny, maxy)")
    return con


def _mm_slot(done: int, total: int, detail: str, state: str = "running") -> None:
    """Catalogue progress in MetaMonitor (https://github.com/YannChemin/MetaMonitor)."""
    mm_slot("geovision-catalog", "geovision catalogue", done, total, detail, state)


def _to_wgs84(srs: osr.SpatialReference | None, box: tuple[float, float, float, float]):
    minx, maxx, miny, maxy = box
    if srs is None:
        if -180 <= minx <= maxx <= 180 and -90 <= miny <= maxy <= 90:
            return minx, miny, maxx, maxy
        return None
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(4326)
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    try:
        tr = osr.CoordinateTransformation(srs, dst)
        x0, y0, x1, y1 = tr.TransformBounds(minx, miny, maxx, maxy, 21)
        return x0, y0, x1, y1
    except RuntimeError:
        return None


GRASS_KINDS = (("cellhd", "rasters"), ("grid3", "rasters_3d"), ("vector", "vectors"))


def _is_grass_mapset(path: Path) -> bool:
    return path.is_dir() and (path / "WIND").is_file() and any((path / d).is_dir() for d, _ in GRASS_KINDS)


def _grass_key(mapset: Path) -> tuple[int, float]:
    """Change marker of a mapset: number of maps and latest change of its map folders."""
    n, m = 0, mapset.stat().st_mtime
    for d, _ in GRASS_KINDS:
        q = mapset / d
        if q.is_dir():
            n += sum(1 for _ in q.iterdir())
            m = max(m, q.stat().st_mtime)
    return n, m


def _grass_header(f: Path) -> dict:
    out = {}
    for line in f.read_text(errors="replace").splitlines():
        k, _, v = line.partition(":")
        out[k.strip().lower()] = v.strip()
    return out


def _describe_grass(mapset: Path) -> list[tuple]:
    """One catalogue row per GRASS mapset: extent of its maps, CRS and map names.

    GDAL has no GRASS driver on this machine, so the 2D and 3D cell headers are
    read directly; vector extents are not read (their maps are listed by name).
    """
    perm = mapset.parent / "PERMANENT"
    srs = osr.SpatialReference()
    if (perm / "PROJ_WKT").is_file():
        srs.ImportFromWkt((perm / "PROJ_WKT").read_text())
    elif (perm / "PROJ_SRID").is_file():
        srs.SetFromUserInput((perm / "PROJ_SRID").read_text().strip())
    else:
        srs = None
    names: dict[str, list[str]] = {}
    xs, ys, res = [], [], []
    for d, label in GRASS_KINDS:
        q = mapset / d
        names[label] = sorted(e.name for e in q.iterdir()) if q.is_dir() else []
    heads = [mapset / "cellhd" / n for n in names["rasters"]] + [mapset / "grid3" / n / "cellhd" for n in names["rasters_3d"]]
    for h in heads:
        try:
            hd = _grass_header(h)
            xs += [float(hd["west"]), float(hd["east"])]
            ys += [float(hd["south"]), float(hd["north"])]
            res.append(float(hd["n-s resol"]))
        except (OSError, KeyError, ValueError):
            continue
    if not xs:  # Only vectors: fall back to the mapset's current region.
        hd = _grass_header(mapset / "WIND")
        xs, ys = [float(hd["west"]), float(hd["east"])], [float(hd["south"]), float(hd["north"])]
    bb = _to_wgs84(srs, (min(xs), max(xs), min(ys), max(ys)))
    if not bb:
        return []
    info = {
        "grass": f"{mapset.parent.name}/{mapset.name}",
        "crs": (perm / "PROJ_SRID").read_text().strip() if (perm / "PROJ_SRID").is_file() else None,
        "finest_cell_m": round(min(res), 4) if res else None,
        "open_with": f"any geovision tool with path grass:{mapset}/<map>; the grass_map tool for a window, "
        f"a resolution or point spectra; GRASS itself: grass {mapset} --exec <module>",
    }
    for label, lst in names.items():
        info[label] = len(lst)
        if lst:
            info[f"{label}_names"] = lst[:60] + ([f"... {len(lst) - 60} more"] if len(lst) > 60 else [])
    return [(f"{mapset.parent.name}/{mapset.name}", "grass-mapset", bb, info)]


def _describe(path: Path) -> list[tuple]:
    if _is_grass_mapset(path):
        return _describe_grass(path)
    ext = "".join(path.suffixes[-2:]).lower() if path.name.lower().endswith(".osm.pbf") else path.suffix.lower()
    rows = []
    if ext in LIDAR_EXT:
        from .lidar import read_header

        hd = read_header(path)
        b = hd["bounds"]
        srs = None
        if hd.get("crs_wkt"):
            srs = osr.SpatialReference(wkt=hd["crs_wkt"])
        elif hd.get("epsg"):
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(int(hd["epsg"]))
        bb = _to_wgs84(srs, (b[0], b[3], b[1], b[4]))
        if bb:
            rows.append(("", "lidar", bb, {"points": hd["points"], "epsg": hd.get("epsg")}))
        return rows
    from .emit import is_emit

    if is_emit(path):
        from .emit import describe

        d = describe(path)
        x0, y0, x1, y1 = d["bbox_wgs84"]
        return [
            ("", "raster", (x0, y0, x1, y1), {"sensor": "EMIT", "bands": d["shape"][2], "acquired": d["time_coverage_start"]})
        ]
    if ext in RASTER_EXT:
        ds = gdal.Open(str(path))
        gt = ds.GetGeoTransform(can_return_null=True)
        if gt and ds.GetProjection():
            xs = [gt[0], gt[0] + ds.RasterXSize * gt[1] + ds.RasterYSize * gt[2]]
            ys = [gt[3], gt[3] + ds.RasterXSize * gt[4] + ds.RasterYSize * gt[5]]
            bb = _to_wgs84(osr.SpatialReference(wkt=ds.GetProjection()), (min(xs), max(xs), min(ys), max(ys)))
            if bb:
                rows.append(
                    (
                        "",
                        "raster",
                        bb,
                        {"size": [ds.RasterXSize, ds.RasterYSize], "bands": ds.RasterCount, "pixel": round(abs(gt[1]), 6)},
                    )
                )
        return rows
    if ext in VECTOR_EXT:
        ds = ogr.Open(str(path))
        if ds is None:
            return rows
        for i in range(min(ds.GetLayerCount(), 200)):
            lyr = ds.GetLayerByIndex(i)
            try:
                ext_ = lyr.GetExtent(force=0) if lyr.TestCapability("FastGetExtent") else lyr.GetExtent()
            except RuntimeError:
                continue
            bb = _to_wgs84(lyr.GetSpatialRef(), ext_)
            if bb:
                fields = [
                    lyr.GetLayerDefn().GetFieldDefn(k).GetName() for k in range(min(lyr.GetLayerDefn().GetFieldCount(), 15))
                ]
                rows.append(
                    (
                        lyr.GetName(),
                        "vector",
                        bb,
                        {
                            "features": lyr.GetFeatureCount(force=0),
                            "geometry": ogr.GeometryTypeToName(lyr.GetGeomType()),
                            "fields": fields,
                        },
                    )
                )
        return rows
    return rows


def build(roots: list[str] | None = None, max_seconds: float = 600, max_file_mb: float = 20000) -> dict:
    """Index or refresh the catalogue; stops after ``max_seconds`` (call again to resume)."""
    rp = (
        [Path(r).expanduser() for r in roots]
        if roots
        else env_paths("GEOVISION_DATA_ROOTS", [Path.home() / "GISDATA", Path.home() / "RSDATA", Path.home() / "grassdata"])
    )
    exts = RASTER_EXT | VECTOR_EXT | LIDAR_EXT
    files = []
    for root in rp:
        for dirpath, dirnames, filenames in os.walk(root):
            if "WIND" in filenames and _is_grass_mapset(Path(dirpath)):
                files.append(Path(dirpath))  # A GRASS mapset is one entry; its internals are not walked.
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith((".gdb", ".SAFE", ".zarr"))]
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for f in filenames:
                if f.startswith("."):
                    continue
                p = Path(dirpath) / f
                if p.suffix.lower() in exts or f.lower().endswith(".osm.pbf"):
                    files.append(p)
    con = _db()
    # Unreadable entries are retried on every refresh (readers improve; failures are cheap).
    known = {r[0]: (r[1], r[2]) for r in con.execute("SELECT path, size, mtime FROM items WHERE kind != 'unreadable'")}
    t0 = time.time()
    done = added = errors = skipped = 0
    for p in files:
        done += 1
        try:
            st = p.stat()
            size, mtime = _grass_key(p) if p.is_dir() else (st.st_size, st.st_mtime)
        except OSError:
            continue
        if known.get(str(p)) == (size, mtime) or size > max_file_mb * 1e6:
            skipped += 1
            continue
        if p.suffix.lower() == ".json" and st.st_size > 200e6:
            skipped += 1
            continue
        try:
            rows = _describe(p)
        except Exception:  # Unreadable or exotic files are skipped, and counted.
            rows = []
            errors += 1
        con.execute("DELETE FROM items WHERE path = ?", (str(p),))
        for layer, kind, (x0, y0, x1, y1), info in rows or [("", "unreadable", (0, 0, 0, 0), {})]:
            con.execute(
                "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?,?,?)",
                (str(p), layer, kind, size, mtime, x0, y0, x1, y1, json.dumps(info)),
            )
        added += 1
        if added % 25 == 0:
            con.commit()
            _mm_slot(done, len(files), f"{done}/{len(files)} {p.name}")
        if time.time() - t0 > max_seconds:
            con.commit()
            _mm_slot(done, len(files), f"paused at {done}/{len(files)}; call again to resume", "paused")
            return {
                "status": "partial",
                "files_seen": done,
                "files_total": len(files),
                "indexed": added,
                "errors": errors,
                "roots": [str(r) for r in rp],
            }
    # Forget files that disappeared.
    present = {str(p) for p in files}
    for (path,) in con.execute("SELECT DISTINCT path FROM items").fetchall():
        if path not in present and any(path.startswith(str(r)) for r in rp):
            con.execute("DELETE FROM items WHERE path = ?", (path,))
    con.commit()
    _mm_slot(len(files), len(files), f"{len(files)} files, {added} (re)indexed", "done")
    return {
        "status": "complete",
        "files_total": len(files),
        "indexed": added,
        "unchanged": skipped,
        "errors": errors,
        "roots": [str(r) for r in rp],
    }


def near(lat: float, lon: float, radius_km: float = 5, limit: int = 40) -> dict:
    con = _db()
    n = con.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    if n == 0:
        return {"status": "empty", "hint": "Run catalog_build first (or `geovision catalog` in a shell)."}
    import math

    dl = radius_km / 111.32
    dlo = radius_km / (111.32 * max(math.cos(math.radians(lat)), 0.01))
    rows = con.execute(
        "SELECT path, layer, kind, info, (maxx-minx)*(maxy-miny) AS area FROM items WHERE kind != 'unreadable' "
        "AND minx <= ? AND maxx >= ? AND miny <= ? AND maxy >= ? ORDER BY area ASC LIMIT ?",
        (lon + dlo, lon - dlo, lat + dl, lat - dl, 100000),
    ).fetchall()

    def _is_wide(r) -> bool:
        name = Path(r[0]).name.lower()
        return r[4] > 2000 or name.startswith(("ne_10m", "ne_50m", "ne_110m", "gadm"))

    local = [r for r in rows if not _is_wide(r)][:limit]
    wide = [r for r in rows if _is_wide(r)]
    return {
        "status": "ok",
        "indexed_items": n,
        "hits": [
            {"path": r[0], "layer": r[1] or None, "kind": r[2], "info": json.loads(r[3]), "extent_deg2": round(r[4], 6)}
            for r in local
        ],
        "continental_or_global_layers": len(wide),
        "note": "Smallest extents first: local, specific datasets. Continental/global layers (Natural Earth, GADM, ...) are only counted.",
    }
