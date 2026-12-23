# SPDX-License-Identifier: Unlicense
"""Fetch a mosaic of orthophotos from a WMTS (or XYZ) tile service.

Default source: Géoplateforme (data.geopf.fr), which serves BD ORTHO (IGN) with
no key and no account. The layer used by default,
``HR.ORTHOIMAGERY.ORTHOPHOTOS.L93`` on the ``2154_10cm_6_20`` matrix, is
Lambert-93 native: level 20 has a 0.2 m cell, the survey's own pixels, so the
mosaic needs no re-projection. (The Web Mercator layer of the same imagery is a
resampled copy whose ground cell is 1.45 times finer than it looks.)

What happens: the tile grid is read from the service's own ``GetCapabilities``
(matrix corner, scale denominator, limits), the tiles around the place are
fetched and mosaicked in memory, and one georeferenced GeoTIFF is written in the
matrix's CRS. The mosaic keeps the service's resolution -
``bench/search_golden.py --res`` does the resampling. Tiles the service answers
with 404 (no coverage) become zeros and are counted.

Géoplateforme is a public service: the grid is capped at ``--max-tiles`` tiles
(144 by default: 12 x 12, 1.4 km at 0.2 m), fetched through a small pool, and a
source that answers with anything but 200 or 404 is reported per tile instead of
hammered. The imagery is IGN (licence Ouverte / ODbL): keep it local, do not
redistribute the mosaic. The portal's own package for the same area - the Var at
0.2 m - is a 7-part 7z of 30 GB, which is why a tile grid is used for a 300 m golden.

Usage::

    python bench/fetch_geopf_ortho.py --easting 923054 --northing 6275673 --out ~/RSDATA/GEO_PF/pourrieres_bdortho.tif
    python bench/fetch_geopf_ortho.py --lon 5.7573 --lat 43.5452 --grid 8 --dry-run
    python bench/fetch_geopf_ortho.py --lon 5.7573 --lat 43.5452 --xyz --url "https://tile.server/{z}/{x}/{y}.png" --z 19 --out o.tif

With ``--xyz`` the source is any Web Mercator XYZ template and the result is
EPSG:3857; otherwise the layer, matrix set and format are whatever ``--layer``,
``--tms`` and ``--format`` name in the ``--caps`` document.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()
osr.UseExceptions()

CAPS = "https://data.geopf.fr/wmts?SERVICE=WMTS&VERSION=1.0.0&REQUEST=GetCapabilities"
MERCATOR_PER_PIXEL = 0.00028  # the OGC WMTS standard pixel size, in metres


def http_get(url: str, timeout: float = 180.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "geovision-bench/0.1 (local golden, no contact)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def capabilities(url: str) -> str:
    """A WMTS GetCapabilities document, kept in ``~/.cache/geovision``: it is 3 MB
    and changes rarely, and the whole point of reading it is maths, not fresh
    tile lists."""
    key = hashlib.sha1(url.encode()).hexdigest()[:12]
    folder = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "geovision" / "wmts"
    cache = folder / f"{key}.xml"
    if cache.is_file() and cache.stat().st_size > 10_000:
        return cache.read_text("utf-8", "replace")
    xml = http_get(url).decode("utf-8", "replace")
    if "<TileMatrixSet" not in xml:
        raise SystemExit(f"{url.split('?')[0]} answered without a TileMatrixSet: not a WMTS GetCapabilities")
    folder.mkdir(parents=True, exist_ok=True)
    cache.write_text(xml, "utf-8")
    return xml


# --- Web Mercator, only used by --xyz ---


def mercator_tile(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 2**z
    col = min(n - 1, max(0, int((lon + 180.0) / 360.0 * n)))
    s = math.sin(math.radians(max(-85.05, min(85.05, lat))))
    row = min(n - 1, max(0, int((0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n)))
    return col, row


def mercator_box(col: int, row: int, z: int) -> tuple[float, float, float, float]:
    """West, south, east, north in EPSG:3857 metres. The tile grid is linear in
    the projection - northing is ``(1/2 - row / 2^z) * 2 pi R`` - so this is
    arithmetic, not trigonometry."""
    n, half = 2**z, math.pi * 6378137.0
    return (
        (col / n - 0.5) * 2 * half,
        (0.5 - (row + 1) / n) * 2 * half,
        ((col + 1) / n - 0.5) * 2 * half,
        (0.5 - row / n) * 2 * half,
    )


# --- WMTS, the default path ---


def layer_block(caps: str, layer: str) -> str:
    """The ``<Layer>`` element of a WMTS layer, by its identifier.

    ``TileMatrixSetLimits`` is published per layer and matrix set, so it has to
    be read from the layer's own block: reading the first link that names the
    matrix set anywhere in the document takes another layer's tile ranges, which
    for these orthophotos is a factor of five off.
    """
    i = caps.find(f">{layer}<")
    if i < 0:
        raise SystemExit(f"{layer} is not a layer of this service")
    start = caps.rfind("<Layer>", 0, i)
    stop = caps.find("<Layer>", i)
    return caps[max(0, start) : stop if stop > 0 else i + 100_000]


def wmts_matrix(caps: str, tms: str, level: str, layer: str) -> dict:
    """One matrix of a WMTS matrix set: CRS, corner, cell size and the limits
    the service publishes for it.

    ``TopLeftCorner`` is read as two numbers, the ordinate (north) taken as the
    larger of the pair and the abscissa (east) as the smaller: it is a *north
    west* corner, so northing is the big value and easting the small one,
    whatever axis order the document follows. Verified on EPSG:2154, where
    Géoplateforme writes ``0 12000000`` - a false easting of 0 and a 12e6 m
    top - and on EPSG:3857, where both are 20 037 508.
    """
    set_blk = re.search(
        rf"<TileMatrixSet>\s*<ows:Identifier>{re.escape(tms)}</ows:Identifier>(.*?)</TileMatrixSet>", caps, re.DOTALL
    )
    if not set_blk:
        raise SystemExit(f"{tms} is not a tile matrix set of this service")
    body = set_blk.group(1)
    crs = re.search(r"SupportedCRS[^:]*?:(?:EPSG:)?(\d{4,6})\b", body) or re.search(r"SupportedCRS[^<]*?EPSG_(\d{4,6})", body)
    if not crs:
        raise SystemExit(f"{tms} has no EPSG SupportedCRS this tool understands")
    mats = {}
    for m in re.finditer(r"<TileMatrix>(.*?)</TileMatrix>", body, re.DOTALL):
        b = m.group(1)
        ident = re.search(r"<ows:Identifier>([^<]+)</ows:Identifier>", b)
        scale = re.search(r"<ScaleDenominator>([0-9.Ee+-]+)</ScaleDenominator>", b)
        corner = re.search(r"<TopLeftCorner>([^<]+)</TopLeftCorner>", b)
        if not (ident and scale and corner):
            continue
        vals = [float(v) for v in corner.group(1).split()]
        mats[ident.group(1)] = {
            "east0": min(vals),
            "north0": max(vals),
            "cell": float(scale.group(1)) * MERCATOR_PER_PIXEL,
        }
    if not mats:
        raise SystemExit(f"{tms}: no TileMatrix blocks read")
    levels = sorted(mats, key=float)
    if level is None:
        level = levels[-1]
    if level not in mats:
        raise SystemExit(f"{tms} has levels {', '.join(levels)}, not {level}")
    limits = None
    link = re.search(
        rf"<TileMatrixSetLink>\s*<TileMatrixSet>{re.escape(tms)}</TileMatrixSet>(.*?)</TileMatrixSetLink>",
        layer_block(caps, layer),
        re.DOTALL,
    )
    if link:
        for m in re.finditer(
            r"<TileMatrixLimits>\s*<TileMatrix>([^<]+)</TileMatrix>\s*<MinTileRow>(\d+)</MinTileRow>\s*<MaxTileRow>(\d+)</MaxTileRow>\s*<MinTileCol>(\d+)</MinTileCol>\s*<MaxTileCol>(\d+)</MaxTileCol>",
            link.group(1),
            re.DOTALL,
        ):
            if m.group(1) == level:
                limits = tuple(int(m.group(i)) for i in range(2, 6))  # minrow maxrow mincol maxcol
    return {"epsg": int(crs.group(1)), "level": level, "levels": levels, "limits": limits, **mats[level]}


def tile_url(caps_base: str, layer: str, tms: str, fmt: str, level: str, col: int, row: int) -> str:
    q = urllib.parse.urlencode(
        {
            "SERVICE": "WMTS",
            "VERSION": "1.0.0",
            "REQUEST": "GetTile",
            "LAYER": layer,
            "STYLE": "normal",
            "FORMAT": fmt,
            "TILEMATRIXSET": tms,
            "TILEMATRIX": level,
            "TILEROW": row,
            "TILECOL": col,
        }
    )
    return f"{caps_base}?{q}"


def decode(blob: bytes) -> np.ndarray:
    """Tile bytes as rows x cols x 3 uint8, through GDAL's reader."""
    vsi = "/vsimem/geovision_tile"
    gdal.FileFromMemBuffer(vsi, blob)
    try:
        ds = gdal.Open(vsi)
        a = ds.ReadAsArray()
    finally:
        gdal.Unlink(vsi)
    a = a[:3]
    return np.repeat(a[0, ..., None], 3, 2) if a.shape[0] == 1 else np.transpose(a, (1, 2, 0))


def fetch_tile(url: str, tries: int = 3) -> tuple[np.ndarray | None, str]:
    """One tile as an array, or why it is not there.

    Géoplateforme answers a burst of requests with the occasional empty or
    truncated body - 5 of 36 tiles on the first run here, none of them when the
    same tiles are asked again - so a tile is retried with a short backoff
    before it is called missing. A 404 is not retried: it means no coverage.
    """
    why = ""
    for attempt in range(tries):
        if attempt:
            time.sleep(0.6 * attempt**2)
        try:
            blob = http_get(url)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, "no coverage"
            why = f"http {e.code}"
            continue
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            why = str(e)[:70]
            continue
        try:
            return decode(blob), ""
        except (RuntimeError, ValueError) as e:
            why = f"undecodable: {str(e)[:60]}" if blob else "empty body"
    return None, why


def to_crs(lon: float, lat: float, epsg: int) -> tuple[float, float]:
    src, dst = osr.SpatialReference(), osr.SpatialReference()
    for s in (src, dst):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    src.ImportFromEPSG(4326)
    dst.ImportFromEPSG(epsg)
    x, y = osr.CoordinateTransformation(src, dst).TransformPoint(lon, lat)[:2]
    return x, y


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--easting", type=float, help="x in the matrix CRS (with --northing)")
    ap.add_argument("--northing", type=float, help="y in the matrix CRS")
    ap.add_argument("--lon", type=float, help="longitude (WGS84, with --lat)")
    ap.add_argument("--lat", type=float, help="latitude (WGS84)")
    ap.add_argument("--out", help="GeoTIFF to write, in the matrix CRS (not needed with --dry-run)")
    ap.add_argument("--grid", type=int, default=8, help="tiles per side (default %(default)s: 1.0 km at 0.2 m)")
    ap.add_argument("--caps", default=CAPS, help="WMTS GetCapabilities URL (default: data.geopf.fr)")
    ap.add_argument("--layer", default="HR.ORTHOIMAGERY.ORTHOPHOTOS.L93", help="WMTS layer (default: %(default)s)")
    ap.add_argument("--tms", default="2154_10cm_6_20", help="tile matrix set (default: %(default)s)")
    ap.add_argument("--format", default="image/jpeg", help="tile format (default: %(default)s)")
    ap.add_argument("--level", help="matrix level (default: the finest the set defines)")
    ap.add_argument("--xyz", action="store_true", help="take an XYZ template instead of a WMTS layer")
    ap.add_argument("--url", help="XYZ template with {z} {x} {y}, used with --xyz")
    ap.add_argument("--z", type=int, default=19, help="XYZ zoom level (default %(default)s)")
    ap.add_argument("--max-tiles", type=int, default=144, help="refuse a bigger grid (default %(default)s)")
    ap.add_argument("--workers", type=int, default=4, help="parallel tile requests (default %(default)s)")
    ap.add_argument("--tries", type=int, default=3, help="attempts per tile before it is called missing (default %(default)s)")
    ap.add_argument("--dry-run", action="store_true", help="print the grid and resolution, download nothing")
    a = ap.parse_args()

    if a.grid**2 > a.max_tiles:
        print(f"--grid {a.grid}: {a.grid**2} tiles > --max-tiles {a.max_tiles}", file=sys.stderr)
        return 2
    if not a.out and not a.dry_run:
        print("--out is required unless --dry-run", file=sys.stderr)
        return 2
    if (a.easting is None) != (a.northing is None) or (a.lon is None) != (a.lat is None) or (a.easting is None and a.lon is None):
        print("give --easting and --northing, or --lon and --lat", file=sys.stderr)
        return 2

    if a.xyz:
        if not a.url:
            print("--xyz needs --url", file=sys.stderr)
            return 2
        if a.easting is not None:
            print("--xyz wants --lon and --lat: Web Mercator is a global grid", file=sys.stderr)
            return 2
        epsg = 3857
        _, cx, cy = a.z, *mercator_tile(a.lon, a.lat, a.z)
        cols, rows = range(cx - a.grid // 2, cx - a.grid // 2 + a.grid), range(cy - a.grid // 2, cy - a.grid // 2 + a.grid)
        west, south = mercator_box(min(cols), max(rows), a.z)[:2]
        east, north = mercator_box(max(cols), min(rows), a.z)[2:]
        cell = (east - west) / (a.grid * 256)
        # A cell is always (col, row, url). The column must be the outer loop:
        # written the other way round the tuple holds (row, col), which the
        # mosaic index below reads as a grid thousands of tiles tall.
        cells = [(c, r, a.url.format(z=a.z, x=c, y=r)) for c in cols for r in rows]
        print(f"source   {a.url.split('{')[0]} (XYZ, EPSG:{epsg}, level {a.z})")
    else:
        print(f"reading {a.caps.split('?')[0]} GetCapabilities ...", flush=True)
        caps = capabilities(a.caps)
        info = wmts_matrix(caps, a.tms, a.level, a.layer)
        east0, north0, cell, epsg = info["east0"], info["north0"], info["cell"], info["epsg"]
        if a.lon is not None:
            a.easting, a.northing = to_crs(a.lon, a.lat, epsg)
            print(f"placed   {a.lon:.5f} {a.lat:.5f} -> {a.easting:.1f} {a.northing:.1f} (EPSG:{epsg})")
        col = int((a.easting - east0) // (cell * 256))
        row = int((north0 - a.northing) // (cell * 256))
        cols, rows = range(col - a.grid // 2, col - a.grid // 2 + a.grid), range(row - a.grid // 2, row - a.grid // 2 + a.grid)
        base = a.caps.split("?")[0]
        lim = info["limits"]
        cells = [
            (c, r, tile_url(base, a.layer, a.tms, a.format, info["level"], c, r))
            for c in cols
            for r in rows
            if not lim or (lim[2] <= c <= lim[3] and lim[0] <= r <= lim[1])
        ]
        # The extent is the kept tiles' own: a grid cut by the limits must not
        # be drawn as if the dropped tiles were still there. A cell is
        # (col, row, url), so the column is the first slot and the row the
        # second: reading them the other way round silently swaps the axes.
        kc = [c for c, _, _ in cells]
        kr = [r for _, r, _ in cells]
        if not kc:  # the whole grid fell outside the published limits
            print(f"{a.layer} publishes no tiles at {a.tms} level {info['level']} where you asked", file=sys.stderr)
            return 1
        west, east = east0 + min(kc) * cell * 256, east0 + (max(kc) + 1) * cell * 256
        north, south = north0 - min(kr) * cell * 256, north0 - (max(kr) + 1) * cell * 256
        print(
            f"source   {a.layer} on {a.tms} (EPSG:{epsg}, level {info['level']} of {info['levels'][0]}..{info['levels'][-1]}, {cell:.2f} m cell)"
        )
    if not cells:
        print("every tile asked for is outside the limits the service publishes for that level", file=sys.stderr)
        return 1

    print(
        f"place    {west:.1f} {south:.1f} {east:.1f} {north:.1f} (EPSG:{epsg}), {east - west:.0f} x {north - south:.0f} m of ground"
    )
    print(f"grid     {len(cells)} tiles of {cell * 256:.0f} m, {cell:.2f} m/px")
    if a.dry_run:
        print("dry run: nothing downloaded")
        return 0

    print(f"fetching with {a.workers} workers, {a.tries} tries per tile ...", flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        got = list(pool.map(lambda t: (t[0], t[1], *fetch_tile(t[2], a.tries)), cells))
    if not any(g[2] is not None for g in got):
        print(
            f"nothing came back ({', '.join(sorted({g[3] for g in got if g[3]}))}): check the place, the level and the layer",
            file=sys.stderr,
        )
        return 1

    shapes = [g[2].shape for g in got if g[2] is not None]
    h, wd = max(s[0] for s in shapes), max(s[1] for s in shapes)
    cols_kept = [c for c, _, _ in cells]
    rows_kept = [r for _, r, _ in cells]
    cmin, rmin = min(cols_kept), min(rows_kept)
    wide, side = max(cols_kept) - cmin + 1, max(rows_kept) - rmin + 1
    mosaic = np.zeros((h * side, wd * wide, 3), np.uint8)
    empty = 0
    for col, row, arr, _why in got:
        if arr is None:
            empty += 1
            continue
        rr, cc = row - rmin, col - cmin
        mosaic[rr * h : rr * h + arr.shape[0], cc * wd : cc * wd + arr.shape[1]] = arr

    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    rows_out, cols_out = mosaic.shape[:2]
    ds = gdal.GetDriverByName("GTiff").Create(
        str(out), cols_out, rows_out, 3, gdal.GDT_Byte, options=["COMPRESS=DEFLATE", "TILED=YES"]
    )
    ds.SetGeoTransform([west, (east - west) / cols_out, 0, north, 0, -(north - south) / rows_out])
    srs = osr.SpatialReference()
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    srs.ImportFromEPSG(epsg)
    ds.SetProjection(srs.ExportToWkt())
    for b in range(3):
        ds.GetRasterBand(b + 1).WriteArray(mosaic[:, :, b])
    ds.FlushCache()
    pixel = abs(ds.GetGeoTransform()[1])
    ds = None
    print(f"wrote    {out}  {cols_out} x {rows_out} px at {pixel:.2f} m/px, {out.stat().st_size / 1e6:.1f} MB")
    why = ", ".join(sorted({g[3] for g in got if g[2] is None}))
    print(f"tiles    {len(got) - empty} of {len(got)} with imagery" + (f", {empty} empty ({why})" if empty else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
