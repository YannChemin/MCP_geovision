"""Names of standard global tiles covering a point (no download).

The names let the LLM, or the user, fetch the right tile from wherever it is
available: MGRS / Sentinel-2 tiles, ESA WorldCover 3x3 degree tiles,
Copernicus DEM 1x1 degree tiles, slippy-map tiles, UTM zone.
"""

from __future__ import annotations

import math

from pyproj import Transformer

_BANDS = "CDEFGHJKLMNPQRSTUVWXX"
_COLS = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")
_ROWS = "ABCDEFGHJKLMNPQRSTUV"


def utm_zone(lat: float, lon: float) -> int:
    zone = int((lon + 180) // 6) + 1
    if 56 <= lat < 64 and 3 <= lon < 12:
        zone = 32
    if 72 <= lat < 84:
        if 0 <= lon < 9:
            zone = 31
        elif 9 <= lon < 21:
            zone = 33
        elif 21 <= lon < 33:
            zone = 35
        elif 33 <= lon < 42:
            zone = 37
    return min(max(zone, 1), 60)


def utm_epsg(lat: float, lon: float) -> int:
    return (32600 if lat >= 0 else 32700) + utm_zone(lat, lon)


def mgrs_tile(lat: float, lon: float) -> str | None:
    """Return the MGRS 100 km grid square, e.g. '31TCJ' (= Sentinel-2 tile id)."""
    if not -80 <= lat < 84:
        return None
    zone = utm_zone(lat, lon)
    band = _BANDS[int((lat + 80) // 8)]
    tr = Transformer.from_crs(4326, utm_epsg(lat, lon), always_xy=True)
    e, n = tr.transform(lon, lat)
    s = zone % 6 or 6
    col = _COLS[(s - 1) % 3][int(e // 100000) - 1]
    row_idx = int(n // 100000) % 20
    if s % 2 == 0:
        row_idx = (row_idx + 5) % 20
    return f"{zone:02d}{band}{col}{_ROWS[row_idx]}"


def worldcover_tile(lat: float, lon: float) -> str:
    la = math.floor(lat / 3) * 3
    lo = math.floor(lon / 3) * 3
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"


def copdem_tile(lat: float, lon: float) -> str:
    la, lo = math.floor(lat), math.floor(lon)
    return f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"


def slippy_tile(lat: float, lon: float, z: int) -> tuple[int, int, int]:
    n = 2**z
    x = int((lon + 180) / 360 * n)
    latr = math.radians(lat)
    y = int((1 - math.asinh(math.tan(latr)) / math.pi) / 2 * n)
    return z, x, y


def tiles_for(lat: float, lon: float) -> dict:
    wc = worldcover_tile(lat, lon)
    dem = copdem_tile(lat, lon)
    z, x, y = slippy_tile(lat, lon, 16)
    return {
        "utm_epsg": utm_epsg(lat, lon),
        "mgrs_sentinel2_tile": mgrs_tile(lat, lon),
        "esa_worldcover_tile": wc,
        "esa_worldcover_url": (
            f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{wc}_Map.tif"
        ),
        "copernicus_dem_glo30_url": f"https://copernicus-dem-30m.s3.amazonaws.com/{dem}/{dem}.tif",
        "osm_tile_z16": f"{z}/{x}/{y}",
    }
