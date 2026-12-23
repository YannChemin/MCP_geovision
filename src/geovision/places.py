"""Offline place naming from local reference data.

Natural Earth (public domain) gives country, first-level division, nearby
populated places, named physical regions, rivers, lakes and the coast. GADM
(when present) adds finer administrative levels, but its licence is
non-commercial: results drawn from it are flagged so they stay out of client
deliverables.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pyogrio
from pyproj import CRS, Transformer
import shapely
from shapely import Point

from .util import bearing_deg, compass, fmt_dist, gadm_path, haversine_m, natural_earth_dir


def _ne(name: str) -> str | None:
    p = natural_earth_dir() / name / f"{name}.shp"
    return str(p) if p.exists() else None


def _col(df, name: str):
    for c in df.columns:
        if c.lower() == name.lower():
            return c
    return None


def _get(row, df, name: str):
    c = _col(df, name)
    if c is None:
        return None
    v = row[c]
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def _read(path: str, lat: float, lon: float, pad: float, **kw):
    bbox = (lon - pad, lat - pad, lon + pad, lat + pad)
    return pyogrio.read_dataframe(path, bbox=bbox, **kw)


@lru_cache(maxsize=256)
def _aeqd(lat: float, lon: float) -> Transformer:
    crs = CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m")
    return Transformer.from_crs(4326, crs, always_xy=True)


def _dist_m(geom, lat: float, lon: float) -> float:
    tr = _aeqd(round(lat, 4), round(lon, 4))
    g = shapely.transform(geom, lambda x, y: tr.transform(x, y), interleaved=False)
    return float(g.distance(Point(0, 0)))


def containing(path: str | None, lat: float, lon: float, fields: list[str], layer: str | None = None) -> dict | None:
    if not path:
        return None
    df = _read(path, lat, lon, 0.01, layer=layer) if layer else _read(path, lat, lon, 0.01)
    pt = Point(lon, lat)
    for _, row in df.iterrows():
        if row.geometry is not None and row.geometry.contains(pt):
            return {f: _get(row, df, f) for f in fields}
    return None


def nearest_places(lat: float, lon: float, k: int = 8, max_km: float = 300) -> list[dict]:
    path = _ne("ne_10m_populated_places_simple")
    if not path:
        return []
    for pad in (1.0, 3.0, 8.0):
        df = _read(path, lat, lon, pad)
        if len(df) >= 3:
            break
    rows = []
    for _, r in df.iterrows():
        plat, plon = r.geometry.y, r.geometry.x
        d = haversine_m(lat, lon, plat, plon)
        if d <= max_km * 1000:
            rows.append(
                {
                    "name": _get(r, df, "name"),
                    "admin1": _get(r, df, "adm1name"),
                    "country": _get(r, df, "adm0name"),
                    "pop_max": int(_get(r, df, "pop_max") or 0),
                    "distance": fmt_dist(d),
                    "distance_m": d,
                    "direction_from_point": compass(bearing_deg(lat, lon, plat, plon)),
                    "class": _get(r, df, "featurecla"),
                }
            )
    rows.sort(key=lambda d: d["distance_m"])
    return rows[:k]


def physical_context(lat: float, lon: float) -> dict:
    out: dict = {}
    land = _ne("ne_10m_land")
    if land:
        out["on_land"] = containing(land, lat, lon, ["featurecla"]) is not None
    regions = _ne("ne_10m_geography_regions_polys")
    if regions:
        df = _read(regions, lat, lon, 0.01)
        pt = Point(lon, lat)
        out["named_regions"] = [
            f"{_get(r, df, 'name_en') or _get(r, df, 'name')} ({(_get(r, df, 'featurecla') or '').lower()})"
            for _, r in df.iterrows()
            if r.geometry is not None and r.geometry.contains(pt)
        ]
    for key, name, pad, lim in (
        ("rivers_within_50km", "ne_10m_rivers_lake_centerlines", 0.6, 50e3),
        ("lakes_within_50km", "ne_10m_lakes", 0.6, 50e3),
    ):
        p = _ne(name)
        if not p:
            continue
        df = _read(p, lat, lon, pad)
        hits = []
        for _, r in df.iterrows():
            if r.geometry is None:
                continue
            d = _dist_m(r.geometry, lat, lon)
            if d <= lim:
                hits.append((d, _get(r, df, "name_en") or _get(r, df, "name"), _get(r, df, "wikidataid")))
        hits.sort(key=lambda t: t[0])
        out[key] = [f"{n or 'unnamed'} ({fmt_dist(d)}{', wikidata ' + w if w else ''})" for d, n, w in hits[:5]]
    coast = _ne("ne_10m_coastline")
    if coast:
        best = None
        for pad in (0.5, 2.0, 6.0):
            df = _read(coast, lat, lon, pad)
            if len(df):
                best = min(_dist_m(g, lat, lon) for g in df.geometry if g is not None)
                break
        out["distance_to_coast"] = fmt_dist(best) if best is not None else "> 600 km"
    return out


def gadm_levels(lat: float, lon: float, max_level: int = 3) -> dict | None:
    p = gadm_path()
    if not p.exists():
        return None
    out = {}
    for lvl in range(1, max_level + 1):
        fields = [f"NAME_{i}" for i in range(1, lvl + 1)] + [f"ENGTYPE_{lvl}", f"GID_{lvl}"]
        try:
            hit = containing(str(p), lat, lon, fields, layer=f"ADM_{lvl}")
        except Exception:  # Level missing for this file version.
            hit = None
        if not hit:
            break
        out[f"level_{lvl}"] = {"name": hit.get(f"NAME_{lvl}"), "type": hit.get(f"ENGTYPE_{lvl}"), "gid": hit.get(f"GID_{lvl}")}
    if out:
        out["licence"] = "GADM: non-commercial use only; internal analysis, not for client deliverables."
    return out or None


def time_zone(lat: float, lon: float) -> dict | None:
    """Standard-time UTC offset from Natural Earth ne_10m_time_zones (no DST)."""
    tz = containing(_ne("ne_10m_time_zones"), lat, lon, ["zone", "time_zone", "tz_name1st", "places", "dst_places"])
    if not tz or tz.get("zone") is None:
        return None
    tz["zone"] = float(tz["zone"])
    tz["note"] = "Standard time; add daylight saving where dst_places says it applies."
    return {k: v for k, v in tz.items() if v not in (None, "")}


def name_place(lat: float, lon: float, gadm: bool = True) -> dict:
    """Name and contextualise a point from local data only."""
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"Invalid coordinates lat={lat} lon={lon}.")
    res: dict = {"lat": lat, "lon": lon}
    c = containing(
        _ne("ne_10m_admin_0_countries"),
        lat,
        lon,
        ["NAME_EN", "ADMIN", "ISO_A2", "ISO_A2_EH", "ADM0_A3", "CONTINENT", "SUBREGION", "WIKIDATAID"],
    )
    if c:
        if c.get("ISO_A2") in (None, "-99") and c.get("ISO_A2_EH"):
            c["ISO_A2"] = c["ISO_A2_EH"]
        c.pop("ISO_A2_EH", None)
        res["country"] = c
    a1 = containing(
        _ne("ne_10m_admin_1_states_provinces"), lat, lon, ["name", "name_en", "type_en", "iso_3166_2", "region", "wikidataid"]
    )
    if a1:
        res["admin1"] = a1
    if gadm:
        g = gadm_levels(lat, lon)
        if g:
            res["gadm"] = g
    res["nearest_places"] = [{k: v for k, v in p.items() if k != "distance_m"} for p in nearest_places(lat, lon)]
    res["physical"] = physical_context(lat, lon)
    res["solar_utc_offset_h"] = round(lon / 15, 1)
    tz = time_zone(lat, lon)
    if tz:
        res["time_zone"] = tz
    from .geonames import describe as geonames_describe

    gn = geonames_describe(lat, lon)
    if gn:
        res["geonames"] = gn
    if not natural_earth_dir().exists():
        res["warning"] = (
            f"Natural Earth not found at {natural_earth_dir()}; set GEOVISION_NATURAL_EARTH. Place naming is empty without it."
        )
    return res
