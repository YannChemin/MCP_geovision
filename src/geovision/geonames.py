"""GeoNames gazetteer lookup from the local allCountries dump.

The dump (``~/GISDATA/GeoNames/allCountries.zip``, about 13 million features,
CC BY 4.0, https://www.geonames.org) is too large to scan per query, so it is
indexed once into a SQLite R-tree beside it (``allCountries.sqlite``), read
straight from the zip. Queries then take milliseconds and stay offline.

The index build reports progress to MetaMonitor
(https://github.com/YannChemin/MetaMonitor), slot ``geovision-geonames``.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import io
import math
import os
import sqlite3
import time
import zipfile
from functools import lru_cache
from pathlib import Path

from .util import bearing_deg, compass, fmt_dist, geonames_dir, haversine_m, mm_slot

SLOT = "geovision-geonames"
INDEX_NAME = "allCountries.sqlite"
ATTRIBUTION = "GeoNames (geonames.org), CC BY 4.0"

FEATURE_CLASSES = {
    "A": "country, state, region",
    "H": "stream, lake, water",
    "L": "park, area",
    "P": "city, village",
    "R": "road, railroad",
    "S": "spot, building, farm",
    "T": "mountain, hill, rock",
    "U": "undersea",
    "V": "forest, heath",
}

# Labels for the commonest feature codes; featureCodes_en.txt, when present
# beside the dump, supplies the full list.
FEATURE_CODES = {
    "PPL": "populated place",
    "PPLA": "seat of a first-order administrative division",
    "PPLA2": "seat of a second-order administrative division",
    "PPLA3": "seat of a third-order administrative division",
    "PPLA4": "seat of a fourth-order administrative division",
    "PPLC": "capital of a political entity",
    "PPLX": "section of populated place",
    "PPLL": "populated locality",
    "PPLF": "farm village",
    "PPLQ": "abandoned populated place",
    "PPLH": "historical populated place",
    "PPLW": "destroyed populated place",
    "PCLI": "independent political entity",
    "ADM1": "first-order administrative division",
    "ADM2": "second-order administrative division",
    "ADM3": "third-order administrative division",
    "ADM4": "fourth-order administrative division",
    "STM": "stream",
    "LK": "lake",
    "RSV": "reservoir",
    "CNL": "canal",
    "SPNG": "spring",
    "WLL": "well",
    "BAY": "bay",
    "HBR": "harbor",
    "MT": "mountain",
    "MTS": "mountains",
    "PK": "peak",
    "HLL": "hill",
    "HLLS": "hills",
    "VAL": "valley",
    "PASS": "pass",
    "PLN": "plain",
    "ISL": "island",
    "CAPE": "cape",
    "BCH": "beach",
    "AIRP": "airport",
    "AIRF": "airfield",
    "AIRH": "heliport",
    "SCH": "school",
    "UNIV": "university",
    "CH": "church",
    "MSQE": "mosque",
    "TMPL": "temple",
    "HSP": "hospital",
    "RSTN": "railroad station",
    "PRT": "port",
    "DAM": "dam",
    "MN": "mine",
    "MNQR": "quarry",
    "FRM": "farm",
    "HTL": "hotel",
    "MUS": "museum",
    "CSTL": "castle",
    "RUIN": "ruin",
    "BDG": "bridge",
    "PO": "post office",
    "PS": "power station",
    "PSH": "hydroelectric power station",
    "FCL": "facility",
    "STDM": "stadium",
    "PRK": "park",
    "RESF": "forest reserve",
    "AREA": "area",
    "LCTY": "locality",
    "RD": "road",
    "RR": "railroad",
    "FRST": "forest",
    "CMTY": "cemetery",
    "MKT": "market",
    "MALL": "mall",
    "TOWR": "tower",
    "LTHSE": "lighthouse",
    "OILF": "oilfield",
    "PIER": "pier",
    "MILB": "military base",
    "AIRB": "airbase",
    "INSM": "military installation",
    "RECG": "golf course",
    "HSEC": "country house",
    "BLDG": "building",
    "SCHC": "college",
    "RSTP": "railroad stop",
    "CTRCM": "commercial centre",
}

_COLS = "id, name, lat, lon, fclass, fcode, cc, admin1, admin2, pop, elev, tz"


def dump_path() -> Path:
    return geonames_dir() / "allCountries.zip"


def index_path() -> Path:
    return Path(os.environ.get("GEOVISION_GEONAMES_INDEX", geonames_dir() / INDEX_NAME))


@lru_cache(maxsize=1)
def _feature_labels() -> dict[str, str]:
    labels = dict(FEATURE_CODES)
    f = geonames_dir() / "featureCodes_en.txt"
    if f.exists():
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and "." in parts[0]:
                labels[parts[0].split(".", 1)[1]] = parts[1]
    return labels


def feature_label(fclass: str | None, fcode: str | None) -> str:
    return _feature_labels().get(fcode or "") or FEATURE_CLASSES.get(fclass or "", "feature")


def status() -> dict:
    """Whether the dump and its index exist and whether the index is current."""
    dump, idx = dump_path(), index_path()
    out: dict = {"dump": str(dump), "dump_present": dump.exists(), "index": str(idx), "index_present": idx.exists()}
    if dump.exists() and idx.exists():
        try:
            meta = dict(_conn().execute("SELECT k, v FROM meta").fetchall())
            st = dump.stat()
            out["rows"] = int(meta.get("rows", 0))
            out["built"] = meta.get("built")
            out["current"] = meta.get("source_size") == str(st.st_size) and meta.get("source_mtime") == str(int(st.st_mtime))
        except sqlite3.Error as exc:
            out["error"] = str(exc)
    return out


def build(force: bool = False) -> dict:
    """Index the allCountries dump into a SQLite R-tree (one pass over the zip).

    Alternate names are left out: they are the largest field and not needed to
    name a point. The index is written to a temporary file and renamed when
    complete, so an interrupted build never leaves a half index in place.
    """
    dump, idx = dump_path(), index_path()
    if not dump.exists():
        raise FileNotFoundError(f"GeoNames dump not found: {dump}")
    st = status()
    if st.get("current") and not force:
        return {"status": "up to date", **st}
    tmp = idx.with_suffix(".sqlite.part")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        CREATE TABLE g (id INTEGER PRIMARY KEY, name TEXT, lat REAL, lon REAL, fclass TEXT, fcode TEXT,
                        cc TEXT, admin1 TEXT, admin2 TEXT, pop INTEGER, elev INTEGER, tz TEXT);
        CREATE VIRTUAL TABLE gidx USING rtree(id, minlat, maxlat, minlon, maxlon);
        CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);
        """
    )
    t0 = time.time()
    rows = 0
    done_bytes = 0
    last = 0.0
    batch: list[tuple] = []
    try:
        with zipfile.ZipFile(dump) as zf:
            info = zf.getinfo("allCountries.txt")
            total = info.file_size
            with zf.open(info) as raw:
                for line in io.TextIOWrapper(raw, encoding="utf-8", newline="\n"):
                    done_bytes += len(line.encode("utf-8")) if not line.isascii() else len(line)
                    f = line.rstrip("\n").split("\t")
                    if len(f) < 18:
                        continue
                    try:
                        gid, lat, lon = int(f[0]), float(f[4]), float(f[5])
                    except ValueError:
                        continue
                    elev = f[15] or f[16]
                    batch.append(
                        (
                            gid,
                            f[1],
                            lat,
                            lon,
                            f[6],
                            f[7],
                            f[8],
                            f[10],
                            f[11],
                            int(f[14]) if f[14].isdigit() else 0,
                            int(elev) if elev.lstrip("-").isdigit() else None,
                            f[17] or None,
                        )
                    )
                    if len(batch) >= 50_000:
                        _flush(db, batch)
                        rows += len(batch)
                        batch.clear()
                        now = time.time()
                        if now - last > 1:
                            last = now
                            mm_slot(SLOT, "GeoNames index", done_bytes, total, f"{rows:,} features")
            if batch:
                _flush(db, batch)
                rows += len(batch)
        dst = dump.stat()
        db.executemany(
            "INSERT INTO meta VALUES (?, ?)",
            [
                ("rows", str(rows)),
                ("built", time.strftime("%Y-%m-%dT%H:%M:%S")),
                ("source_size", str(dst.st_size)),
                ("source_mtime", str(int(dst.st_mtime))),
                ("attribution", ATTRIBUTION),
            ],
        )
        db.commit()
        db.close()
        os.replace(tmp, idx)
        _conn.cache_clear()
    except BaseException as exc:
        db.close()
        tmp.unlink(missing_ok=True)
        mm_slot(SLOT, "GeoNames index", done_bytes, 1, f"failed: {exc}"[:120], "failed")
        raise
    mm_slot(SLOT, "GeoNames index", 1, 1, f"{rows:,} features", "done")
    return {"status": "built", "rows": rows, "seconds": round(time.time() - t0), "index": str(idx)}


def _flush(db: sqlite3.Connection, batch: list[tuple]) -> None:
    db.executemany(f"INSERT OR REPLACE INTO g ({_COLS}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", batch)
    db.executemany("INSERT OR REPLACE INTO gidx VALUES (?,?,?,?,?)", [(b[0], b[2], b[2], b[3], b[3]) for b in batch])


@lru_cache(maxsize=1)
def _conn() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{index_path()}?mode=ro", uri=True, check_same_thread=False)


def nearest(
    lat: float,
    lon: float,
    radius_km: float = 10,
    k: int = 10,
    classes: str | None = None,
    exclude_classes: str | None = None,
    min_pop: int = 0,
) -> list[dict]:
    """Features nearest to a point, within radius_km, nearest first."""
    if not index_path().exists():
        return []
    dlat = radius_km / 111.32
    dlon = radius_km / (111.32 * max(math.cos(math.radians(lat)), 0.01))
    sql = f"SELECT {_COLS} FROM g JOIN gidx USING (id) WHERE minlat >= ? AND maxlat <= ? AND minlon >= ? AND maxlon <= ?"
    args: list = [lat - dlat, lat + dlat, lon - dlon, lon + dlon]
    if classes:
        sql += f" AND fclass IN ({','.join('?' * len(classes))})"
        args += list(classes)
    if exclude_classes:
        sql += f" AND fclass NOT IN ({','.join('?' * len(exclude_classes))})"
        args += list(exclude_classes)
    if min_pop:
        sql += " AND pop >= ?"
        args.append(min_pop)
    out = []
    for gid, name, plat, plon, fc, fcode, cc, a1, a2, pop, elev, tz in _conn().execute(sql, args):
        d = haversine_m(lat, lon, plat, plon)
        if d <= radius_km * 1000:
            out.append(
                {
                    "name": name,
                    "feature": feature_label(fc, fcode),
                    "code": f"{fc}.{fcode}",
                    "distance_m": d,
                    "distance": fmt_dist(d),
                    "direction": compass(bearing_deg(lat, lon, plat, plon)),
                    "country": cc,
                    "admin1_code": a1 or None,
                    "admin2_code": a2 or None,
                    "population": pop or None,
                    "elevation_m": elev,
                    "timezone": tz,
                    "geonameid": gid,
                    "lat": plat,
                    "lon": plon,
                }
            )
    out.sort(key=lambda r: r["distance_m"])
    return out[:k]


def _clean(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if v is not None and k not in ("distance_m", "lat", "lon")} for r in rows]


def describe(lat: float, lon: float) -> dict | None:
    """Gazetteer context for name_place: locality, larger town, named features near the point.

    Returns None when no index exists; a note when the dump is present but not yet indexed.
    """
    if not index_path().exists():
        if dump_path().exists():
            return {"status": "dump present but not indexed: run `geovision geonames` once (a few minutes)"}
        return None
    res: dict = {"source": ATTRIBUTION}
    for r in (5, 25, 100):
        loc = nearest(lat, lon, r, 1, classes="P")
        if loc:
            res["locality"] = _clean(loc)[0]
            break
    big = nearest(lat, lon, 50, 50, classes="P", min_pop=10_000)
    if big:
        b = max(big, key=lambda x: x["population"] or 0)
        if not loc or b["geonameid"] != loc[0]["geonameid"]:
            res["largest_town_within_50km"] = _clean([b])[0]
    # Nearest first, at most two of each kind, so a row of hotels does not hide the dam.
    feats, per_code = [], {}
    for f in nearest(lat, lon, 3, 200, exclude_classes="PA"):
        if per_code.get(f["code"], 0) < 2:
            per_code[f["code"]] = per_code.get(f["code"], 0) + 1
            feats.append(f)
            if len(feats) == 12:
                break
    if feats:
        res["named_features_within_3km"] = [
            {k: v for k, v in f.items() if k in ("name", "feature", "distance", "direction", "elevation_m")}
            for f in _clean(feats)
        ]
    tz = next((x["timezone"] for x in (loc or []) + (feats or []) if x.get("timezone")), None)
    if tz:
        res["timezone"] = tz
    st = status()
    if st.get("current") is False:
        res["warning"] = "Index older than the dump: run `geovision geonames` to refresh it."
    return res
