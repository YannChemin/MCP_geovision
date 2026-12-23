"""Match text read in an image (signs, plates, shop fronts) to GeoNames places.

Every name, ASCII name and alternate name of the GeoNames ``allCountries``
dump is normalised and indexed once into ``allCountries_names.sqlite`` beside
the dump. Text from OCR, or read by the language model itself, is cut into word
sequences (character runs for scripts written without spaces), looked up
exactly, and the hits are ranked by how rare the name is worldwide, how long
the matched phrase is, population, and distance to a prior point if one is
given. The result is a list of candidate places and a vote per country.

The index build reports progress to MetaMonitor
(https://github.com/YannChemin/MetaMonitor), slot ``geovision-geonames-names``.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import io
import math
import os
import re
import sqlite3
import time
import unicodedata
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from .geonames import ATTRIBUTION, dump_path, feature_label, index_path
from .util import bearing_deg, compass, fmt_dist, geonames_dir, haversine_m, mm_slot

SLOT = "geovision-geonames-names"
NAMES_INDEX = "allCountries_names.sqlite"

# Single words too common on signs to count as place evidence on their own.
STOPWORDS = set(
    """the and for with from open closed hotel motel hostel restaurant cafe café bar pub shop store market mall
    street road avenue rue strasse straße calle via station airport bank post office church school hospital
    pharmacy police centre center city park parking exit entrance north south east west new old main high
    king queen saint san santa sainte grand grande great little upper lower bridge river lake mount hill
    beach port bay sale welcome toilet taxi bus stop tram metro line gate house home garden farm villa
    de la le les des du del los las das der die den von van und et en
    bienvenue bienvenido bienvenidos willkommen welkom benvenuti benvenuto bem vindo vindos witamy
    sortie entree entrée salida entrada ausgang eingang uscita ingresso exit gare place plaza platz piazza""".split()
)

_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯฀-๿]")


def names_path() -> Path:
    return Path(os.environ.get("GEOVISION_GEONAMES_NAMES", geonames_dir() / NAMES_INDEX))


def norm(s: str) -> str:
    """Normalise a name for exact matching.

    Case-folds, strips accents from Latin, Greek and Cyrillic letters only
    (in Indic scripts the combining marks are vowels, not accents), and turns
    punctuation into single spaces.
    """
    if s.isascii():
        return " ".join(re.sub(r"[^0-9a-z]+", " ", s.lower()).split())
    out = []
    prev_base = ""
    for ch in unicodedata.normalize("NFKD", s.casefold()):
        if unicodedata.category(ch).startswith("M"):
            # A mark after a Latin, Greek or Cyrillic letter is an accent: drop it.
            # Elsewhere (Indic vowel signs, Arabic harakat kept as written) it is part of the word.
            if not (prev_base and ord(prev_base) < 0x530):
                out.append(ch)
            continue
        prev_base = ch
        out.append(ch if ch.isalnum() else " ")
    return " ".join(unicodedata.normalize("NFC", "".join(out)).split())


def _keep_alt(name: str) -> bool:
    """Drop codes that collide with ordinary words (IATA/ICAO, postcodes, URLs)."""
    if not name or len(name) < 2 or "http" in name:
        return False
    if name.isascii() and name.isupper() and len(name) <= 4:
        return False
    return not name.replace(" ", "").isdigit()


def status() -> dict:
    p = names_path()
    out: dict = {"names_index": str(p), "names_index_present": p.exists()}
    if p.exists():
        try:
            meta = dict(_conn().execute("SELECT k, v FROM meta").fetchall())
            st = dump_path().stat()
            out["name_rows"] = int(meta.get("rows", 0))
            out["names_current"] = meta.get("source_size") == str(st.st_size) and meta.get("source_mtime") == str(
                int(st.st_mtime)
            )
        except (sqlite3.Error, OSError) as exc:
            out["error"] = str(exc)
    return out


def build(force: bool = False) -> dict:
    """Index every name and alternate name of the dump (one pass over the zip)."""
    dump, idx = dump_path(), names_path()
    if not dump.exists():
        raise FileNotFoundError(f"GeoNames dump not found: {dump}")
    if status().get("names_current") and not force:
        return {"status": "up to date", **status()}
    tmp = idx.with_suffix(".sqlite.part")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA cache_size = -500000;
        CREATE TABLE n (norm TEXT NOT NULL, id INTEGER NOT NULL);
        CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT);
        """
    )
    t0 = time.time()
    rows = features = done_bytes = 0
    last = 0.0
    batch: list[tuple[str, int]] = []
    try:
        with zipfile.ZipFile(dump) as zf:
            info = zf.getinfo("allCountries.txt")
            total = info.file_size
            with zf.open(info) as raw:
                for line in io.TextIOWrapper(raw, encoding="utf-8", newline="\n"):
                    done_bytes += len(line) if line.isascii() else len(line.encode("utf-8"))
                    f = line.split("\t", 4)
                    if len(f) < 5 or not f[0].isdigit():
                        continue
                    gid = int(f[0])
                    names = {f[1], f[2]}
                    if f[3]:
                        names.update(a for a in f[3].split(",") if _keep_alt(a))
                    keys = {norm(x) for x in names if x}
                    batch.extend((k, gid) for k in keys if len(k) >= 2)
                    features += 1
                    if len(batch) >= 200_000:
                        db.executemany("INSERT INTO n VALUES (?, ?)", batch)
                        rows += len(batch)
                        batch.clear()
                        now = time.time()
                        if now - last > 1:
                            last = now
                            # Reading is about 85 % of the work; the index build is the rest.
                            mm_slot(SLOT, "GeoNames names index", int(85 * done_bytes / total), 100, f"{rows:,} names")
            if batch:
                db.executemany("INSERT INTO n VALUES (?, ?)", batch)
                rows += len(batch)
        mm_slot(SLOT, "GeoNames names index", 85, 100, f"sorting {rows:,} names")
        db.execute("CREATE INDEX n_norm ON n (norm)")
        dst = dump.stat()
        db.executemany(
            "INSERT INTO meta VALUES (?, ?)",
            [
                ("rows", str(rows)),
                ("features", str(features)),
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
        mm_slot(SLOT, "GeoNames names index", 0, 1, f"failed: {exc}"[:120], "failed")
        raise
    mm_slot(SLOT, "GeoNames names index", 1, 1, f"{rows:,} names", "done")
    return {"status": "built", "name_rows": rows, "features": features, "seconds": round(time.time() - t0), "index": str(idx)}


@lru_cache(maxsize=1)
def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(f"file:{names_path()}?mode=ro", uri=True, check_same_thread=False)
    c.execute(f"ATTACH DATABASE 'file:{index_path()}?mode=ro' AS geo")
    return c


def candidates(text: str, max_words: int = 5) -> dict[str, int]:
    """Normalised word sequences (or character runs) worth looking up, with their length in words."""
    out: dict[str, int] = {}
    for line in re.split(r"[\n\r|;/]+", text):
        if _CJK.search(line):
            # No spaces between words: try every run of 2 to 8 characters.
            for chunk in norm(line).split():
                for i in range(len(chunk)):
                    for L in range(2, min(8, len(chunk) - i) + 1):
                        out.setdefault(chunk[i : i + L], max(1, L // 2))
        words = norm(line).split()
        for n in range(1, max_words + 1):
            for i in range(len(words) - n + 1):
                g = " ".join(words[i : i + n])
                if len(g) < 3 or g.replace(" ", "").isdigit():
                    continue
                if n == 1 and (g in STOPWORDS or len(g) < 4):
                    continue
                if all(w in STOPWORDS for w in words[i : i + n]):
                    continue
                out[g] = max(out.get(g, 0), n)
    return out


def match_text(
    text: str,
    lat: float | None = None,
    lon: float | None = None,
    k: int = 15,
    generic_threshold: int = 300,
) -> dict:
    """Places whose name appears in the text, ranked, with a vote per country.

    A name shared by more than ``generic_threshold`` features worldwide
    (e.g. "Springfield", "Mill Creek") is only resolved near the prior point,
    when one is given; otherwise only its count is reported.
    """
    if not names_path().exists():
        if dump_path().exists():
            return {"status": "names not indexed: run `geovision geonames --names` once (about 10 minutes)"}
        return {"status": "GeoNames dump not found"}
    cands = candidates(text)
    if not cands:
        return {"matches": [], "country_votes": {}, "note": "No candidate words in the text."}
    db = _conn()
    keys = list(cands)
    counts: dict[str, int] = {}
    for i in range(0, len(keys), 500):
        chunk = keys[i : i + 500]
        q = f"SELECT norm, count(*) FROM n WHERE norm IN ({','.join('?' * len(chunk))}) GROUP BY norm"
        counts.update(dict(db.execute(q, chunk).fetchall()))
    if not counts:
        return {"matches": [], "country_votes": {}, "note": "No GeoNames name found in the text."}
    # A matched phrase hides the shorter phrases inside it.
    hit = sorted(counts, key=lambda g: -cands[g])
    kept: list[str] = []
    for g in hit:
        if not any(f" {g} " in f" {h} " for h in kept if cands[h] > cands[g]):
            kept.append(g)

    cols = "g.id, g.name, g.lat, g.lon, g.fclass, g.fcode, g.cc, g.admin1, g.pop"
    rows: list[dict] = []
    generic: dict[str, int] = {}
    for g in kept:
        c = counts[g]
        if c > generic_threshold:
            generic[g] = c
            if lat is None:
                # Without a prior point, keep only the most populous places of that name.
                res = db.execute(
                    f"SELECT {cols} FROM n JOIN geo.g g ON g.id = n.id WHERE n.norm = ? AND g.pop > 0 "
                    "ORDER BY g.pop DESC LIMIT 10",
                    (g,),
                ).fetchall()
                rows.extend(_score_rows(res, g, c, cands, lat, lon))
                continue
            dlat = 3.0
            dlon = 3.0 / max(math.cos(math.radians(lat)), 0.05)
            q = (
                f"SELECT {cols} FROM n JOIN geo.g g ON g.id = n.id JOIN geo.gidx x ON x.id = n.id "
                "WHERE n.norm = ? AND x.minlat >= ? AND x.maxlat <= ? AND x.minlon >= ? AND x.maxlon <= ?"
            )
            res = db.execute(q, (g, lat - dlat, lat + dlat, lon - dlon, lon + dlon)).fetchall()
        else:
            res = db.execute(f"SELECT {cols} FROM n JOIN geo.g g ON g.id = n.id WHERE n.norm = ?", (g,)).fetchall()
        rows.extend(_score_rows(res, g, c, cands, lat, lon))
    rows.sort(key=lambda r: -r["score"])

    # Country vote: each matched phrase spreads one unit over countries in proportion to the
    # best candidate each country has, so twenty hamlets named Cairo do not outvote the capital.
    votes: dict[str, float] = defaultdict(float)
    by_text: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_text[r["text"]].append(r)
    for g, rs in by_text.items():
        best: dict[str, float] = {}
        for r in rs:
            if r["country"]:
                best[r["country"]] = max(best.get(r["country"], 0.0), r["score"])
        tot = sum(best.values()) or 1
        for cc, sc in best.items():
            votes[cc] += sc / tot * cands[g]
    s = sum(votes.values()) or 1
    country_votes = {c: round(v / s, 3) for c, v in sorted(votes.items(), key=lambda x: -x[1])[:8]}
    out = {
        "source": ATTRIBUTION,
        "matched_text": {g: counts[g] for g in kept},
        "matches": [{k2: v for k2, v in r.items() if v is not None} for r in rows[:k]],
        "country_votes": country_votes,
        "note": (
            "Exact matches of normalised names; OCR misreadings are not corrected. A name shared by many places "
            "is weak evidence on its own: weigh it with script, language, vehicles and landscape."
        ),
    }
    if generic and lat is None:
        out["common_names_top_population_only"] = generic
    return out


def _score_rows(res, g: str, c: int, cands: dict, lat, lon) -> list[dict]:
    """Score the features found for one matched phrase."""
    out: list[dict] = []
    rarity = 1 / (1 + math.log10(c))
    for gid, name, plat, plon, fc, fcode, cc, a1, pop in res:
        score = rarity * (1 + 0.5 * (cands[g] - 1))
        # Population counts strongly: a sign naming a city usually means that city.
        score *= 1 + (0.4 * math.log10(pop + 1) if pop else 0) + (0.3 if fc in ("P", "A") else 0)
        r = {
            "text": g,
            "name": name,
            "feature": feature_label(fc, fcode),
            "country": cc,
            "admin1_code": a1 or None,
            "population": pop or None,
            "lat": round(plat, 5),
            "lon": round(plon, 5),
            "same_name_worldwide": c,
            "geonameid": gid,
        }
        if lat is not None:
            d = haversine_m(lat, lon, plat, plon)
            score *= math.exp(-d / 300_000)
            r["distance"] = fmt_dist(d)
            r["direction"] = compass(bearing_deg(lat, lon, plat, plon))
        r["score"] = round(score, 4)
        out.append(r)
    return out
