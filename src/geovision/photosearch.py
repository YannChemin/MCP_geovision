# MODULE:     geovision.photosearch
# AUTHOR(S):  Yann Chemin
# PURPOSE:    Search local photos by text or by example with CLIP embeddings.
# SPDX-License-Identifier: Unlicense
"""Search the local photos by a description or by an example photo.

Walks the photo roots (GEOVISION_PHOTO_ROOTS, default ~/RSDATA) for JPEG, PNG
and WebP files, embeds each one once with CLIP through clipcl (OpenCL), and
keeps the unit-length vectors in ~/.cache/geovision/photos.sqlite, next to the
catalogue. Only files whose size or mtime changed are embedded again. TIFF and
the other raster formats are left to the catalogue, and the z<level> folders of
map tile caches are skipped, and so are blank files (empty, or filled with
zeros by a failed download). Vectors are never returned, only ranked paths.

Progress is reported to MetaMonitor (https://github.com/YannChemin/MetaMonitor)
through a slot file.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from . import models
from .catalog import SKIP_DIRS
from .util import CACHE_DIR, env_paths, mm_slot

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp"}
_TILE_DIR = re.compile(r"z\d{1,2}")


def _db() -> sqlite3.Connection:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(CACHE_DIR / "photos.sqlite")
    # A NULL vector marks a file that could not be decoded.
    con.execute("CREATE TABLE IF NOT EXISTS photos (path TEXT PRIMARY KEY, size INTEGER, mtime REAL, vec BLOB)")
    return con


def _slot(done: int, total: int, detail: str, state: str = "running") -> None:
    """Index progress in MetaMonitor (https://github.com/YannChemin/MetaMonitor)."""
    mm_slot("geovision-photos", "geovision photo index", done, total, detail, state)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _files(roots: list[Path]) -> list[Path]:
    out = set()
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".") and not _TILE_DIR.fullmatch(d)]
            out.update(Path(dirpath) / f for f in filenames if not f.startswith(".") and Path(f).suffix.lower() in PHOTO_EXT)
    return sorted(out)


def _is_blank(path: Path) -> bool:
    """An empty or zero-filled file: every photo format starts with a signature that is not all zeros."""
    try:
        with open(path, "rb") as fh:
            return not any(fh.read(16))
    except OSError:
        return False  # Left to the decoder, which counts it as unreadable.


def build(roots: list[str] | None = None, max_seconds: float = 240) -> dict:
    """Index or refresh the photos; stops after ``max_seconds`` (call again to resume)."""
    st = models.clipcl_status("clip")
    if not st["ready"]:
        return {"status": "unavailable", "enable": st["enable"]}
    rp = (
        [Path(r).expanduser().absolute() for r in roots]
        if roots
        else env_paths("GEOVISION_PHOTO_ROOTS", [Path.home() / "RSDATA"])
    )
    for r in rp:
        if not r.is_dir():  # Never treat an unmounted root as emptied.
            raise FileNotFoundError(f"No such photo folder: {r}")
    found = _files(rp)
    files = [p for p in found if not _is_blank(p)]
    out = {
        "status": "complete",
        "photos_total": len(files),
        "indexed": 0,
        "unreadable": 0,
        "blank_files_skipped": len(found) - len(files),
        "roots": [str(r) for r in rp],
    }
    t0 = last = time.monotonic()
    with closing(_db()) as con:
        known = {r[0]: (r[1], r[2]) for r in con.execute("SELECT path, size, mtime FROM photos")}
        try:
            for i, p in enumerate(files):
                try:
                    s = p.stat()
                except OSError:
                    continue
                if known.get(str(p)) == (s.st_size, s.st_mtime):
                    continue
                now = time.monotonic()
                if now - t0 > max_seconds:
                    con.commit()
                    _slot(i, len(files), f"paused at {i}/{len(files)}; call again to resume", "paused")
                    return {**out, "status": "partial", "photos_seen": i}
                if now - last > 1:
                    con.commit()
                    _slot(i, len(files), f"{i}/{len(files)} {p.name}")
                    last = now
                try:
                    photo = models._photo(p)
                except Exception:  # Truncated or exotic files are remembered, and counted.
                    vec = None
                    out["unreadable"] += 1
                else:
                    vec = _unit(models.clip_embed_array(photo)).tobytes()
                    out["indexed"] += 1
                con.execute("INSERT OR REPLACE INTO photos VALUES (?,?,?,?)", (str(p), s.st_size, s.st_mtime, vec))
        except Exception as e:
            con.commit()
            _slot(i, len(files), str(e), "failed")
            raise
        # Forget the photos that disappeared from these roots.
        present = {str(p) for p in files}
        gone = [k for k in known if k not in present and any(Path(k).is_relative_to(r) for r in rp)]
        con.executemany("DELETE FROM photos WHERE path = ?", [(k,) for k in gone])
        con.commit()
    _slot(len(files), len(files), f"{len(files)} photos, {out['indexed']} (re)indexed", "done")
    return out


def search(text: str | None = None, like: Path | None = None, top_k: int = 10) -> dict:
    """The indexed photos closest to a description, or to an example photo."""
    if bool(text) == bool(like):
        raise ValueError("Give either a text or an example photo, not both.")
    st = models.clipcl_status("clip")
    if not st["ready"]:
        return {"status": "unavailable", "enable": st["enable"]}
    with closing(_db()) as con:
        rows = con.execute("SELECT path, vec FROM photos WHERE vec IS NOT NULL").fetchall()
    if not rows:
        return {"status": "empty", "hint": "Run photo_index_build first (or `geovision photos` in a shell)."}
    q = _unit(models.clip_embed_text([text])[0] if text else models.clip_embed(like))
    scores = np.frombuffer(b"".join(r[1] for r in rows), np.float32).reshape(len(rows), -1) @ q
    own = like.resolve() if like else None
    hits = []
    for i in np.argsort(-scores, kind="stable"):
        p = Path(rows[i][0])
        if len(hits) == top_k:
            break
        if p.is_file() and p.resolve() != own:
            hits.append({"path": str(p), "cosine": round(float(scores[i]), 4)})
    return {
        "status": "ok",
        "model": "CLIP",
        "photos_searched": len(rows),
        "hits": hits,
        "caveat": "Some photo always comes first, even when none fits: text-to-photo cosines are low (about 0.15 to 0.35) and "
        "photo-to-photo cosines high, so compare scores only within one search and look at the photos with view_image.",
    }
