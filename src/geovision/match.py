"""Locate an image inside a georeferenced reference (orthophoto, satellite scene).

SIFT features + RANSAC homography (OpenCV, always available). Works for
nadir drone frames, scanned air photos and satellite chips against a local
orthophoto of similar season and resolution. Cross-modality pairs (thermal,
SAR, maps) need a learned matcher: RoMa (dense, DINOv2-based), run on the
OpenCL device through matchcl (a separate package, no PyTorch) with the
weights in ~/models/roma. matchcl matches same-size images cell for cell and
searches a smaller query inside a larger reference, so the reference must
cover the query's footprint — and since it pays one RoMa run per window, a
reference far larger than the query is refused past a window budget that
``ref_window_lonlat`` lifts. ``method="auto"`` tries SIFT first
and falls back to RoMa when SIFT fails or is unsure.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from .raster import open_raster, pixel_to_lonlat, read_sample


def _gray(path: Path, max_px: int, window=None) -> tuple[np.ndarray, float, tuple[int, int]]:
    ds = open_raster(path)
    nb = min(ds.RasterCount, 3)
    arr = read_sample(ds, max_px, list(range(1, nb + 1)), window)
    g = np.nanmean(arr, axis=0)
    v = g[np.isfinite(g)]
    lo, hi = (np.percentile(v, 2), np.percentile(v, 98)) if v.size else (0, 1)
    g8 = (np.clip((np.nan_to_num(g, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    full = (window[2], window[3]) if window else (ds.RasterXSize, ds.RasterYSize)
    scale = full[0] / g8.shape[1]
    return g8, scale, full


def locate(
    query: Path, reference: Path, max_px: int = 1600, ref_window_lonlat: list[float] | None = None, method: str = "auto"
) -> dict:
    """Return the query footprint (lon/lat corners and centre) in the reference."""
    ref_ds = open_raster(reference)
    window = None
    if ref_window_lonlat:
        from .raster import lonlat_to_pixel

        w_, s_, e_, n_ = ref_window_lonlat
        a = lonlat_to_pixel(ref_ds, w_, n_)
        b = lonlat_to_pixel(ref_ds, e_, s_)
        if a and b:
            x0, y0 = max(0, int(min(a[0], b[0]))), max(0, int(min(a[1], b[1])))
            x1, y1 = min(ref_ds.RasterXSize, int(max(a[0], b[0]))), min(ref_ds.RasterYSize, int(max(a[1], b[1])))
            if x1 > x0 and y1 > y0:
                window = (x0, y0, x1 - x0, y1 - y0)
    q, qs, qfull = _gray(query, max_px)
    r, rs, _ = _gray(reference, max_px * 2, window)
    tried = []
    res = None
    if method in ("auto", "sift"):
        res = _locate_pairs(*_sift_pairs(q, r), q, ref_ds, window, rs, query, "sift")
        tried.append(res)
    if method == "roma" or (method == "auto" and (res["status"] != "ok" or res.get("confidence") == "low")):
        hit: dict = {}
        try:
            res = _locate_pairs(*_roma_pairs(q, r, hit=hit), q, ref_ds, window, rs, query, "roma")
            # An answer from the disk and an answer from the device look alike
            # here, and the first arrives some hundred times faster. Say which.
            res["from_cache"] = bool(hit.get("from_cache"))
        except ImportError as exc:
            res = {"status": "failed", "matcher": "roma", "reason": f"RoMa unavailable: {exc}", "enable": _MATCHCL_ENABLE}
        except (OSError, RuntimeError) as exc:
            res = {"status": "failed", "matcher": "roma", "reason": f"RoMa unavailable: {exc}"}
        tried.append(res)
    if method == "auto" and len(tried) == 2:
        ok = [t for t in tried if t["status"] == "ok"]
        res = max(ok, key=lambda t: t["inliers"]) if ok else tried[-1]
        res["tried"] = [{"matcher": t.get("matcher"), "status": t["status"], "inliers": t.get("inliers")} for t in tried]
    return res


def _sift_pairs(q: np.ndarray, r: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    sift = cv2.SIFT_create(nfeatures=8000)
    kq, dq = sift.detectAndCompute(q, None)
    kr, dr = sift.detectAndCompute(r, None)
    if dq is None or dr is None or len(kq) < 10 or len(kr) < 10:
        return None, None, 0
    flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64})
    good = []
    for pair in flann.knnMatch(dq, dr, k=2):
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    src = np.float32([kq[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kr[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    return src, dst, len(good)


_MATCHCL_CACHE: dict = {}  # matcher name -> (Context, Matcher), loaded once per process.

_MATCHCL_ENABLE = (
    "install the matchcl package (python3-matchcl; sources: https://github.com/YannChemin/matching_opencl), "
    "then fetch the weights once with 'matchcl fetch roma' (they go to ~/models)"
)

# What the library says when the cached matcher's geometry is the wrong one: a
# matcher keeps the cell size its first run fixed, so the next query of another
# size needs a fresh load (matchcl's own words, load_matcher_again below).
_MATCHCL_RELOAD = ("load the matcher again", "load it again")

# One RoMa run per search window, so the window count is the cost: 10-14 s each on
# an integrated GPU at full clocks. Measured 23 December 2026 on the Iris Xe, five
# --fresh runs of a four-window search: 41.8 to 56.7 s, the clock at its 1300 MHz
# ceiling in all five (bench/search_golden.py prints the clock it samples during
# its own run; that explains a 10x stall when the driver parks at the 100 MHz
# floor, and not this 35%). 24 windows is 4 to 6 minutes; past that the reference
# must be narrowed.
_MATCHCL_WINDOW_BUDGET = 24


def _matchcl_matcher(matcher: str):
    """The (Context, Matcher) of one matcher, loaded once per process. The
    weights must be present: nothing is fetched at run time."""
    if matcher not in _MATCHCL_CACHE:
        import matchcl  # ImportError: locate() reports the matcher as unavailable.

        missing = [w.path for w in matchcl.weights_status(matcher) if w.state != "present"]
        if missing:
            raise RuntimeError(f"{matcher} weights missing ({', '.join(missing)}): run 'matchcl fetch {matcher}'")
        ctx = matchcl.Context(verbose=0)
        _MATCHCL_CACHE[matcher] = (ctx, ctx.load(matcher))
    return _MATCHCL_CACHE[matcher]


def _matchcl_forget(matcher: str):
    """Drop a cached matcher and free it: the matcher first, then the context
    it was loaded from."""
    old = _MATCHCL_CACHE.pop(matcher, None)
    for obj in reversed(old or ()):
        try:
            obj.close()
        except Exception:  # Nothing to close (a stub module in the tests).
            pass


def _matchcl_call(matcher: str, run):
    """run(model) on the process's matcher, matchcl errors reported as
    RuntimeError (locate() turns those into the matcher being unavailable). A
    run the library asks to reload — the query has another size than the last
    one this process matched — retries once on a freshly loaded matcher, so one
    long-lived server can locate queries of any size, not of one."""
    import matchcl

    for attempt in (0, 1):
        model = _matchcl_matcher(matcher)[1]
        try:
            return run(model)
        except matchcl.Error as exc:
            if attempt or not any(key in str(exc) for key in _MATCHCL_RELOAD):
                raise RuntimeError(f"matchcl: {exc}") from exc
            _matchcl_forget(matcher)


def _roma_cache_on() -> bool:
    """Whether a RoMa match may be answered from the cache. Read at call time,
    so a caller can set it after import (``bench/search_golden.py --fresh``).
    ``GEOVISION_ROMA_CACHE=0`` (or ``false``, ``no``, ``off``, empty) runs the
    matcher on every call."""
    return os.environ.get("GEOVISION_ROMA_CACHE", "1").strip().lower() not in ("0", "false", "no", "off", "")


def _roma_pairs(q: np.ndarray, r: np.ndarray, n: int = 5000, hit: dict | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Dense RoMa matches sampled by certainty, in cells of q and r; cached by
    image content. The matcher runs on the OpenCL device through matchcl: same
    sizes match cell for cell, a smaller query is searched inside the reference
    (one run per window, so a reference much larger than the query is refused
    until it is narrowed).

    ``hit``, if given, is filled with ``from_cache``: whether the answer came
    off the disk instead of the device. A cached pair returns in a tenth of a
    second, and a caller timing or trusting a match needs to know the matcher
    never ran."""
    import hashlib
    from math import ceil

    from .util import CACHE_DIR

    if hit is not None:
        hit["from_cache"] = False
    use_cache = _roma_cache_on()
    key = hashlib.sha1(q.tobytes() + r.tobytes() + bytes(str((q.shape, r.shape, n)), "ascii")).hexdigest()[:16]
    cache = CACHE_DIR / "roma" / f"{key}.npz"
    if use_cache and cache.exists():
        z = np.load(cache)
        if hit is not None:
            hit["from_cache"] = True
        return z["src"], z["dst"], len(z["src"])

    if q.shape[0] > r.shape[0] or q.shape[1] > r.shape[1]:
        raise RuntimeError(
            f"query ({q.shape[1]}x{q.shape[0]}) is larger than the reference ({r.shape[1]}x{r.shape[0]}): "
            "matchcl searches the query inside the reference, so the reference must cover the query's "
            "footprint — narrow it with ref_window_lonlat (ref_bbox through the tool)"
        )
    search = q.shape != r.shape
    windows = ceil(r.shape[1] / q.shape[1]) * ceil(r.shape[0] / q.shape[0]) if search else 1
    if windows > _MATCHCL_WINDOW_BUDGET:
        raise RuntimeError(
            f"searching a {q.shape[1]}x{q.shape[0]} query inside a {r.shape[1]}x{r.shape[0]} reference needs "
            f"{windows} windows of 10-14 s each: narrow the reference with ref_window_lonlat (ref_bbox "
            f"through the tool) to at most {_MATCHCL_WINDOW_BUDGET} windows"
        )

    def run(model):
        runs = model.search(q, r, num=n) if search else model.match(q, r, num=n)
        with runs as ms:
            # A search merges every kept window's matches: keep the n best by
            # cost, so RANSAC's input stays the size of a same-size match.
            keep = np.argsort(ms.cost)[:n] if ms.n > n else np.arange(ms.n)
            src = np.stack([ms.xa[keep], ms.ya[keep]], axis=1).astype(np.float32).reshape(-1, 1, 2)
            dst = np.stack([ms.xb[keep], ms.yb[keep]], axis=1).astype(np.float32).reshape(-1, 1, 2)
            return src, dst, len(keep)

    src, dst, count = _matchcl_call("roma", run)
    if use_cache:  # A cache the caller turned off is not a place to leave files.
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, src=src, dst=dst)
    return src, dst, count


def _locate_pairs(src, dst, n_good, q, ref_ds, window, rs, query: Path, matcher: str) -> dict:
    if src is None:
        return {"status": "failed", "matcher": matcher, "reason": "too few features (uniform image, or very different modality)"}
    good = range(n_good)
    if len(good) < 12:
        return {
            "status": "failed",
            "matcher": matcher,
            "reason": f"only {len(good)} matches",
            "advice": "Try a reference of similar season/resolution, crop the reference with ref_window_lonlat, or method=roma.",
        }
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        return {"status": "failed", "matcher": matcher, "reason": "no consistent homography"}
    ninl = int(inl.sum())
    h, w = q.shape
    corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h], [w / 2, h / 2]]).reshape(-1, 1, 2), H)[:, 0]
    ox, oy = (window[0], window[1]) if window else (0, 0)
    ll = [pixel_to_lonlat(ref_ds, float(ox + x * rs), float(oy + y * rs)) for x, y in corners]
    if any(p is None for p in ll):
        return {"status": "matched_but_reference_not_georeferenced", "inliers": ninl}
    conf = "high" if ninl >= 60 and ninl / len(good) > 0.3 else "medium" if ninl >= 25 else "low"
    out = {
        "status": "ok",
        "matcher": matcher,
        "inliers": ninl,
        "matches": len(good),
        "confidence": conf,
        "centre_lonlat": [round(ll[4][0], 6), round(ll[4][1], 6)],
        "corners_lonlat": [[round(x, 6), round(y, 6)] for x, y in ll[:4]],
        "note": "Homography assumes a planar scene; oblique frames over relief give a rough footprint only.",
    }
    own = _own_centre(query)
    if own:
        from .util import haversine_m

        out["own_georef_offset_m"] = round(haversine_m(own[1], own[0], ll[4][1], ll[4][0]), 2)
        out["own_centre_lonlat"] = [round(own[0], 6), round(own[1], 6)]
        try:  # Footprint size against the query's own: a wrong match rarely keeps the scale.
            from .util import haversine_m as hv

            qd = open_raster(query)
            c0 = pixel_to_lonlat(qd, 0, 0)
            c1 = pixel_to_lonlat(qd, qd.RasterXSize, 0)
            own_w = hv(c0[1], c0[0], c1[1], c1[0])
            got_w = hv(ll[0][1], ll[0][0], ll[1][1], ll[1][0])
            out["footprint_width_m"] = {"matched": round(got_w, 1), "own": round(own_w, 1)}
            if not 0.8 < got_w / max(own_w, 1e-6) < 1.25 or out["own_georef_offset_m"] > max(20.0, 0.25 * own_w):
                out["plausible"] = False
                out["confidence"] = "low"
                out["warning"] = (
                    "The matched footprint disagrees with the query's own georeferencing (scale or position): "
                    "probably a wrong match; narrow the search with ref_bbox around the expected place."
                )
            else:
                out["plausible"] = True
        except Exception:  # Size check is best effort.
            pass
    return out


def _own_centre(path: Path) -> tuple[float, float] | None:
    """Centre of a georeferenced query, to report its offset from the reference."""
    try:
        ds = open_raster(path)
        return pixel_to_lonlat(ds, ds.RasterXSize / 2, ds.RasterYSize / 2)
    except Exception:  # Not georeferenced.
        return None
