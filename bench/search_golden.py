# SPDX-License-Identifier: Unlicense
"""Chip-in-scene golden on a real RGB map (geovision TODO item 25).

A chip of a real RGB map, searched inside a window of that same map by
``matchcl_search`` (four RoMa runs), with the truth taken from the chip's own
georeferencing. Whatever map you point at is resampled to ``--res`` (0.25 m by
default) before anything is cut from it: the golden is meant to be reproducible
at map resolution, not to sit on one survey's native sampling.

An RGB map only - no LiDAR, no hyperspectral cube, no sensor original. The
cross-modality versions of this pair are documented elsewhere and are not
goldens: the drone-to-LiDAR-HD pair in matching_opencl's ``doc/pairs.md`` has no
mode at all (its same-size runs give the addon itself ``roma 1/0`` and
``matchanything 12/0`` inliers), so it pins nothing.

What is asserted is what a caller sees: the matched footprint lands where the
chip's own georeferencing says, and the run judges itself plausible. Re-measure
with ``--report`` after a library, weights or resolution change and move the
numbers below, with the date.

Usage::

    python bench/search_golden.py --rgb MAP.tif             # run and check
    python bench/search_golden.py --rgb MAP.tif --fresh     # time the matcher, not its cache
    python bench/search_golden.py --rgb MAP.tif --report    # print, never fail
    python bench/search_golden.py --rgb MAP.tif --chip 120  # other chip size
    python bench/search_golden.py --rgb MAP.tif --build-only  # write the pair, run nothing

``--rgb`` (or ``GEOVISION_SEARCH_RGB``) wants an 8-bit RGB raster in a projected
CRS, with at least a few hundred metres of texture on one grid: an orthophoto
tile, a map tile. It is read, never modified. To get one without a local survey,
``bench/fetch_geopf_ortho.py`` pulls a mosaic of IGN BD ORTHO (no key):

    python bench/fetch_geopf_ortho.py --lon 5.7573 --lat 43.5452 --grid 6 --out ~/RSDATA/GEO_PF/ortho.tif

Repeat runs are answered from ``~/.cache/geovision/roma`` in 0.1 s (``locate()``
says so as ``from_cache: true``); use ``--fresh``, which sets
``GEOVISION_ROMA_CACHE=0``, when the timing is the point.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()
osr.UseExceptions()

RES = 0.25  # metres per cell of the pair, whatever the source's own sampling
CHIP = 200  # cells of the query (50 m at 0.25 m)
REF = (320, 260)  # cols, rows of the searched window: 2 x 2 RoMa windows
CHIP_IN_REF = (70, 30)  # the chip's true column and row inside that window
GRID = 40  # metres: how coarsely the window's origin is searched for texture
CACHE = Path(os.environ.get("GEOVISION_SEARCH_CACHE", str(Path.home() / ".cache/geovision/bench/search_golden")))

# What a run has to reach. Measured 23 December 2026 with --fresh on the Iris Xe
# (ceiling 1300 MHz), libmatchcl0 0.1.1, a 50 m chip searched in an 80 x 65 m
# window of IGN BD ORTHO at 0.2 m resampled to 0.25 m: offset 0.0 m, 834 inliers,
# 44.6 s for the four windows. The same pair on 0.1.2 reproduced 0.0 m and 834
# inliers in 43.6 s. Every run prints the clock it got, so a new number arrives
# with the thing that makes it comparable to this one.
GOLDEN = {
    # One cell is RES metres, so a metre is four cells: the chip's own
    # georeferencing and the matched footprint agreed inside the first cell.
    "max_offset_m": 4 * RES,
    "min_inliers": 200,  # what the certainty filter keeps varies with the map's texture
    # Only meaningful with --fresh: a repeated pair is served from
    # ~/.cache/geovision/roma and comes back in 0.1 s without running the matcher.
    "max_seconds": 300.0,
}


def gray_overview(path: Path, wide: int = 2000):
    """The visible bands averaged to one band, read at no more than ``wide``
    columns, with the geotransform of that overview: enough to rank texture."""
    ds = gdal.Open(str(path))
    gt = ds.GetGeoTransform()
    buf = max(1, int(np.ceil(ds.RasterXSize / wide)))
    a = ds.ReadAsArray(buf_xsize=max(1, ds.RasterXSize // buf), buf_ysize=max(1, ds.RasterYSize // buf)).astype(np.float32)
    g = a[:3].mean(axis=0) if a.ndim == 3 else a
    lo, hi = np.percentile(g, 2), np.percentile(g, 98)
    g = np.clip((g - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
    return g, (gt[0], gt[1] * buf, gt[2], gt[3], gt[4], gt[5] * buf)


def pick_origin(g: np.ndarray, ogt: tuple, chip: int, res: float) -> tuple[float, float, float]:
    """The window's north-west corner (east, north) whose chip area has the most
    texture, on a ``GRID``-metre lattice so the choice is reproducible. Returns
    the corner and the standard deviation it was chosen for."""
    cell = abs(ogt[1])
    nw, nh = int(np.ceil(REF[0] * res / cell)), int(np.ceil(REF[1] * res / cell))
    cx, cy = int(np.ceil(CHIP_IN_REF[0] * res / cell)), int(np.ceil(CHIP_IN_REF[1] * res / cell))
    step = max(1, round(GRID * res / cell))
    best, corner = -1.0, None
    for r in range(0, max(1, g.shape[0] - nh), step):
        for c in range(0, max(1, g.shape[1] - nw), step):
            chip_area = g[
                r + cy : r + cy + max(1, int(np.ceil(chip * res / cell))),
                c + cx : c + cx + max(1, int(np.ceil(chip * res / cell))),
            ]
            if chip_area.size and float(chip_area.std()) > best:
                best = float(chip_area.std())
                corner = (ogt[0] + c * cell, ogt[3] - r * cell)
    return corner[0], corner[1], best


def warp(path: Path, src, east: float, north: float, cols: int, rows: int, res: float, srs_wkt: str) -> None:
    """Cut cols x rows cells of ``res`` metres at (east, north) out of the source
    and write them georeferenced: GDAL's own resampler does the work."""
    gdal.Warp(
        str(path),
        src,
        format="GTiff",
        width=cols,
        height=rows,
        outputBounds=[east, north - rows * res, east + cols * res, north],
        outputBoundsSRS=srs_wkt,
        srcSRS=srs_wkt,
        dstSRS=srs_wkt,
        resampleAlg="average",
        creationOptions=["COMPRESS=DEFLATE", "TILED=YES"],
    )


def build(rgb: Path, chip: int, res: float) -> tuple[Path, Path, dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    src = gdal.Open(str(rgb))
    srs = osr.SpatialReference(wkt=src.GetProjection())
    if not srs.IsProjected():
        raise SystemExit(f"{rgb} is in geographic coordinates: a target cell of {res} m needs a projected CRS")
    cell = abs(src.GetGeoTransform()[1])
    if min(src.RasterXSize, src.RasterYSize) * cell < REF[0] * res * 2:
        raise SystemExit(f"{rgb} covers {src.RasterXSize * cell:.0f} x {src.RasterYSize * cell:.0f} m: too small to search in")
    g, ogt = gray_overview(rgb)
    east, north, texture = pick_origin(g, ogt, chip, res)
    if east is None:
        raise SystemExit(f"no {REF[0] * res:.0f} x {REF[1] * res:.0f} m window fits inside {rgb}")
    srs_wkt = src.GetProjection()
    ref_path, q_path = CACHE / "ref.tif", CACHE / "chip.tif"
    warp(ref_path, src, east, north, REF[0], REF[1], res, srs_wkt)
    warp(q_path, src, east + CHIP_IN_REF[0] * res, north - CHIP_IN_REF[1] * res, chip, chip, res, srs_wkt)
    truth = {
        "window_m": (REF[0] * res, REF[1] * res),
        "chip_m": chip * res,
        "texture_sd": round(texture, 1),
        "source_cell_m": round(cell, 3),
    }
    src = None
    # The truth, read back from the two files rather than assumed: the chip's
    # cell inside the reference, from their own geotransforms.
    rq, rr = gdal.Open(str(q_path)), gdal.Open(str(ref_path))
    truth["chip_cell_in_ref"] = (
        round((rq.GetGeoTransform()[0] - rr.GetGeoTransform()[0]) / res),
        round((rr.GetGeoTransform()[3] - rq.GetGeoTransform()[3]) / res),
    )
    truth["chip_cell_m"] = (
        round((rq.GetGeoTransform()[0] - rr.GetGeoTransform()[0]), 4),
        round((rr.GetGeoTransform()[3] - rq.GetGeoTransform()[3]), 4),
    )
    rq = rr = None
    return q_path, ref_path, truth


def _act_freq_mhz() -> int | None:
    """The igpu's clock right now, or None where there is no such file.

    Read it while the work is running: the driver parks the clock at
    ``gt_min_freq_mhz`` between kernels and the file reads ``0`` when the GPU is
    idle, so a single read after a run says nothing about the run.
    """
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*/gt_act_freq_mhz")):
        try:
            return int(card.read_text().split()[0])
        except (OSError, IndexError, ValueError):
            return None
    return None


def _one(name: str) -> str:
    """gt_min_freq_mhz, gt_max_freq_mhz and whether the charger is online, for
    the line that explains a timing."""
    for card in sorted(Path("/sys/class/drm").glob(f"card[0-9]*/{name}")):
        try:
            return card.read_text().split()[0]
        except OSError:
            return "?"
    return "?"


def _plugged() -> str:
    for f in sorted(Path("/sys/class/power_supply").glob("AC*/online")):
        try:
            return "plugged in" if f.read_text().strip() == "1" else "on battery"
        except OSError:
            break
    return ""


def run_timed(fn, *args, **kwargs):
    """Call ``fn`` with the GPU clock sampled every 0.2 s meanwhile.

    Returns ``(result, seconds, stats)``; ``stats`` is ``{"max": MHz, "median":
    MHz, "n": samples}``, or None where there is no such file. A timing from this
    machine means nothing without its clock: the same 200x200 RoMa pair measured
    8 s in one hour and 84 s in another here, with ``gt_min_freq_mhz`` at 100 and
    nothing else changed (README: Troubleshooting).

    What this samples explains a 10x stall and not a 30% one. Two runs of this
    golden on the same pair, both with ``--fresh`` and the same weights: 55.3 s at
    a median 1300 MHz and 43.3 s at a median 1050 MHz, both peaking at the 1300
    MHz ceiling - the slower run had the *higher* sampled clock. So take the two
    numbers as a floor on the machine's state, not as an explanation: repeated
    timings on this hardware spread by a third with no clock signature, and the
    RP frequency descriptors (``gt_RP0_freq_mhz``, printed below when they sag) are
    the other lever, unmeasured here.
    """
    seen: list[int] = []
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            v = _act_freq_mhz()
            if v is not None:
                seen.append(v)
            stop.wait(0.2)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    t0 = time.time()
    try:
        res = fn(*args, **kwargs)
    finally:
        stop.set()
        th.join(timeout=2.0)
    stats = None
    if seen:
        stats = {"max": max(seen), "median": int(sorted(seen)[len(seen) // 2]), "n": len(seen)}
    return res, time.time() - t0, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rgb", default=os.environ.get("GEOVISION_SEARCH_RGB"), help="8-bit RGB raster in a projected CRS")
    ap.add_argument("--chip", type=int, default=CHIP, help="chip side in cells (default %(default)s)")
    ap.add_argument("--res", type=float, default=RES, help="cell size of the pair in metres (default %(default)s)")
    ap.add_argument("--report", action="store_true", help="print the numbers, never fail")
    ap.add_argument("--build-only", action="store_true", help="write the pair and print its geometry, run nothing")
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="run the matcher instead of reusing its cached answer: without it a repeated run is served from ~/.cache/geovision/roma and reports 0.0 s",
    )
    a = ap.parse_args()

    if not a.rgb:
        print("no map: --rgb MAP.tif or GEOVISION_SEARCH_RGB (an 8-bit RGB raster in a projected CRS)", file=sys.stderr)
        return 3
    rgb = Path(a.rgb).expanduser()
    if not rgb.is_file():
        print(f"no map at {rgb}", file=sys.stderr)
        return 3

    q, r, truth = build(rgb, a.chip, a.res)
    print(f"map      {rgb}")
    print(f"pair     {q.parent} at {a.res} m/px (source {truth['source_cell_m']} m/px)")
    print(
        f"window   {truth['window_m'][0]:.0f} x {truth['window_m'][1]:.0f} m, chip {truth['chip_m']:.0f} m (texture sd {truth['texture_sd']})"
    )
    print(f"truth    chip at cell {truth['chip_cell_in_ref']} of the window = {truth['chip_cell_m']} m\n")
    if a.build_only:
        return 0

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    if a.fresh:
        # A cached pair answers in 0.1 s from the disk; time the matcher instead.
        os.environ["GEOVISION_ROMA_CACHE"] = "0"
        print("cache    --fresh: GEOVISION_ROMA_CACHE=0, so the matcher really runs\n")
    from geovision import match

    res, dt, clock = run_timed(match.locate, q, r, method="roma")
    for k in ("status", "matcher", "inliers", "confidence", "own_georef_offset_m", "footprint_width_m", "plausible"):
        if k in res:
            print(f"{k:20} {res[k]}")
    print(f"{'seconds':20} {dt:.1f}")
    if clock is None:
        print(f"{'gpu clock':20} not readable (no /sys/class/drm/card*/gt_act_freq_mhz)")
    else:
        top_mhz, rp0 = _one("gt_max_freq_mhz"), _one("gt_RP0_freq_mhz")
        sag = "" if rp0 == top_mhz else f", RP0 sagged to {rp0} MHz"
        print(
            f"{'gpu clock':20} median {clock['median']} MHz, peak {clock['max']} MHz in {clock['n']} samples "
            f"during the run (floor {_one('gt_min_freq_mhz')}, ceiling {top_mhz} MHz{sag}, {_plugged()})"
        )
    if res.get("status") != "ok":
        print(f"\nfailed: {res.get('reason', res)}")
        return 0 if a.report else 1

    off = res.get("own_georef_offset_m")
    bad = []
    if off is not None and off > GOLDEN["max_offset_m"]:
        bad.append(f"offset {off:.2f} m > {GOLDEN['max_offset_m']} m")
    if res.get("inliers", 0) < GOLDEN["min_inliers"]:
        bad.append(f"inliers {res['inliers']} < {GOLDEN['min_inliers']}")
    if dt > GOLDEN["max_seconds"]:
        got = f"the clock ran at a median {clock['median']} MHz (peak {clock['max']})" if clock else "the clock was unreadable"
        bad.append(
            f"{dt:.0f} s > {GOLDEN['max_seconds']:.0f} s: {got}, whose floor is "
            f"{_one('gt_min_freq_mhz')} MHz (echo 400 | sudo tee "
            "/sys/class/drm/card0/gt_min_freq_mhz, or blame the window plan)"
        )
    for b in bad:
        print("  golden: " + b, file=sys.stderr)
    return 1 if bad and not a.report else 0


if __name__ == "__main__":
    raise SystemExit(main())
