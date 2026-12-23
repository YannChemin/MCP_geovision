"""Read GRASS GIS maps through GRASS itself.

GDAL on this machine has no GRASS driver, so a GRASS raster, 3D raster or
vector map is read by running GRASS (``grass --tmp-mapset <project> --exec``)
in a throwaway mapset: maps are never modified and no lock is left on the
user's mapsets. A map is named ``grass:<GISDBASE>/<project>/<mapset>/<map>``;
add ``raster/``, ``raster_3d/`` or ``vector/`` before the map name when a name
exists in more than one kind.

- ``export`` writes a GeoTIFF (raster), an ENVI cube (3D raster; wavelengths,
  scale factor and acquisition time from the i.hyper ``hyper.json`` when
  present) or a GeoPackage (vector) into the geovision cache, and reuses it
  while the map is unchanged. 3D rasters are read in tile-aligned strips so
  that each compressed tile is decompressed once.
- ``stream_3d`` yields a 3D raster at full resolution in strips of whole
  tile rows, through a named pipe (nothing large is written to disk), for
  block means and tiled processing of cubes too large for memory.
- ``spectra_at`` reads full-resolution spectra at points with ``r3.what``
  (one 3D point per depth), without exporting the cube.

GRASS modules report their progress to MetaMonitor
(https://github.com/YannChemin/MetaMonitor) through the ``libmmgrass`` hook;
``stream_3d`` also writes its own slot (strips done over strips).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import select
import subprocess
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .util import CACHE_DIR, mm_slot

PREFIX = "grass:"
KINDS = {"raster": "cellhd", "raster_3d": "grid3", "vector": "vector"}
# Voxels exported for a whole-map look when no resolution is given.
DEFAULT_MAX_PIXELS = 1_500_000
# A 3D raster's whole-map look is limited in voxels (about 400 MB as float32).
DEFAULT_MAX_VOXELS = 100_000_000
MAX_VOXELS = 400_000_000
MEAN_MAX_NATIVE = 5_000_000_000  # Native voxels a block mean may stream (about 7 min).
STRIP_BYTES = 300_000_000  # RAM for one full-resolution strip.


@dataclass
class GrassMap:
    project: Path
    mapset: str
    name: str
    kind: str

    @property
    def mapset_dir(self) -> Path:
        return self.project / self.mapset

    @property
    def full(self) -> str:
        return f"{self.name}@{self.mapset}"

    @property
    def header(self) -> Path:
        if self.kind == "raster":
            return self.mapset_dir / "cellhd" / self.name
        if self.kind == "raster_3d":
            return self.mapset_dir / "grid3" / self.name / "cellhd"
        return self.mapset_dir / "vector" / self.name / "head"


def is_grass(spec: str | os.PathLike) -> bool:
    return str(spec).startswith(PREFIX)


def parse(spec: str) -> GrassMap:
    """Split ``grass:<GISDBASE>/<project>/<mapset>/[kind/]<map>``; fail loudly on anything else."""
    parts = Path(os.path.expanduser(str(spec)[len(PREFIX) :])).parts
    kind = None
    if len(parts) >= 2 and parts[-2] in KINDS:
        kind, parts = parts[-2], parts[:-2] + parts[-1:]
    if len(parts) < 4:
        raise ValueError(f"<{spec}>: expected grass:<GISDBASE>/<project>/<mapset>/<map>.")
    name = parts[-1].split("@")[0]
    mapset_dir = Path(*parts[:-1])
    if not (mapset_dir / "WIND").is_file():
        raise FileNotFoundError(f"<{mapset_dir}> is not a GRASS mapset (no WIND file).")
    found = [k for k, d in KINDS.items() if (mapset_dir / d / name).exists()]
    if kind:
        if kind not in found:
            raise FileNotFoundError(f"No {kind} map <{name}> in mapset <{mapset_dir}>.")
    elif not found:
        raise FileNotFoundError(f"No map <{name}> in mapset <{mapset_dir}>.")
    elif len(found) > 1:
        raise ValueError(f"<{name}> exists as {', '.join(found)}: add the kind, e.g. .../{found[0]}/{name}.")
    else:
        kind = found[0]
    return GrassMap(mapset_dir.parent, mapset_dir.name, name, kind)


def header(gm: GrassMap) -> dict:
    """Cell header of a raster or 3D raster, keys lower-cased."""
    out = {}
    for line in gm.header.read_text(errors="replace").splitlines():
        k, _, v = line.partition(":")
        out[k.strip().lower()] = v.strip()
    return out


def crs_wkt(gm: GrassMap) -> str:
    """The project's CRS as WKT1, which ENVI headers and GDAL expect (PROJ_WKT is WKT2)."""
    from osgeo import osr

    perm = gm.project / "PERMANENT"
    srs = osr.SpatialReference()
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    if (perm / "PROJ_SRID").is_file():
        srs.SetFromUserInput((perm / "PROJ_SRID").read_text().strip())
    elif (perm / "PROJ_WKT").is_file():
        srs.ImportFromWkt((perm / "PROJ_WKT").read_text())
    else:
        raise ValueError(f"Project <{gm.project}> has no PROJ_WKT or PROJ_SRID: cannot georeference its maps.")
    return srs.ExportToWkt()


def hyper_meta(gm: GrassMap) -> dict:
    """i.hyper metadata of a 3D raster (wavelengths, scale, time), or {}."""
    f = gm.mapset_dir / "grid3" / gm.name / "hyper.json"
    if gm.kind != "raster_3d" or not f.is_file():
        return {}
    d = json.loads(f.read_text())
    ext = d.get("extended_metadata", {})
    return {
        "wavelength": d.get("bands", {}).get("wavelength"),
        "fwhm": d.get("bands", {}).get("fwhm"),
        "scale_factor": ext.get("radiometry", {}).get("scale_factor"),
        "acquired": ext.get("acquisition", {}).get("start_time_utc"),
        "sensor": d.get("sensor"),
        "quantity": d.get("radiometric_quantity"),
    }


def run(gm: GrassMap, script: str, timeout: float = 3600) -> str:
    """Run a bash script in a throwaway mapset of the map's project; raise with GRASS's own message on failure."""
    env = dict(os.environ, RASTER3D_DEFAULT_CACHE_SIZE="40000", RASTER3D_MAX_CACHE_SIZE="2000000000")
    r = subprocess.run(
        ["grass", "--tmp-mapset", str(gm.project), "--exec", "bash", "-c", "set -e\n" + script],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    if r.returncode:
        err = [ln for ln in r.stderr.splitlines() if "ERROR" in ln or "rror" in ln][-5:] or r.stderr.splitlines()[-5:]
        raise RuntimeError(f"GRASS failed on <{gm.full}>: " + " | ".join(err))
    return r.stdout


def _grid(gm: GrassMap, window: tuple[float, float, float, float] | None, res: float | None, max_pixels: int):
    """Output grid (west, north, cols, rows, res) aligned on the map's own origin."""
    hd = header(gm)
    n, s, e, w = (float(hd[k]) for k in ("north", "south", "east", "west"))
    native = float(hd["n-s resol"])
    if window:
        x0, y0, x1, y1 = window
        w2 = w + math.floor((max(min(x0, x1), w) - w) / native) * native
        n2 = n - math.floor((n - min(max(y0, y1), n)) / native) * native
        e2, s2 = min(max(x0, x1), e), max(min(y0, y1), s)
    else:
        w2, n2, e2, s2 = w, n, e, s
    if e2 <= w2 or n2 <= s2:
        raise ValueError(f"The window does not overlap <{gm.full}> ({w}, {s}, {e}, {n}).")
    if res is None:
        res = max(native, math.sqrt((e2 - w2) * (n2 - s2) / max_pixels))
        res = native * math.ceil(res / native - 1e-9)
    cols, rows = max(1, int((e2 - w2) / res)), max(1, int((n2 - s2) / res))
    return w2, n2, cols, rows, res


def _cache_name(gm: GrassMap, *key) -> Path:
    st = gm.header.stat()
    h = hashlib.sha1(json.dumps([str(gm.mapset_dir), gm.name, gm.kind, st.st_mtime, st.st_size, *key]).encode()).hexdigest()
    d = CACHE_DIR / "grass"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{gm.name}_{h[:12]}"


def export(
    spec: str | GrassMap,
    window: tuple[float, float, float, float] | None = None,
    res: float | None = None,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    resample: str = "auto",
) -> Path:
    """Export a GRASS map to a file GDAL/OGR reads; ``window`` is (x0, y0, x1, y1) in the map's CRS.

    A 3D raster on a coarser grid than its own is a block mean of the
    full-resolution voxels (``resample="mean"``, the default): a sub-pixel
    object then stays in the export as a mixture. ``"nearest"`` samples one
    voxel per output pixel, faster, and keeps the full-resolution noise, which
    is what a background covariance for full-resolution detection needs.
    ``"auto"`` takes the mean up to MEAN_MAX_NATIVE full-resolution voxels in
    the window (the mean streams them all) and the nearest voxel beyond; the
    ENVI header's description says which was used.
    """
    gm = parse(spec) if isinstance(spec, str) else spec
    if gm.kind == "vector":
        out = _cache_name(gm).with_suffix(".gpkg")
        if not out.exists():
            run(gm, f"v.out.ogr input={gm.full} output={out} format=GPKG --quiet")
        return out
    if gm.kind == "raster_3d" and max_pixels == DEFAULT_MAX_PIXELS:
        max_pixels = max(1, DEFAULT_MAX_VOXELS // int(header(gm)["nofdepths"]))
    w, n, cols, rows, r = _grid(gm, window, res, max_pixels)
    if gm.kind == "raster":
        out = _cache_name(gm, w, n, cols, rows, r).with_suffix(".tif")
        if not out.exists():
            run(
                gm,
                f"g.region n={n} w={w} s={n - rows * r} e={w + cols * r} res={r}\n"
                f"r.out.gdal input={gm.full} output={out} format=GTiff createopt=COMPRESS=DEFLATE,TILED=YES --quiet -c",
            )
        return out
    if resample not in ("auto", "mean", "nearest"):
        raise ValueError("resample must be 'auto', 'mean' or 'nearest'.")
    native = float(header(gm)["n-s resol"])
    k = round(r / native)
    if resample == "auto":
        big = rows * cols * k * k * int(header(gm)["nofdepths"]) > MEAN_MAX_NATIVE
        resample = "nearest" if big or abs(k * native - r) > 1e-6 * r else "mean"
    if resample == "mean" and k > 1:
        if abs(k * native - r) > 1e-6 * r:
            raise ValueError(f"res {r} is not a multiple of the native {native} m: a block mean needs one.")
        return _export_3d_mean(gm, w, n, cols, rows, r, k)
    return _export_3d(gm, w, n, cols, rows, r)


def _hdr(gm: GrassMap, out: Path, w: float, n: float, cols: int, rows: int, depths: int, r: float, how: str) -> None:
    meta = hyper_meta(gm)
    lines = [
        "ENVI",
        f"description = {{GRASS 3D raster {gm.full} of {gm.project}, exported by geovision ({how})}}",
        f"samples = {cols}",
        f"lines = {rows}",
        f"bands = {depths}",
        "header offset = 0",
        "file type = ENVI Standard",
        "data type = 4",
        "interleave = bsq",
        "byte order = 0",
        "data ignore value = -9999",
        f"map info = {{Arbitrary, 1, 1, {w}, {n}, {r}, {r}, 0, units=Meters}}",
        "coordinate system string = {" + crs_wkt(gm).replace("\n", "") + "}",
    ]
    if meta.get("wavelength"):
        lines += [
            "wavelength units = Nanometers",
            "wavelength = {" + ", ".join(f"{x:.3f}" for x in meta["wavelength"]) + "}",
        ]
        if meta.get("fwhm"):
            lines.append("fwhm = {" + ", ".join(f"{x:.3f}" for x in meta["fwhm"]) + "}")
    if meta.get("scale_factor") and float(meta["scale_factor"]) > 1:
        lines.append(f"reflectance scale factor = {float(meta['scale_factor']):g}")
    if meta.get("acquired"):
        lines.append(f"acquisition time = {meta['acquired']}")
    if meta.get("sensor"):
        lines.append(f"sensor type = {meta['sensor']}")
    out.with_suffix(".hdr").write_text("\n".join(lines) + "\n")


def native_grid(gm: GrassMap, window: tuple[float, float, float, float] | None = None):
    """Full-resolution grid (west, north, cols, rows, res) of a window, on the map's own cells."""
    return _grid(gm, window, float(header(gm)["n-s resol"]), 1)


def stream_3d(
    gm: GrassMap,
    grid: tuple[float, float, int, int, float],
    strip_bytes: int = STRIP_BYTES,
    label: str = "",
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(row0, block)`` strips of a 3D raster on a full-resolution ``grid``.

    ``block`` is (depths, rows, cols) float32 in the stored units, NaN where
    null. Strips are whole tile rows of the map (each compressed tile is
    decompressed once) and come through a named pipe from one GRASS session
    in a throwaway mapset, so no strip is written to disk. Progress goes to a
    MetaMonitor slot (https://github.com/YannChemin/MetaMonitor).
    """
    hd = header(gm)
    w, n, cols, rows, r = grid
    native = float(hd["n-s resol"])
    if abs(r - native) > 1e-9:
        raise ValueError("stream_3d reads the full-resolution grid; use native_grid().")
    depths, bottom, tb = int(hd["nofdepths"]), float(hd["bottom"]), float(hd["t-b resol"])
    ty = int(hd["tiledimensiony"])
    per_row = cols * depths * 4
    tile_rows = max(1, strip_bytes // (per_row * ty))
    # The first strip ends on a tile boundary of the map, so the others start on one.
    off = round((float(hd["north"]) - n) / native) % ty
    bounds, r0 = [], 0
    while r0 < rows:
        h = tile_rows * ty - (off if r0 == 0 else 0)
        h = min(max(1, h), rows - r0)
        bounds.append((r0, h))
        r0 += h
    env = dict(os.environ, RASTER3D_DEFAULT_CACHE_SIZE="40000", RASTER3D_MAX_CACHE_SIZE="2000000000")
    slot = f"geovision-r3-{os.getpid()}"
    name = f"geovision {label or gm.name}: full-resolution strips"
    with tempfile.TemporaryDirectory(prefix="geovision-fifo-") as td:
        fifo = Path(td) / "strip.bin"
        os.mkfifo(fifo)
        cmds = [
            f"g.region -3 n={n - a * r} s={n - (a + h) * r} w={w} e={w + cols * r} "
            f"b={bottom} t={bottom + depths * tb} nsres3={r} ewres3={r} tbres={tb}\n"
            f"r3.out.bin input={gm.full} output={fifo} bytes=4 order=little null=-9999 --quiet --overwrite"
            for a, h in bounds
        ]
        err = open(Path(td) / "stderr.txt", "w+")
        p = subprocess.Popen(
            ["grass", "--tmp-mapset", str(gm.project), "--exec", "bash", "-c", "set -e\n" + "\n".join(cmds)],
            stdout=subprocess.DEVNULL,
            stderr=err,
            env=env,
        )
        # Non-blocking, so a GRASS failure before the pipe opens cannot hang us.
        fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        try:
            fcntl.fcntl(fd, 1031, 1 << 20)  # F_SETPIPE_SZ: 1 MB instead of 64 KB.
        except OSError:
            pass
        try:
            for k, (a, h) in enumerate(bounds):
                buf = bytearray(h * per_row)
                mv, got = memoryview(buf), 0
                while got < len(buf):
                    try:
                        m = os.readv(fd, [mv[got:]])
                    except BlockingIOError:
                        # A writer is there but the pipe is empty: wait for data.
                        select.select([fd], [], [], 0.5)
                        continue
                    if m > 0:
                        got += m
                        continue
                    if p.poll() is not None:
                        err.seek(0)
                        txt = err.read().splitlines()
                        lines = (
                            [ln for ln in txt if "rror" in ln][-5:]
                            or txt[-5:]
                            or [f"exit {p.returncode}, {got} of {len(buf)} bytes"]
                        )
                        raise RuntimeError(f"GRASS stopped while streaming <{gm.full}>: " + " | ".join(lines))
                    time.sleep(0.005)
                blk = np.frombuffer(buf, dtype="<f4").reshape(depths, h, cols)
                blk = np.where(blk == -9999, np.nan, blk).astype(np.float32)
                mm_slot(slot, name, k + 1, len(bounds), f"strip {k + 1}/{len(bounds)}, rows {a}-{a + h}")
                yield a, blk
            p.wait(timeout=60)
            mm_slot(slot, name, 1, 1, f"{len(bounds)} strips", state="done")
        except BaseException:
            mm_slot(slot, name, 0, 1, "stopped", state="failed")
            raise
        finally:
            os.close(fd)
            if p.poll() is None:
                # SIGTERM to the grass parent removes its throwaway mapset.
                p.terminate()
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
            err.close()


def _export_3d_mean(gm: GrassMap, w: float, n: float, cols: int, rows: int, r: float, k: int) -> Path:
    """Block mean of k x k full-resolution voxels per output pixel, NaN-aware."""
    hd = header(gm)
    depths = int(hd["nofdepths"])
    if rows * cols * depths > MAX_VOXELS:
        raise ValueError(
            f"{rows} x {cols} x {depths} voxels exceed {MAX_VOXELS:.0e}: give a smaller window or a coarser res "
            f"(native {float(hd['n-s resol'])} m)."
        )
    out = _cache_name(gm, w, n, cols, rows, r, "mean").with_suffix(".bsq")
    if out.exists() and out.with_suffix(".hdr").exists():
        return out
    nat = float(hd["n-s resol"])
    grid = (w, n, cols * k, rows * k, nat)
    tmp = out.with_suffix(".part")
    dst = np.memmap(tmp, dtype="<f4", mode="w+", shape=(depths, rows, cols))
    carry = None  # Full-resolution rows left over until k of them are there.
    done = 0
    for _, blk in stream_3d(gm, grid, label=f"{gm.name} block mean x{k}"):
        blk = blk if carry is None else np.concatenate([carry, blk], axis=1)
        use = (blk.shape[1] // k) * k
        if use:
            v = blk[:, :use].reshape(depths, use // k, k, cols, k)
            with np.errstate(invalid="ignore"):
                cnt = np.isfinite(v).sum(axis=(2, 4))
                m = np.nansum(v, axis=(2, 4)) / np.maximum(cnt, 1)
            # A pixel half empty (footprint edge) is left out rather than half averaged.
            m[cnt < (k * k + 1) // 2] = np.nan
            dst[:, done : done + use // k] = np.nan_to_num(m, nan=-9999)
            done += use // k
        carry = blk[:, use:] if use < blk.shape[1] else None
    if done != rows:
        raise RuntimeError(f"block mean of <{gm.full}> filled {done} of {rows} rows")
    dst.flush()
    del dst
    os.replace(tmp, out)
    _hdr(gm, out, w, n, cols, rows, depths, r, f"block mean of {k} x {k} voxels")
    return out


def _export_3d(gm: GrassMap, w: float, n: float, cols: int, rows: int, r: float) -> Path:
    hd = header(gm)
    depths, bottom, tb = int(hd["nofdepths"]), float(hd["bottom"]), float(hd["t-b resol"])
    if rows * cols * depths > MAX_VOXELS:
        raise ValueError(
            f"{rows} x {cols} x {depths} voxels exceed {MAX_VOXELS:.0e}: give a smaller window or a coarser res "
            f"(native {float(hd['n-s resol'])} m)."
        )
    out = _cache_name(gm, w, n, cols, rows, r).with_suffix(".bsq")
    if out.exists() and out.with_suffix(".hdr").exists():
        return out
    # Strips of whole tile rows, sized so that one strip's tiles stay in the cache
    # across all depths (each tile then decompressed once).
    tile_m = int(hd["tiledimensiony"]) * float(hd["n-s resol"])
    tiles_x = math.ceil(cols * r / (int(hd["tiledimensionx"]) * float(hd["e-w resol"])))
    strip_tiles = max(1, int(40000 / max(1, tiles_x * math.ceil(depths / int(hd["tiledimensionz"])))))
    rows_per_strip = max(1, int(strip_tiles * tile_m / r))
    with tempfile.TemporaryDirectory(prefix="geovision-r3-", dir=out.parent) as td:
        cmds, strips = [], []
        for k, r0 in enumerate(range(0, rows, rows_per_strip)):
            h = min(rows_per_strip, rows - r0)
            f = Path(td) / f"strip_{k}.bin"
            strips.append((f, h))
            cmds.append(
                f"g.region -3 n={n - r0 * r} s={n - (r0 + h) * r} w={w} e={w + cols * r} "
                f"b={bottom} t={bottom + depths * tb} nsres3={r} ewres3={r} tbres={tb}\n"
                f"r3.out.bin input={gm.full} output={f} bytes=4 order=little null=-9999 --quiet"
            )
        run(gm, "\n".join(cmds))
        dst = np.memmap(out, dtype="<f4", mode="w+", shape=(depths, rows, cols))
        r0 = 0
        for f, h in strips:
            dst[:, r0 : r0 + h, :] = np.fromfile(f, dtype="<f4").reshape(depths, h, cols)
            r0 += h
        dst.flush()
        del dst
    _hdr(gm, out, w, n, cols, rows, depths, r, "nearest voxel")
    return out


def spectra_at(spec: str | GrassMap, points: list[tuple[float, float]], half: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Full-resolution spectra of a 3D raster at map coordinates, averaged over a (2*half+1)^2 window.

    Returns (wavelengths or depth numbers, array (points, depths)); NaN where null.
    """
    gm = parse(spec) if isinstance(spec, str) else spec
    if gm.kind != "raster_3d":
        raise ValueError(f"<{gm.full}> is a {gm.kind}, not a 3D raster.")
    hd = header(gm)
    depths, bottom, tb = int(hd["nofdepths"]), float(hd["bottom"]), float(hd["t-b resol"])
    px = float(hd["n-s resol"])
    offs = [(dx * px, dy * px) for dy in range(-half, half + 1) for dx in range(-half, half + 1)]
    with tempfile.TemporaryDirectory(prefix="geovision-r3what-") as td:
        pts = Path(td) / "pts.txt"
        with open(pts, "w") as fh:
            for x, y in points:
                for dx, dy in offs:
                    for k in range(depths):
                        fh.write(f"{x + dx:.4f}|{y + dy:.4f}|{bottom + (k + 0.5) * tb}\n")
        out = Path(td) / "values.txt"
        run(
            gm,
            f"v.in.ascii -z input={pts} output=gv_pts z=3 --quiet\n"
            f"r3.what input={gm.full} points=gv_pts output={out} separator=comma null_value=nan --quiet",
        )
        vals = np.array([float(ln.rsplit(",", 1)[-1]) for ln in out.read_text().splitlines() if ln.strip()])
    vals = vals.reshape(len(points), len(offs), depths)
    with np.errstate(invalid="ignore"):
        spec_ = np.nanmean(vals, axis=1)
    meta = hyper_meta(gm)
    if meta.get("scale_factor") and float(meta["scale_factor"]) > 1:
        spec_ = spec_ / float(meta["scale_factor"])
    wl = np.array(meta["wavelength"], float) if meta.get("wavelength") else np.arange(1, depths + 1, dtype=float)
    return wl, spec_
