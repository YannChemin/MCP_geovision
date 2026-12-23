"""Hyperspectral cubes with HyperSIGMA, through hscl.

hscl is a separate package (sources:
https://github.com/YannChemin/hypersigma_opencl): a C + OpenCL port of the
WHU-Sigma HyperSIGMA foundation model (spatial and spectral ViT encoders,
denoising graphs, k-means clustering, linear probe), installed by the user
before geovision uses it. geovision only finds it, hands it the cube (a file
or a ``grass:`` 3D raster, which hscl reads natively) and reads its products;
it never installs hscl or fetches its weights (``hscl fetch`` does, once, at
the user's request), and there is no PyTorch fallback. hscl reports its own
progress to MetaMonitor (https://github.com/YannChemin/MetaMonitor).

The encoders take 100 bands (a Gaussian-resampled grid over the cube's own
wavelengths) and the gaussian denoising graph takes 191: a cube with another
band count needs a ``bands`` spec (``window:<a>-<b>`` nm, ``select:<n>``,
``hyperion``; a 408-band HySpex drone cube uses ``window:400-1390`` for the
encoders and ``select:191`` for denoising). The probe's label raster must
have the same pixel dimensions as the (windowed) cube: labels are read
pixel-for-pixel, with no resampling and no georeferencing alignment.

``hyper_features`` (features + clusters) runs as a background job
(``launch_features`` / ``run_job`` / ``status_job``, as in ``sam3.py``);
``probe`` and ``denoise`` run in the foreground.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from shutil import which

from .util import CACHE_DIR

ENABLE = (
    "install the hscl package (sources: https://github.com/YannChemin/hypersigma_opencl), "
    "then fetch the checkpoints once with 'hscl fetch' (weights go to ~/models/hypersigma)"
)
# The weights each command needs (keys of `hscl info --json`'s "weights").
NEEDS = {"features": ("spat", "spec"), "cluster": ("spat", "spec"), "probe": ("spat", "spec")}
DENOISE_MODELS = ("denoise-gaussian", "denoise-complex")


def exe() -> str | None:
    """The hscl command: GEOVISION_HSCL, else hscl on PATH."""
    return os.environ.get("GEOVISION_HSCL") or which("hscl")


@lru_cache(maxsize=4)
def _info(command: str) -> dict:
    r = subprocess.run([command, "info", "--json"], capture_output=True, text=True, timeout=120, check=False)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip() or f"hscl info: exit {r.returncode}")
    return json.loads(r.stdout)


def status() -> dict:
    e = exe()
    out = {"ready": False, "command": e, "weights": {}, "device": None, "enable": ENABLE}
    if not e:
        return out
    try:
        info = _info(e)
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {**out, "error": str(exc)}
    weights = info.get("weights", {})
    out["weights"] = weights
    out["device"] = info.get("device")
    out["version"] = info.get("version")
    out["models_dir"] = info.get("models_dir")
    out["ready"] = bool(e and all(weights.get(k) == "present" for k in NEEDS["features"]))
    return out


def _missing(st: dict, needs: tuple[str, ...]) -> dict | None:
    """The unavailable answer when hscl or the weights a command needs are missing."""
    if not st["command"]:
        return {"status": "unavailable", "reason": "hscl not found", "enable": st["enable"]}
    miss = [k for k in needs if st["weights"].get(k) != "present"]
    if miss:
        return {
            "status": "unavailable",
            "reason": "hscl weights missing: " + ", ".join(miss),
            "enable": f"run 'hscl fetch' once (weights go to {st.get('models_dir') or '~/models/hypersigma'})",
        }
    return None


def _parse_doc(stdout: str) -> dict:
    """The --json document of a pipeline command.

    hscl 0.1.0 printed the product paths before the JSON document; the
    document itself is one line, so the first line starting with "{" is
    it in every version.
    """
    try:
        return json.loads(stdout)
    except ValueError:
        for ln in stdout.splitlines():
            if ln.startswith("{"):
                return json.loads(ln)
        raise


def _run(cmd: list[str], timeout: int) -> dict:
    """hscl with --json: one JSON document on stdout, or the last error line."""
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip().splitlines()
        raise RuntimeError(msg[-1] if msg else f"hscl: exit {r.returncode}")
    return _parse_doc(r.stdout)


def _cube_args(cube: str) -> tuple[list[str], Path | None]:
    """(hscl's cube arguments, the cube as a Path when it is a file).

    A ``grass:`` 3D raster is read natively by hscl (no export); a file is
    checked to exist.
    """
    from . import grass_io

    if grass_io.is_grass(cube):
        gm = grass_io.parse(cube)
        if gm.kind != "raster_3d":
            raise ValueError(f"<{cube}>: HyperSIGMA needs a 3D raster (this is {gm.kind})")
        return (
            [
                "--grass-map",
                gm.full,
                "--grass-location",
                str(gm.project),
                "--grass-gisdbase",
                str(gm.project.parent),
            ],
            None,
        )
    from .util import resolve_path

    return [str(resolve_path(cube))], Path(cube)


def _win_args(window: list[int] | None) -> list[str]:
    if not window:
        return []
    if len(window) != 4 or min(window[2], window[3]) <= 0:
        raise ValueError(f"window must be [x0, y0, w, h] with w, h > 0 (got {window})")
    return ["--win", *(str(int(v)) for v in window)]


def _stem(p: Path) -> str:
    """hscl's stem rule: the base name up to the last dot."""
    s = p.name
    dot = s.rfind(".")
    return s[:dot] if dot > 0 else s


def _prod_base(work: Path, cube_path: Path | None) -> Path:
    """Where hscl writes the products: <work>/<cube stem> for a file cube, <work>/prod for a grass one."""
    return work / (_stem(cube_path) if cube_path else "prod")


def _outdir_arg(work: Path, cube_path: Path | None) -> str:
    """The OUTDIR positional: the work directory for a file cube (hscl writes
    <OUTDIR>/<stem><suffix>), a stem prefix for a grass cube (hscl writes
    <prefix><suffix>)."""
    return str(work) if cube_path else str(work / "prod")


def _products(work: Path, cube_path: Path | None, suffixes: tuple[str, ...]) -> list[str]:
    base = _prod_base(work, cube_path)
    return [str(base) + s for s in suffixes if Path(str(base) + s).exists()]


def _fingerprint(spec: str) -> str:
    """spec + size/mtime for a file; the mapset and header stat for a grass map."""
    from . import grass_io

    if grass_io.is_grass(spec):
        gm = grass_io.parse(spec)
        st = gm.header.stat()
        return f"{gm.mapset_dir}|{gm.name}|{gm.kind}|{st.st_mtime_ns}|{st.st_size}"
    p = Path(spec).expanduser()
    st = p.stat()
    return f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"


def _work(cube: str, params: dict, labels: str | None = None) -> Path:
    key = json.dumps([_fingerprint(cube), params, _fingerprint(labels) if labels else None], sort_keys=True)
    return CACHE_DIR / "hypersigma" / hashlib.sha1(key.encode()).hexdigest()[:16]


def features(
    cube: str, bands: str | None = None, window: list[int] | None = None, pca: int | None = None, timeout: int = 7200
) -> dict:
    """HyperSIGMA features of a cube: per-tile tokens, the fused embeddings and
    the dense map (optionally its PCA), cached per cube and parameters."""
    st = status()
    bad = _missing(st, NEEDS["features"])
    if bad:
        return bad
    try:
        cube_args, cube_path = _cube_args(cube)
        work = _work(cube, {"cmd": "features", "bands": bands, "window": window, "pca": pca})
        summary = work / "features.json"
        if summary.is_file():
            doc = json.loads(summary.read_text())
            doc["cached"] = True
            return {"status": "ok", **doc}
        work.mkdir(parents=True, exist_ok=True)
        cmd = [st["command"], "features", *cube_args]
        if bands:
            cmd += ["--bands", bands]
        cmd += _win_args(window)
        if pca:
            cmd += ["--pca", str(pca)]
        cmd += ["--quiet", "--json", _outdir_arg(work, cube_path)]
        doc = _run(cmd, timeout)
        summary.write_text(json.dumps(doc))
        return {"status": "ok", "cached": False, **doc}
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def cluster(cube: str, k: int = 8, bands: str | None = None, window: list[int] | None = None, timeout: int = 7200) -> dict:
    """k-means clusters of the fused per-tile features, stamped as a pixel map
    (hscl runs the encoders itself), cached per cube and parameters."""
    st = status()
    bad = _missing(st, NEEDS["cluster"])
    if bad:
        return bad
    if not 2 <= k <= 64:
        return {"status": "error", "error": f"k must be 2 to 64 (got {k})"}
    try:
        cube_args, cube_path = _cube_args(cube)
        work = _work(cube, {"cmd": "cluster", "k": k, "bands": bands, "window": window})
        summary = work / "cluster.json"
        if summary.is_file():
            doc = json.loads(summary.read_text())
            doc["cached"] = True
            return {"status": "ok", **doc}
        work.mkdir(parents=True, exist_ok=True)
        cmd = [st["command"], "cluster", *cube_args, "--k", str(k)]
        if bands:
            cmd += ["--bands", bands]
        cmd += _win_args(window)
        cmd += ["--quiet", "--json", _outdir_arg(work, cube_path)]
        doc = _run(cmd, timeout)
        doc["products"] = _products(work, cube_path, (".labels.npy", ".cluster_map.tif"))
        summary.write_text(json.dumps(doc))
        return {"status": "ok", "cached": False, **doc}
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def features_clusters(
    cube: str,
    k: int = 8,
    bands: str | None = None,
    window: list[int] | None = None,
    pca: int | None = None,
    timeout: int = 7200,
) -> dict:
    """Features and clusters of a cube in one answer (the background job's body)."""
    t0 = time.monotonic()
    f = features(cube, bands=bands, window=window, pca=pca, timeout=timeout)
    if f.get("status") != "ok":
        return f
    c = cluster(cube, k=k, bands=bands, window=window, timeout=timeout)
    if c.get("status") != "ok":
        return c
    dense = next((p for p in f.get("products", []) if p.endswith(".dense.tif")), None)
    cmap = next((p for p in c.get("products", []) if p.endswith(".cluster_map.tif")), None)
    return {
        "status": "ok",
        "cube": cube,
        "device": f.get("device"),
        "size_px": [f.get("width"), f.get("height")],
        "tiles": f.get("ntiles"),
        "bands": f.get("bands"),
        "dense_map": dense,
        "pca_k": f.get("pca_k"),
        "clusters": {
            "k": c.get("k"),
            "counts": c.get("counts"),
            "map": cmap,
            "labels": next((p for p in c.get("products", []) if p.endswith(".labels.npy")), None),
        },
        "seconds": round(time.monotonic() - t0, 2),
        "cached": bool(f.get("cached") and c.get("cached")),
        "note": "HyperSIGMA (hscl, OpenCL): the dense map holds the fused 768-d feature per pixel "
        "(--pca K projects it); the cluster map stamps each tile's k-means class onto the pixel grid.",
    }


def _world_window(cube: str, cube_path: Path | None, window: list[int] | None) -> tuple[float, float, float, float] | None:
    """The cube's windowed extent (west, north, east, south) when its grid is
    known: a grass header or a north-up GDAL file. None for an .npy or an
    ungeoreferenced file."""
    if not window:
        return None
    x0, y0, w, h = (int(v) for v in window)
    from . import grass_io

    if grass_io.is_grass(cube):
        hd = grass_io.header(grass_io.parse(cube))
        n, wst = float(hd["north"]), float(hd["west"])
        r_ew, r_ns = float(hd["e-w resol"]), float(hd["n-s resol"])
        return wst + x0 * r_ew, n - y0 * r_ns, wst + (x0 + w) * r_ew, n - (y0 + h) * r_ns
    if cube_path and cube_path.suffix.lower() not in (".npy",):
        from osgeo import gdal

        gdal.UseExceptions()
        try:
            ds = gdal.Open(str(cube_path))
        except RuntimeError:
            return None
        gt = ds.GetGeoTransform(can_return_null=True)
        if not gt or gt[1] <= 0 or gt[5] >= 0:
            return None
        return gt[0] + x0 * gt[1], gt[3] + y0 * gt[5], gt[0] + (x0 + w) * gt[1], gt[3] + (y0 + h) * gt[5]
    return None


def _labels_file(labels: str, window: list[int] | None, work: Path, world: tuple[float, float, float, float] | None) -> Path:
    """The probe's label raster as a file: a grass: 2D map is exported to
    GeoTIFF, and any labels are cropped to the cube's window. The crop goes
    through the world extent when both grids are known (the labels may cover
    only part of the cube, as a reference classification often does), else through the window
    pixels (the labels then share the cube's grid); hscl reads them
    pixel-for-pixel against the windowed cube."""
    import math

    from osgeo import gdal

    from . import grass_io

    if grass_io.is_grass(labels):
        gm = grass_io.parse(labels)
        if gm.kind != "raster":
            raise ValueError(f"<{labels}>: the probe's labels must be a 2D raster (this is {gm.kind})")
        out = work / "labels.tif"
        if not out.is_file():
            grass_io.run(gm, f'r.out.gdal input="{gm.name}" output="{out}" format=GTiff createopt="COMPRESS=DEFLATE"')
        src = out
    else:
        src = Path(labels).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"labels: no such file: {src}")
    if window:
        x0, y0, w, h = (int(v) for v in window)
        if world:
            gdal.UseExceptions()
            ds = gdal.Open(str(src))
            gt = ds.GetGeoTransform(can_return_null=True)
            ds = None
            if not gt or gt[1] <= 0 or gt[5] >= 0:
                raise ValueError("the label raster has no north-up georeferencing to align it with the cube's window")
            lw, ln, le, ls = world
            # 1e-6 px of slack: the two grids' resolutions differ in their
            # last digits (0.029999999999938628 vs 0.03 on a drone cube), which
            # drifts the world coordinates by ~1e-8 px over the map.
            cx0 = math.floor((lw - gt[0]) / gt[1] + 1e-6)
            cy0 = math.floor((gt[3] - ln) / -gt[5] + 1e-6)
            cx1 = math.ceil((le - gt[0]) / gt[1] - 1e-6)
            cy1 = math.ceil((gt[3] - ls) / -gt[5] - 1e-6)
            if (cx1 - cx0, cy1 - cy0) != (w, h):
                raise ValueError(
                    f"the label raster's grid does not match the cube's window: it covers {cx1 - cx0}x{cy1 - cy0} px "
                    f"of it, {w}x{h} are needed (labels are read pixel-for-pixel)"
                )
            x0, y0 = cx0, cy0
        out = work / "labels_win.tif"
        if not out.is_file():
            gdal.UseExceptions()
            gdal.Translate(str(out), str(src), srcWin=[x0, y0, w, h])
        src = out
    return src


def _dims(gdal_ds) -> tuple[int, int] | None:
    return (gdal_ds.RasterXSize, gdal_ds.RasterYSize) if gdal_ds is not None else None


def _cube_dims(cube: str, cube_path: Path | None, window: list[int] | None) -> tuple[int, int] | None:
    """(cols, rows) of the (windowed) cube when cheaply known: the window, a
    grass header or a GDAL-readable file; None for anything else (an .npy)."""
    if window:
        return int(window[2]), int(window[3])
    from . import grass_io

    if grass_io.is_grass(cube):
        hd = grass_io.header(grass_io.parse(cube))
        return int(hd["nofcols"]), int(hd["nofrows"])
    if cube_path and cube_path.suffix.lower() not in (".npy",):
        from osgeo import gdal

        gdal.UseExceptions()
        try:
            return _dims(gdal.Open(str(cube_path)))
        except RuntimeError:
            return None
    return None


def probe(
    cube: str,
    labels: str,
    method: str = "ridge",
    k: int | None = None,
    weighted: bool = False,
    bands: str | None = None,
    window: list[int] | None = None,
    timeout: int = 3600,
) -> dict:
    """Fit a linear probe on HyperSIGMA features against a label raster: the
    overall and per-class agreement, the prediction map and per-tile
    predictions, cached per cube, labels and parameters."""
    st = status()
    bad = _missing(st, NEEDS["probe"])
    if bad:
        return bad
    if method not in ("ridge", "logistic", "knn"):
        return {"status": "error", "error": f"method must be ridge, logistic or knn (got {method})"}
    try:
        cube_args, cube_path = _cube_args(cube)
        work = _work(
            cube, {"cmd": "probe", "method": method, "k": k, "weighted": weighted, "bands": bands, "window": window}, labels
        )
        summary = work / "probe.json"
        if summary.is_file():
            doc = json.loads(summary.read_text())
            doc["cached"] = True
            return {"status": "ok", **doc}
        work.mkdir(parents=True, exist_ok=True)
        world = _world_window(cube, cube_path, window)
        lab = _labels_file(labels, window, work, world)
        want = _cube_dims(cube, cube_path, window)
        if want:
            from osgeo import gdal

            gdal.UseExceptions()
            got = _dims(gdal.Open(str(lab)))
            if got and got != want:
                return {
                    "status": "error",
                    "error": f"the label raster is {got[0]}x{got[1]} px, the (windowed) cube is {want[0]}x{want[1]} px: "
                    "labels are read pixel-for-pixel, so crop or resample them onto the cube's grid",
                }
        cmd = [st["command"], "probe", *cube_args, "--labels", str(lab), "--method", method]
        if k:
            cmd += ["--k", str(k)]
        if weighted:
            cmd += ["--weighted"]
        if bands:
            cmd += ["--bands", bands]
        cmd += _win_args(window)
        cmd += ["--quiet", "--json", _outdir_arg(work, cube_path)]
        doc = _run(cmd, timeout)
        if "per_class" not in doc:
            doc["note"] = (
                "This hscl gives no per-class agreement (the 0.1.0 packages built before 20 Dec 2026): "
                "rebuild and reinstall the hscl packages from the current hypersigma_opencl tree."
            )
        doc["products"] = _products(work, cube_path, (".probe_labels.npy", ".probe_map.tif"))
        summary.write_text(json.dumps(doc))
        return {"status": "ok", "cached": False, **doc}
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def denoise(
    cube: str,
    out: str | None = None,
    model: str = "denoise-gaussian",
    bands: str | None = None,
    window: list[int] | None = None,
    timeout: int = 7200,
) -> dict:
    """Denoise a cube with one of HyperSIGMA's denoising graphs; the result is
    a GeoTIFF (or .npy), cached per cube and parameters unless ``out`` is given."""
    st = status()
    if model not in DENOISE_MODELS:
        return {"status": "error", "error": f"model must be one of {', '.join(DENOISE_MODELS)} (got {model})"}
    bad = _missing(st, (model,))
    if bad:
        return bad
    try:
        cube_args, _ = _cube_args(cube)  # Denoising writes one file, not a product set.
        params = {"cmd": "denoise", "model": model, "bands": bands, "window": window, "out": out}
        work = _work(cube, params)
        summary = work / "denoise.json"
        dest = Path(out).expanduser() if out else work / "denoised.tif"
        if summary.is_file() and dest.exists():
            doc = json.loads(summary.read_text())
            doc["cached"] = True
            return {"status": "ok", **doc}
        work.mkdir(parents=True, exist_ok=True)
        if out:
            dest.parent.mkdir(parents=True, exist_ok=True)
        cmd = [st["command"], "denoise", *cube_args, "--model", model]
        if bands:
            cmd += ["--bands", bands]
        cmd += _win_args(window)
        cmd += ["--quiet", "--json", str(dest)]
        doc = _run(cmd, timeout)
        res = {
            "out": doc.get("out", str(dest)),
            "size_px": [doc.get("width"), doc.get("height")],
            "bands": doc.get("bands"),
            "approximate": doc.get("approximate"),
            "device": doc.get("device"),
            "seconds": doc.get("elapsed_s"),
            "note": "HyperSIGMA denoising graph (hscl, OpenCL); the cube is min-max scaled per band "
            "and the graph undoes the mapping, so the output is on the input's scale.",
        }
        summary.write_text(json.dumps(res))
        return {"status": "ok", "cached": False, **res}
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def root() -> Path:
    d = CACHE_DIR / "hypersigma"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _job_id(cube: str, k: int, bands: str | None, pca: int | None, window: list[int] | None) -> str:
    return hashlib.sha1(json.dumps([cube, k, bands, pca, window]).encode()).hexdigest()[:12]


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _write_status(d: Path, s: dict) -> None:
    tmp = d / ".status.json"
    tmp.write_text(json.dumps(s, indent=1))
    os.replace(tmp, d / "status.json")


def status_job(job: str) -> dict:
    d = root() / "jobs" / job
    f = d / "status.json"
    if not f.exists():
        return {"job": job, "state": "unknown", "reason": "No such HyperSIGMA job."}
    s = json.loads(f.read_text())
    if s["state"] in ("queued", "running") and not _alive(s.get("pid")):
        s["state"] = "failed"
        s["reason"] = s.get("reason") or "The worker died."
    return s


def launch_features(
    cube: str, k: int = 8, bands: str | None = None, pca: int | None = None, window: list[int] | None = None
) -> dict:
    """Start (or find) the background features + clusters job for a cube."""
    st = status()
    bad = _missing(st, NEEDS["features"])
    if bad:
        return bad
    job = _job_id(cube, k, bands, pca, window)
    d = root() / "jobs" / job
    if (d / "status.json").exists():
        s = status_job(job)
        if s["state"] in ("queued", "running", "done"):
            return {**s, "how": f"hyper_features(job='{job}')"}
    d.mkdir(parents=True, exist_ok=True)
    spec = {"cube": cube, "k": k, "bands": bands, "pca": pca, "window": window}
    (d / "job.json").write_text(json.dumps(spec, indent=1))
    _write_status(d, {"job": job, "state": "queued", "pid": None})
    log = open(d / "worker.log", "w")  # noqa: SIM115  # Handed to the detached worker.
    p = subprocess.Popen(
        [sys.executable, "-m", "geovision.hypersigma", str(d)],
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    _write_status(d, {"job": job, "state": "queued", "pid": p.pid})
    return {
        "job": job,
        "state": "queued",
        "how": f"hyper_features(job='{job}') for the clusters and the dense map.",
        "note": "hscl reports its own progress to MetaMonitor while the job runs.",
    }


def run_job(d: Path) -> dict:
    """Worker body: features + clusters, cached like a foreground run."""
    spec = json.loads((d / "job.json").read_text())
    base = {"job": d.name, "pid": os.getpid(), "cube": spec["cube"], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    _write_status(d, {**base, "state": "running"})
    try:
        doc = features_clusters(spec["cube"], k=spec["k"], bands=spec["bands"], window=spec["window"], pca=spec["pca"])
        if doc.get("status") != "ok":
            _write_status(d, {**base, "state": "failed", "reason": doc.get("error", "hscl failed")})
            return doc
        _write_status(d, {**base, "state": "done", "result": doc})
        return doc
    except Exception as exc:
        _write_status(d, {**base, "state": "failed", "reason": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    run_job(Path(sys.argv[1]))
