"""Target detection and anomaly detection in a hyperspectral cube.

Given target spectra (library records, such as a site library measured on
known objects, or spectra read from the cube at given points), score every
pixel against the scene background:

- ``ace``: adaptive coherence estimator, the squared cosine between pixel and
  target after whitening by the background covariance (0-1; robust to
  illumination, the usual first choice);
- ``mf``: matched filter, the target abundance estimate (about 1 on a pure
  target pixel, 0 on background, fractions on mixed pixels);
- ``cem``: constrained energy minimisation, the matched filter on the
  uncentred correlation matrix;
- ``rx``: Reed-Xiaoli anomaly detector, the Mahalanobis distance of each
  pixel to the background, for objects without a reference spectrum.

References: Manolakis and Shaw, IEEE Signal Processing Magazine 19 (2002);
Reed and Yu, IEEE Trans. ASSP 38 (1990).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .util import CACHE_DIR

METHODS = ("ace", "mf", "cem", "rx")
MAX_VOXELS = 700_000_000


def _load(path: Path):
    """Cube as (rows, cols, bands) float32 reflectance, wavelengths, valid mask, dataset."""
    from osgeo import gdal

    from .raster import band_wavelengths, open_raster

    ds = open_raster(path)
    b, h, w = ds.RasterCount, ds.RasterYSize, ds.RasterXSize
    if b < 10:
        raise ValueError(f"<{path}> has {b} bands: target detection needs a hyperspectral cube.")
    if b * h * w > MAX_VOXELS:
        raise ValueError(
            f"{w} x {h} x {b} voxels exceed {MAX_VOXELS:.0e}: give a window or a coarser resolution "
            "(grass_map export, or gdal_translate -srcwin)."
        )
    wl = np.array([np.nan if x is None else x for x in band_wavelengths(ds, path)], float)
    if not np.isfinite(wl).all():
        raise ValueError(f"<{path}> lacks wavelengths for some bands: cannot resample library spectra.")
    cube = np.empty((h, w, b), np.float32)
    nodata = np.zeros((h, w), bool)
    for k in range(b):
        band = ds.GetRasterBand(k + 1)
        a = band.ReadAsArray().astype(np.float32)
        nd = band.GetNoDataValue()
        bad = ~np.isfinite(a)
        if nd is not None:
            bad |= a == np.float32(nd)
        nodata |= bad
        cube[:, :, k] = a
    try:
        rsf = float((ds.GetMetadata("ENVI") or {}).get("reflectance_scale_factor") or 0)
    except ValueError:
        rsf = 0.0
    if rsf > 1:
        cube /= rsf
    gdal.ErrorReset()
    return cube, wl, ~nodata, ds


def _target_matrix(wl: np.ndarray, records: list[dict]) -> np.ndarray:
    rows = []
    for r in records:
        lw, lv = np.asarray(r["wavelengths"], float), np.asarray(r["values"], float)
        o = np.argsort(lw)
        lw, lv = lw[o], lv[o]
        ok = np.isfinite(lv)
        if lw[ok].min() > wl.min() + 50 or lw[ok].max() < wl.max() - 50:
            raise ValueError(
                f"Record {r['source']}:{r['record_id']} covers {lw[ok].min():.0f}-{lw[ok].max():.0f} nm, "
                f"not the cube's {wl.min():.0f}-{wl.max():.0f} nm."
            )
        v = np.interp(wl, lw[ok], lv[ok])
        if np.nanmax(v) > 2:  # Percent or scaled integers.
            v = v / (100 if np.nanmax(v) <= 100 else 10000)
        rows.append(v)
    return np.array(rows, np.float64)


def _blobs(score: np.ndarray, thr: float, ds, px_m: float, top: int = 15) -> list[dict]:
    from scipy import ndimage

    from .raster import pixel_to_lonlat

    lab, n = ndimage.label(score >= thr)
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    peak = ndimage.maximum(score, lab, idx)
    size = ndimage.sum(np.ones_like(score), lab, idx)
    com = ndimage.center_of_mass(score, lab, idx)
    gt = ds.GetGeoTransform()
    out = []
    for i in np.argsort(-np.asarray(peak))[:top]:
        r, c = com[i]
        ll = pixel_to_lonlat(ds, c + 0.5, r + 0.5)
        out.append(
            {
                "peak": round(float(peak[i]), 3),
                "pixels": int(size[i]),
                "area_m2": round(float(size[i]) * px_m * px_m, 3),
                "x": round(gt[0] + (c + 0.5) * gt[1], 2),
                "y": round(gt[3] + (r + 0.5) * gt[5], 2),
                "lon": None if ll is None else round(ll[0], 7),
                "lat": None if ll is None else round(ll[1], 7),
            }
        )
    return out


def detect(
    path: Path,
    targets: list[str] | None = None,
    sources: list[str] | None = None,
    target_points: list[tuple[float, float]] | None = None,
    target_spectra: dict[str, list[float]] | None = None,
    method: str = "ace",
    threshold: float | None = None,
    sample: int = 200_000,
    shrinkage: float = 1e-4,
    write: bool = True,
) -> dict:
    """Score a cube against target spectra (or for anomalies with ``method='rx'``).

    ``targets`` are library record ids or patterns (``speclib.get_records``);
    ``target_points`` are (lon, lat) pixels of the cube itself, averaged over
    3 x 3 pixels, for a target seen in the image but absent from the libraries.
    ``target_spectra`` maps names to spectra on the cube's own bands, in
    reflectance (for example the mean over one object's pixels).
    """
    from .raster import pixel_size_m

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}.")
    if method != "rx" and not (targets or target_points or target_spectra):
        raise ValueError("Give targets (library record ids), target_points or target_spectra, or use method='rx'.")
    cube, wl, valid, ds = _load(path)
    h, w, _ = cube.shape
    prep = _prepare(cube, wl, valid, ds, path, targets, sources, target_points, target_spectra, method, sample, shrinkage)
    cube = cube[:, :, prep["keep"]]
    valid = np.isfinite(cube).all(axis=2) & prep["data"]
    k = prep["k"]
    score = np.full((k, h, w), np.nan, np.float32)
    flat = cube.reshape(-1, cube.shape[2])
    vflat = valid.ravel()
    step = max(1, 4_000_000 // cube.shape[2])
    for i0 in range(0, flat.shape[0], step):
        sel = np.flatnonzero(vflat[i0 : i0 + step]) + i0
        if not sel.size:
            continue
        r, c = np.divmod(sel, w)
        score[:, r, c] = _score_rows(flat[sel], prep)
    part = np.flatnonzero((prep["data"] & ~valid).ravel())
    n_part = 0
    if part.size:
        sc, done = _score_partial(flat[part], prep)
        r, c = np.divmod(part[done], w)
        score[:, r, c] = sc[:, done]
        n_part = int(done.sum())
    px_m = pixel_size_m(ds) or abs(ds.GetGeoTransform()[1])
    info = {"size": [w, h], "complete_spectra": int(valid.sum()), "partial_spectra_scored": n_part}
    return _finish(score, prep, method, threshold, ds, px_m, info, f"{Path(path).stem}", str(path) if write else None)


def _prepare(cube, wl, valid, ds, path, targets, sources, target_points, target_spectra, method, sample, shrinkage) -> dict:
    """Bands kept, background mean and covariance, and target vectors, from one cube in memory."""
    from .raster import lonlat_to_pixel

    h, w, b = cube.shape
    # Bands missing in more than 2 % of the data pixels (saturation, caps) are left out.
    data = valid | (np.isfinite(cube).sum(axis=2) > b // 2)
    miss = np.array([(~np.isfinite(cube[:, :, k]) & data).sum() for k in range(b)]) / max(1, data.sum())
    keep = miss <= 0.02
    ck = cube[:, :, keep]
    ok = np.isfinite(ck).all(axis=2) & data
    if ok.sum() < 100:
        raise ValueError(f"Only {int(ok.sum())} complete spectra in <{path}>.")
    rng = np.random.default_rng(0)
    pix = np.flatnonzero(ok.ravel())
    bg = ck.reshape(-1, ck.shape[2])[rng.choice(pix, min(sample, pix.size), replace=False)].astype(np.float64)
    mu = bg.mean(axis=0)
    cov = np.cov(bg, rowvar=False)
    cov += shrinkage * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    names: list[str] = []
    s = np.zeros((0, ck.shape[2]))
    if method != "rx":
        if targets:
            from .speclib import get_records

            recs = get_records(targets, sources)
            s = _target_matrix(wl, recs)[:, keep]
            names = [f"{r['source']}:{r['record_id']}" for r in recs]
        for lon, lat in target_points or []:
            px = lonlat_to_pixel(ds, lon, lat)
            if px is None or not (0 <= px[0] < w and 0 <= px[1] < h):
                raise ValueError(f"Point {lon}, {lat} lies outside <{path}>.")
            c, r = int(px[0]), int(px[1])
            win = ck[max(0, r - 1) : r + 2, max(0, c - 1) : c + 2].reshape(-1, ck.shape[2])
            win = win[np.isfinite(win).all(axis=1)]
            if not len(win):
                raise ValueError(f"No complete spectrum at {lon}, {lat}.")
            s = np.vstack([s, win.mean(axis=0)])
            names.append(f"point {lon:.7f}, {lat:.7f}")
        for name, spec in (target_spectra or {}).items():
            v = np.asarray(spec, float)
            if v.shape != keep.shape:
                raise ValueError(f"Target spectrum {name!r} has {v.size} values; the cube has {keep.size} bands.")
            if not np.isfinite(v[keep]).all():
                raise ValueError(f"Target spectrum {name!r} has gaps in the bands kept.")
            s = np.vstack([s, v[keep]])
            names.append(name)
    corr = None
    if method == "cem":
        corr = bg.T @ bg / len(bg)
        corr += shrinkage * np.trace(corr) / corr.shape[0] * np.eye(corr.shape[0])
        inv = np.linalg.inv(corr)
        d = s
    else:
        inv = np.linalg.inv(cov)
        d = s - mu
    rx = method == "rx"
    wt = None if rx else inv @ d.T  # (bands, k)
    return {
        "method": method,
        "C": corr if method == "cem" else cov,
        "d": None if rx else d,
        "mu64": mu,
        "keep": keep,
        "data": data,
        "mu": mu.astype(np.float32),
        "inv": inv.astype(np.float32),
        "wt": None if rx else wt.astype(np.float32),
        "norm": None if rx else np.einsum("kb,bk->k", d, wt),
        "names": names if not rx else ["rx"],
        "k": 1 if rx else len(names),
        "background": {"sample": len(bg), "shrinkage": shrinkage},
        "bands_used": int(keep.sum()),
        "bands_dropped": int((~keep).sum()),
    }


def _score_rows(x: np.ndarray, prep: dict) -> np.ndarray:
    """Scores (k, n) of complete spectra x (n, kept bands), in reflectance."""
    method = prep["method"]
    x = x.astype(np.float32)
    if method != "cem":
        x = x - prep["mu"]
    if method == "rx":
        return np.sqrt(np.einsum("nb,nb->n", x @ prep["inv"], x))[None, :]
    proj = x @ prep["wt"]  # (n, k)
    if method == "ace":
        xx = np.einsum("nb,nb->n", x @ prep["inv"], x)
        return (proj * proj / (prep["norm"][None, :] * xx[:, None])).T
    return (proj / prep["norm"][None, :]).T


MIN_BAND_SHARE = 0.5  # A partial spectrum is scored on its bands if it keeps half of them.
MAX_PATTERNS = 20_000  # Patterns of missing bands scored (one matrix inverse each).


def _score_partial(x: np.ndarray, prep: dict) -> tuple[np.ndarray, np.ndarray]:
    """Scores of spectra with missing bands (saturated or capped), on the bands each one has.

    The background restricted to a subset of bands is the sub-block of its mean
    and covariance (exact for a Gaussian background), so ACE, MF, CEM and RX
    are computed in that subspace. Pixels are grouped by their pattern of
    missing bands, with one matrix inverse per pattern. Returns (scores (k, n),
    scored mask (n,)); spectra with fewer than MIN_BAND_SHARE of the bands, or
    beyond MAX_PATTERNS patterns, stay unscored.
    """
    method, C, d, mu = prep["method"], prep["C"], prep["d"], prep["mu64"]
    k = prep["k"]
    fin = np.isfinite(x)
    out = np.full((k, len(x)), np.nan, np.float32)
    ok = fin.sum(axis=1) >= MIN_BAND_SHARE * x.shape[1]
    if not ok.any():
        return out, ok
    idx = np.flatnonzero(ok)
    pats, inv_of = np.unique(np.packbits(fin[idx], axis=1), axis=0, return_inverse=True)
    counts = np.bincount(inv_of.ravel(), minlength=len(pats))
    order = np.argsort(-counts)[:MAX_PATTERNS]
    for p in order:
        rows = idx[inv_of.ravel() == p]
        b = fin[rows[0]]
        Cb = C[np.ix_(b, b)]
        try:
            inv = np.linalg.inv(Cb)
        except np.linalg.LinAlgError:
            continue
        xs = x[np.ix_(rows, np.flatnonzero(b))].astype(np.float64)
        if method != "cem":
            xs = xs - mu[b]
        if method == "rx":
            out[:, rows] = np.sqrt(np.einsum("nb,nb->n", xs @ inv, xs))[None, :]
            continue
        db = d[:, b]
        wt = inv @ db.T
        norm = np.einsum("kb,bk->k", db, wt)
        proj = xs @ wt
        if method == "ace":
            xx = np.einsum("nb,nb->n", xs @ inv, xs)
            out[:, rows] = (proj * proj / (norm[None, :] * xx[:, None])).T
        else:
            out[:, rows] = (proj / norm[None, :]).T
    scored = np.zeros(len(x), bool)
    scored[idx[np.isin(inv_of.ravel(), order)]] = True
    return out, scored


def _finish(score, prep, method, threshold, ds, px_m, info, stem, write_key) -> dict:
    """Score raster, thresholds and blobs, from the (k, rows, cols) scores."""
    k, h, w = score.shape
    names = prep["names"]
    res = {
        "status": "ok",
        "method": method,
        "cube": {
            **info,
            "bands_used": prep["bands_used"],
            "bands_dropped": prep["bands_dropped"],
            "pixel_m": round(px_m, 3),
        },
        "background": prep["background"],
        "targets": [],
    }
    if write_key is not None:
        from osgeo import gdal

        d_out = CACHE_DIR / "targets"
        d_out.mkdir(parents=True, exist_ok=True)
        out_tif = d_out / f"{stem}_{method}_{abs(hash((tuple(names), method, write_key))) % 10**10}.tif"
        drv = gdal.GetDriverByName("GTiff")
        o = drv.Create(str(out_tif), w, h, k, gdal.GDT_Float32, ["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER"])
        o.SetGeoTransform(ds.GetGeoTransform())
        o.SetProjection(ds.GetProjection())
        for j in range(k):
            band = o.GetRasterBand(j + 1)
            band.WriteArray(np.nan_to_num(score[j], nan=-9999))
            band.SetNoDataValue(-9999)
            band.SetDescription(names[j])
        o = None
        res["score_raster"] = str(out_tif)
    for j in range(k):
        sj = score[j]
        fin = sj[np.isfinite(sj)]
        q = float(np.quantile(fin, 0.9995))
        if threshold is not None:
            thr = threshold
        elif method == "ace":
            thr = max(0.3, q)
        elif method in ("mf", "cem"):
            thr = max(0.5, q)
        else:
            thr = q
        res["targets"].append(
            {
                "target": names[j] if method != "rx" else "anomaly (RX)",
                "threshold": round(thr, 3),
                "pixels_above": int((fin >= thr).sum()),
                "score_p50_p99_max": [
                    round(float(np.quantile(fin, 0.5)), 3),
                    round(float(np.quantile(fin, 0.99)), 3),
                    round(float(fin.max()), 3),
                ],
                "detections": _blobs(np.nan_to_num(sj, nan=-np.inf), thr, ds, px_m),
            }
        )
    res["guide"] = (
        "ACE is 0-1: above about 0.3-0.5 on a few contiguous pixels is a candidate; the threshold defaults to the "
        "larger of a fixed floor and the 99.95th percentile, so a scene without the target still lists its best "
        "pixels: check peak values and sizes against the expected object size. MF/CEM estimate abundance "
        "(1 = pure target). RX lists what is unusual, not what it is: match its detections with spectral_match. "
        "A library measured in the lab or elsewhere differs from the field object; spectra from the cube itself "
        "(target_points or a site library) detect best."
    )
    return res


MAX_SCORE_BYTES = 3_000_000_000  # Scores kept in memory: targets x rows x cols x 4.


def detect_grass(
    spec: str,
    window: tuple[float, float, float, float] | None = None,
    targets: list[str] | None = None,
    sources: list[str] | None = None,
    target_points: list[tuple[float, float]] | None = None,
    target_spectra: dict[str, list[float]] | None = None,
    method: str = "ace",
    threshold: float | None = None,
    stats_res: float | None = None,
    sample: int = 200_000,
    shrinkage: float = 1e-4,
    write: bool = True,
) -> dict:
    """Detection at the full resolution of a GRASS 3D raster, tile by tile.

    The background statistics come from a nearest-voxel export on a coarser
    grid (``stats_res``, default four times the native cell): every pixel
    there is a real full-resolution spectrum, so the covariance carries the
    full-resolution noise, which a block mean would shrink. The cube is then
    streamed at full resolution in strips of whole tile rows and every voxel
    column is scored with that one background estimate, so no tile edge
    changes the scores and the cube is never held in memory.
    """
    from osgeo import gdal

    from . import grass_io

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}.")
    if method != "rx" and not (targets or target_points or target_spectra):
        raise ValueError("Give targets (library record ids), target_points or target_spectra, or use method='rx'.")
    gm = grass_io.parse(spec) if isinstance(spec, str) else spec
    if gm.kind != "raster_3d":
        raise ValueError(f"<{gm.full}> is not a 3D raster.")
    hd = grass_io.header(gm)
    native = float(hd["n-s resol"])
    grid = grass_io.native_grid(gm, window)
    w0, n0, cols, rows, _ = grid
    stats = grass_io.export(gm, window, stats_res or 4 * native, resample="nearest")
    cube, wl, valid, sds = _load(stats)
    prep = _prepare(cube, wl, valid, sds, stats, targets, sources, target_points, target_spectra, method, sample, shrinkage)
    del cube
    k = prep["k"]
    if k * rows * cols * 4 > MAX_SCORE_BYTES:
        raise ValueError(
            f"{k} score maps of {cols} x {rows} exceed {MAX_SCORE_BYTES / 1e9:.0f} GB: give a smaller window or fewer targets."
        )
    sf = float(grass_io.hyper_meta(gm).get("scale_factor") or 1)
    keep = prep["keep"]
    score = np.full((k, rows, cols), np.nan, np.float32)
    n_ok = n_part = 0
    for r0, blk in grass_io.stream_3d(gm, grid, label=f"{gm.name} {method} at {native} m"):
        x = np.moveaxis(blk[keep], 0, -1).reshape(-1, int(keep.sum()))  # (rows*cols, bands)
        if sf > 1:
            x /= sf
        nfin = np.isfinite(x).sum(axis=1)
        ok = nfin == x.shape[1]
        step = max(1, 4_000_000 // x.shape[1])
        sel_all = np.flatnonzero(ok)
        for i0 in range(0, sel_all.size, step):
            sel = sel_all[i0 : i0 + step]
            r, c = np.divmod(sel, cols)
            score[:, r0 + r, c] = _score_rows(x[sel], prep)
        n_ok += int(ok.sum())
        part = np.flatnonzero((nfin > 0) & ~ok)
        if part.size:
            sc, done = _score_partial(x[part], prep)
            r, c = np.divmod(part[done], cols)
            score[:, r0 + r, c] = sc[:, done]
            n_part += int(done.sum())
    mem = gdal.GetDriverByName("MEM").Create("", cols, rows, 1, gdal.GDT_Byte)
    mem.SetGeoTransform((w0, native, 0, n0, 0, -native))
    mem.SetProjection(grass_io.crs_wkt(gm))
    info = {
        "size": [cols, rows],
        "complete_spectra": n_ok,
        "partial_spectra_scored": n_part,
        "background_from": f"{stats.name} (nearest voxels)",
    }
    key = f"{gm.full}:{gm.project}:{w0},{n0},{cols},{rows}" if write else None
    res = _finish(score, prep, method, threshold, mem, native, info, f"{gm.name}_full", key)
    res["cube"]["streamed_from"] = f"grass:{gm.mapset_dir}/{gm.name}"
    return res
