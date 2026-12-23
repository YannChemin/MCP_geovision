# SPDX-License-Identifier: Unlicense
"""Linear spectral unmixing of a cube: the fraction of each endmember in every pixel.

Where target detection says yes or no, unmixing says how much: a 0.05 m2
sheet in a 0.0144 m2 pixel, or a sheet seen through grass, is a fraction of
the pixel. Each pixel x is modelled as E a, with E the endmember spectra:

- ``fcls``: fully constrained least squares, fractions >= 0 and summing to 1;
- ``ncls``: fractions >= 0 only (shade and brightness absorbed by the sum);
- ``sparse``: fractions >= 0 with an L1 penalty, for a large library of which
  only a few members are present in any pixel.

All three are solved for every pixel at once by ADMM (SUnSAL, Bioucas-Dias and
Figueiredo, WHISPERS 2010), in matrix form. HySUPP (Rasti et al., 2024) is the
reference toolbox. Endmembers come from library records, cube pixels, given
spectra, or are found in the cube by ATGP (Ren and Chang, 2003).
Spectra with missing (saturated) bands are unmixed on the bands they keep.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .util import CACHE_DIR

METHODS = ("fcls", "ncls", "sparse")
MIN_BAND_SHARE = 0.5
MAX_PATTERNS = 5_000


def admm(E: np.ndarray, X: np.ndarray, method: str = "fcls", lam: float = 1e-3, iters: int = 300) -> np.ndarray:
    """Fractions (p, n) of the endmembers E (bands, p) in the spectra X (bands, n).

    SUnSAL: minimise 0.5 ||E a - x||^2 + lam ||a||_1 subject to a >= 0 (and,
    for fcls, sum(a) = 1), split as a = z with z carrying the constraints.
    """
    p = E.shape[1]
    gram = E.T @ E
    mu = 1e-2 * np.trace(gram) / p  # Scale-aware penalty: same behaviour for any units.
    F = np.linalg.inv(gram + mu * np.eye(p))
    asc = method == "fcls"
    one = np.ones((p, 1))
    Fone = F @ one
    s = float((one.T @ Fone).item())
    ETX = E.T @ X
    a = F @ ETX
    if asc:
        a -= Fone @ ((one.T @ a - 1) / s)
    z = np.maximum(a, 0)
    d = np.zeros_like(z)
    thr = (lam if method == "sparse" else 0.0) * np.trace(gram) / p / mu
    for _ in range(iters):
        a = F @ (ETX + mu * (z + d))
        if asc:
            a -= Fone @ ((one.T @ a - 1) / s)
        z = np.maximum(a - d - thr, 0)
        d -= a - z
    if asc:
        # Feasible output: renormalise the non-negative split variable.
        z /= np.maximum(z.sum(axis=0, keepdims=True), 1e-12)
    return z


def atgp(X: np.ndarray, k: int, start: np.ndarray | None = None) -> list[int]:
    """Indices of k pixels of X (n, bands) each farthest from the span of those before.

    ATGP (automatic target generation process): picks the corners of the data
    cloud, used here as background endmembers the user did not give.
    """
    U = start.T if start is not None and len(start) else np.zeros((X.shape[1], 0))
    out: list[int] = []
    for _ in range(k):
        if U.shape[1]:
            P = np.eye(X.shape[1]) - U @ np.linalg.pinv(U)
            r = X @ P.T
        else:
            r = X
        j = int(np.argmax(np.einsum("nb,nb->n", r, r)))
        out.append(j)
        U = np.column_stack([U, X[j]])
    return out


def unmix(
    path: Path,
    endmembers: list[str] | None = None,
    sources: list[str] | None = None,
    endmember_points: list[tuple[float, float]] | None = None,
    endmember_spectra: dict[str, list[float]] | None = None,
    auto_endmembers: int = 0,
    method: str = "fcls",
    sparsity: float = 1e-4,
    iters: int = 300,
    write: bool = True,
) -> dict:
    """Unmix a cube; returns per-endmember fractions summary and a fraction GeoTIFF.

    Water-vapour bands (1340-1460, 1790-1960 nm and beyond 2450 nm) are left
    out: their low signal would otherwise weigh as much as any other band.
    """
    from .composites import ABSORPTION
    from .raster import lonlat_to_pixel, pixel_size_m
    from .target import _load, _target_matrix

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}.")
    cube, wl, valid, ds = _load(path)
    h, w, b = cube.shape
    data = np.isfinite(cube).sum(axis=2) >= MIN_BAND_SHARE * b
    miss = np.array([(~np.isfinite(cube[:, :, i]) & data).sum() for i in range(b)]) / max(1, data.sum())
    keep = (miss <= 0.02) & ~np.array([any(lo <= x <= hi for lo, hi in ABSORPTION) for x in wl])
    names: list[str] = []
    S = np.zeros((0, b))
    if endmembers:
        from .speclib import get_records

        recs = get_records(endmembers, sources)
        S = np.vstack([S, _target_matrix(wl, recs)])
        names += [f"{r['source']}:{r['record_id']}" for r in recs]
    for lon, lat in endmember_points or []:
        px = lonlat_to_pixel(ds, lon, lat)
        if px is None or not (0 <= px[0] < w and 0 <= px[1] < h):
            raise ValueError(f"Point {lon}, {lat} lies outside <{path}>.")
        c, r = int(px[0]), int(px[1])
        win = cube[max(0, r - 1) : r + 2, max(0, c - 1) : c + 2].reshape(-1, b)
        win = win[np.isfinite(win[:, keep]).all(axis=1)]
        if not len(win):
            raise ValueError(f"No complete spectrum at {lon}, {lat}.")
        S = np.vstack([S, win.mean(axis=0)])
        names.append(f"point {lon:.7f}, {lat:.7f}")
    for name, spec in (endmember_spectra or {}).items():
        v = np.asarray(spec, float)
        if v.shape != (b,):
            raise ValueError(f"Endmember {name!r} has {v.size} values; the cube has {b} bands.")
        S = np.vstack([S, v])
        names.append(name)
    if len(S):
        bad = ~np.isfinite(S[:, keep]).all(axis=0)
        keep[np.flatnonzero(keep)[bad]] = False  # Bands a given endmember lacks.
    flat = cube.reshape(-1, b)[:, keep]
    S = S[:, keep]
    complete = np.isfinite(flat).all(axis=1) & data.ravel()
    if auto_endmembers:
        rng = np.random.default_rng(0)
        pix = np.flatnonzero(complete)
        smp = flat[rng.choice(pix, min(20_000, pix.size), replace=False)].astype(np.float64)
        for j in atgp(smp, auto_endmembers, S):
            S = np.vstack([S, smp[j]])
            names.append(f"auto {len(names) + 1}")
    if len(S) < 2:
        raise ValueError("Give at least two endmembers (records, points, spectra or auto_endmembers).")
    E = S.T.astype(np.float64)
    p = E.shape[1]
    frac = np.full((p, h * w), np.nan, np.float32)
    rmse = np.full(h * w, np.nan, np.float32)
    idx = np.flatnonzero(complete)
    step = 200_000
    for i0 in range(0, idx.size, step):
        sel = idx[i0 : i0 + step]
        X = flat[sel].T.astype(np.float64)
        a = admm(E, X, method, sparsity, iters)
        frac[:, sel] = a
        rmse[sel] = np.sqrt(((E @ a - X) ** 2).mean(axis=0))
    # Partial spectra: unmixed on their own bands, grouped by pattern.
    part = np.flatnonzero(data.ravel() & ~complete & (np.isfinite(flat).sum(axis=1) >= MIN_BAND_SHARE * keep.sum()))
    n_part = 0
    if part.size:
        fin = np.isfinite(flat[part])
        pats, inv = np.unique(np.packbits(fin, axis=1), axis=0, return_inverse=True)
        inv = inv.ravel()
        for q in np.argsort(-np.bincount(inv))[:MAX_PATTERNS]:
            rows = part[inv == q]
            bb = fin[np.flatnonzero(inv == q)[0]]
            X = flat[np.ix_(rows, np.flatnonzero(bb))].T.astype(np.float64)
            a = admm(E[bb], X, method, sparsity, iters)
            frac[:, rows] = a
            rmse[rows] = np.sqrt(((E[bb] @ a - X) ** 2).mean(axis=0))
            n_part += rows.size
    px_m = pixel_size_m(ds) or abs(ds.GetGeoTransform()[1])
    frac3 = frac.reshape(p, h, w)
    res = {
        "status": "ok",
        "method": method,
        "cube": {
            "size": [w, h],
            "pixel_m": round(px_m, 3),
            "bands_used": int(keep.sum()),
            "complete_spectra": int(complete.sum()),
            "partial_spectra": n_part,
        },
        "rmse_p50_p99": [round(float(np.nanquantile(rmse, q)), 4) for q in (0.5, 0.99)],
        "endmembers": [],
    }
    for j, nm in enumerate(names):
        f = frac[j][np.isfinite(frac[j])]
        res["endmembers"].append(
            {
                "name": nm,
                "mean_fraction": round(float(f.mean()), 4),
                "equivalent_area_m2": round(float(f.sum()) * px_m * px_m, 2),
                "pixels_over_half": int((f >= 0.5).sum()),
            }
        )
    if write:
        from osgeo import gdal

        d_out = CACHE_DIR / "unmix"
        d_out.mkdir(parents=True, exist_ok=True)
        out = d_out / f"{Path(path).stem}_{method}_{abs(hash((tuple(names), method, str(path)))) % 10**10}.tif"
        o = gdal.GetDriverByName("GTiff").Create(
            str(out), w, h, p + 1, gdal.GDT_Float32, ["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER"]
        )
        o.SetGeoTransform(ds.GetGeoTransform())
        o.SetProjection(ds.GetProjection())
        for j in range(p):
            bnd = o.GetRasterBand(j + 1)
            bnd.WriteArray(np.nan_to_num(frac3[j], nan=-9999))
            bnd.SetNoDataValue(-9999)
            bnd.SetDescription(names[j])
        bnd = o.GetRasterBand(p + 1)
        bnd.WriteArray(np.nan_to_num(rmse.reshape(h, w), nan=-9999))
        bnd.SetNoDataValue(-9999)
        bnd.SetDescription("rmse")
        o = None
        res["fraction_raster"] = str(out)
    res["guide"] = (
        "Fractions are per pixel: equivalent_area_m2 is the sum of fractions times the pixel area, the area the "
        "endmember would cover if gathered. fcls forces fractions to sum to 1, so a missing endmember is spread over "
        "the others; a high rmse marks pixels the endmembers do not explain (add one, or use auto_endmembers). "
        "Endmembers that look alike (dark sheets, shade) trade fractions between them."
    )
    return res
