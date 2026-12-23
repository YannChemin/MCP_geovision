"""Modality-specific pixel analysis on decimated arrays.

Each function returns plain numbers plus short interpretation lines. The
thresholds are standard literature values (NDVI, MNDWI, NDBI, NBR, NDSI,
SAR backscatter classes) and are stated as hints, not as a classification.
"""

from __future__ import annotations

import numpy as np

from .util import load_data


def _nearest(wl: list[float | None], target: float, tol: float) -> int | None:
    best, bd = None, tol
    for i, w in enumerate(wl):
        if w is not None and abs(w - target) <= bd:
            best, bd = i, abs(w - target)
    return best


def band_roles(wl: list[float | None]) -> dict[str, int]:
    """Map spectral roles (blue, green, red, nir, swir1, swir2, tir) to band indices."""
    roles = {
        "blue": (480, 40),
        "green": (560, 40),
        "red": (660, 40),
        "rededge": (715, 25),
        "nir": (850, 70),
        "swir1": (1620, 120),
        "swir2": (2200, 120),
        "tir": (11000, 2000),
    }
    out = {}
    for name, (c, tol) in roles.items():
        i = _nearest(wl, c, tol)
        if i is not None:
            out[name] = i
    return out


def _nd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (a - b) / (a + b)
    r[~np.isfinite(r)] = np.nan
    return r


def _frac(mask: np.ndarray, valid: np.ndarray) -> float:
    n = int(valid.sum())
    return round(float((mask & valid).sum()) / n, 3) if n else 0.0


def mask_fill(arr: np.ndarray) -> tuple[np.ndarray, float]:
    """Set to NaN the pixels whose spectrum is exactly constant across bands.

    Real spectra are never flat over many bands; a constant value is fill
    (outside an orthorectified strip footprint, often -1 or 0) that the
    header's nodata value does not always declare. Returns the masked array
    and the fraction of pixels masked.
    """
    if arr.ndim != 3 or arr.shape[0] < 4:
        return arr, 0.0
    a = arr.astype(np.float32, copy=True)
    with np.errstate(invalid="ignore"):
        flat = np.nanmax(a, axis=0) == np.nanmin(a, axis=0)
    a[:, flat] = np.nan
    return a, float(flat.mean())


def spectral_indices(arr: np.ndarray, wl: list[float | None]) -> dict:
    """Indices and cover fractions from a (bands, rows, cols) reflectance-like array."""
    roles = band_roles(wl)
    res: dict = {"band_roles": {k: v + 1 for k, v in roles.items()}, "indices": {}, "fractions": {}, "notes": []}
    g = lambda k: arr[roles[k]] if k in roles else None
    red, nir, green, swir1, swir2, blue = g("red"), g("nir"), g("green"), g("swir1"), g("swir2"), g("blue")
    scale_note = None
    ref = next((x for x in (red, nir, green) if x is not None), None)
    if ref is not None:
        p99 = np.nanpercentile(ref, 99) if np.isfinite(ref).any() else 0
        if p99 > 2.0:
            scale_note = "Values above 2: digital numbers or scaled reflectance (x10000?); ratios remain valid but absolute thresholds are approximate."
    if scale_note:
        res["notes"].append(scale_note)
    # A SWIR-only cube has no red, green or NIR band: take validity from its first band.
    valid = np.isfinite(ref) if ref is not None else np.isfinite(arr[0])

    def add(name, a, b, thresholds):
        idx = _nd(a, b)
        res["indices"][name] = {
            "mean": round(float(np.nanmean(idx)), 3) if np.isfinite(idx).any() else None,
            "p10": round(float(np.nanpercentile(idx, 10)), 3) if np.isfinite(idx).any() else None,
            "p90": round(float(np.nanpercentile(idx, 90)), 3) if np.isfinite(idx).any() else None,
        }
        for label, (lo, hi) in thresholds.items():
            res["fractions"][label] = _frac((idx >= lo) & (idx < hi), valid & np.isfinite(idx))
        return idx

    if red is not None and nir is not None:
        add(
            "NDVI",
            nir,
            red,
            {
                "dense_vegetation (NDVI>0.6)": (0.6, 2),
                "sparse_vegetation (0.2-0.6)": (0.2, 0.6),
                "non_vegetated (<0.2)": (-2, 0.2),
            },
        )
    if green is not None and swir1 is not None:
        add("MNDWI", green, swir1, {"water (MNDWI>0.2)": (0.2, 2)})
        ndsi = add("NDSI", green, swir1, {"snow_ice (NDSI>0.4, check brightness)": (0.4, 2)})
        if scale_note is None:
            # NDSI and MNDWI are the same ratio: only brightness tells snow from
            # water, so snow also needs a bright green band (fresh snow > 0.6,
            # old or patchy snow still > 0.3).
            del res["fractions"]["snow_ice (NDSI>0.4, check brightness)"]
            with np.errstate(invalid="ignore"):
                res["fractions"]["snow_ice (NDSI>0.4 and green>0.3)"] = _frac(
                    (ndsi >= 0.4) & (green > 0.3), valid & np.isfinite(ndsi)
                )
    elif green is not None and nir is not None:
        add("NDWI", green, nir, {"water (NDWI>0.2)": (0.2, 2)})
    if swir1 is not None and nir is not None:
        add("NDBI", swir1, nir, {"built_or_bare (NDBI>0.1)": (0.1, 2)})
    if nir is not None and swir2 is not None:
        add("NBR", nir, swir2, {"possible_burn_scar (NBR<-0.1)": (-2, -0.1)})
    if blue is not None and red is not None and nir is not None and swir1 is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            bsi = ((swir1 + red) - (nir + blue)) / ((swir1 + red) + (nir + blue))
        fin = np.isfinite(bsi)
        if fin.any():
            res["indices"]["BSI"] = {"mean": round(float(bsi[fin].mean()), 3)}
    if blue is not None and not scale_note:
        cloud = (blue > 0.25) & (np.nan_to_num(green if green is not None else blue) > 0.25)
        res["fractions"]["bright_cloud (blue>0.25)"] = _frac(cloud, valid & np.isfinite(blue))
        if red is not None:
            haze = (blue > 0.08) & (blue >= 0.9 * red) & ~cloud
            res["fractions"]["haze_or_thin_cloud (blue>0.08, blue>=red)"] = _frac(haze, valid & np.isfinite(blue))
    ci = _nearest(wl, 1380, 15)
    if ci is not None:
        cir = arr[ci]
        if np.isfinite(cir).any() and np.nanpercentile(cir, 99) > 2.0:
            ci = None  # Digital numbers, not reflectance: the 0.01 threshold means nothing.
            res["notes"].append("1380 nm band in digital numbers: cirrus test skipped.")
    if ci is not None:
        res["fractions"]["cirrus (1380 nm reflectance>0.01)"] = _frac(np.nan_to_num(cir) > 0.01, valid & np.isfinite(cir))
    if not res["indices"]:
        res["notes"].append(
            "No red/NIR pair identified from wavelengths: indices skipped. Pass band roles explicitly or check the band metadata."
        )
    fr = res["fractions"]
    hints = []
    if fr.get("water (MNDWI>0.2)", fr.get("water (NDWI>0.2)", 0)) > 0.3:
        hints.append("large water share (sea, lake, reservoir, flooded land)")
    if fr.get("dense_vegetation (NDVI>0.6)", 0) > 0.5:
        hints.append("dominated by dense green vegetation (forest, irrigated crops, growing season)")
    if fr.get("non_vegetated (<0.2)", 0) > 0.7 and fr.get("built_or_bare (NDBI>0.1)", 0) > 0.3:
        hints.append("mostly bare or built surfaces (desert, urban, quarry, dry season)")
    if fr.get("possible_burn_scar (NBR<-0.1)", 0) > 0.05:
        hints.append("low NBR patches: check for burn scars or dark rock/water")
    if (
        fr.get("bright_cloud (blue>0.25)", 0) > 0.05
        or fr.get("haze_or_thin_cloud (blue>0.08, blue>=red)", 0) > 0.2
        or fr.get("cirrus (1380 nm reflectance>0.01)", 0) > 0.1
    ):
        hints.append(
            "cloud or haze over part of the scene: indices there are biased; dark patches nearby may be cloud shadows, not water"
        )
    res["interpretation"] = hints
    # An index over a band that is missing in many real spectra (saturation)
    # is averaged over the remaining, darker pixels only.
    miss, _ = missing_bands(arr) if arr.ndim == 3 else (None, None)
    if miss is not None:
        uses = {"MNDWI": ("green", "swir1"), "NDSI": ("green", "swir1"), "NDBI": ("swir1", "nir"), "NBR": ("nir", "swir2")}
        uses["BSI"] = ("swir1", "red", "nir", "blue")
        uses["NDVI"], uses["NDWI"] = ("nir", "red"), ("green", "nir")
        for name, rl in uses.items():
            if name not in res["indices"]:
                continue
            worst = max((float(miss[roles[r]]), r) for r in rl if r in roles)
            if worst[0] > 0.2:
                res["indices"][name]["biased"] = (
                    f"{worst[1]} band missing (saturated) in {worst[0]:.0%} of pixels: computed on the darker rest only"
                )
    return res


def missing_bands(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share of real spectra that lack each band, and the mask of real spectra.

    A pixel is a real spectrum when at least half its bands are finite (fill
    removed by mask_fill is all-NaN). Inside real spectra a band can still be
    NaN where the product wrote its no-data value: detector saturation or a
    reflectance cap set to the same code (HySpex SWIR products clip at 15000,
    which is also their declared no-data value). Averaging such a band over
    the pixels that remain picks a different, darker subset per band and
    fakes absorption features and humps.
    """
    flat = arr.reshape(arr.shape[0], -1)
    fin = np.isfinite(flat)
    real = fin.sum(0) >= max(4, flat.shape[0] // 2)
    if not real.any():
        return np.zeros(arr.shape[0]), real
    return 1 - fin[:, real].mean(1), real


def complete_mean(arr: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, int]:
    """Mean spectrum over the pixels that have every band in ``keep``.

    Falls back to the per-band mean when fewer than ten such pixels exist.
    Returns the spectrum and the number of pixels it averages (0 for the
    fallback).
    """
    flat = arr.reshape(arr.shape[0], -1)
    comp = np.isfinite(flat[keep]).all(0) if keep.any() else np.zeros(flat.shape[1], bool)
    if comp.sum() >= 10:
        with np.errstate(invalid="ignore"):
            return np.nanmean(flat[:, comp], axis=1), int(comp.sum())
    with np.errstate(invalid="ignore"):
        return np.nanmean(flat, axis=1), 0


def saturation_report(arr: np.ndarray, wl: list[float | None], limit: float = 0.02) -> dict | None:
    """Bands missing inside real spectra (saturation or a capped value), as ranges."""
    share, real = missing_bands(arr)
    hit = share > limit
    if not hit.any():
        return None
    w = np.array([np.nan if x is None else x for x in wl], dtype=float)
    k = int(np.argmax(share))
    nm = [round(float(x)) for x in w[hit] if np.isfinite(x)]
    comp = np.isfinite(arr.reshape(arr.shape[0], -1)[:, real]).all(0).mean()
    return {
        "bands": int(hit.sum()),
        "ranges_nm": _ranges(nm),
        "worst_band_nm": round(float(w[k])) if np.isfinite(w[k]) else None,
        "worst_share": round(float(share[k]), 3),
        "complete_spectra_share": round(float(comp), 3),
        "note": "Values equal to the no-data code inside otherwise valid spectra: detector saturation or a reflectance "
        "cap written as no-data. Saturation hits the brightest pixels first, so spectra complete in these bands are a "
        "dark subset (shadows); bands missing in more than 20 % of spectra are left out of features and matching.",
    }


# Water-vapour windows (lo, hi) with their left and right shoulders, in nm.
WV_WINDOWS = [(890, 960, 870, 1000), (1090, 1170, 1060, 1240)]


def residual_bands(w: np.ndarray, spec: np.ndarray, good: np.ndarray) -> tuple[np.ndarray, list[int], list[dict]]:
    """Leave out the bands an atmospheric correction got wrong.

    Returns the updated band mask, the spike wavelengths and the residual
    windows (water-vapour humps or troughs, rising tail), for both the
    absorption analysis and library matching: such residuals dominate a
    continuum-removed shape and make library matches meaningless.
    """
    good = good.copy()
    # Residual spikes of the atmospheric correction (typically the 940 and
    # 1140 nm water-vapour bands, or a detector join): a band far from the
    # running median of its neighbours. They would lift the continuum hull and
    # fake deep features beside them, so they are reported and left out.
    spikes = []
    gi = np.flatnonzero(good)
    if len(gi) > 15:
        sg = spec[gi]
        pad = np.pad(sg, 4, mode="edge")
        med = np.array([np.median(pad[k : k + 9]) for k in range(len(sg))])
        ratio = sg / np.where(med > 0, med, np.nan)
        bad = (ratio > 1.3) | (ratio < 0.7)
        for k in np.flatnonzero(bad):
            spikes.append(round(float(w[gi[k]])))
        good[gi[bad]] = False
    # Water-vapour bands: compare with the line between their shoulders. A
    # surface has no reflectance peak there, so a hump is over-corrected water
    # vapour and a deep trough under-corrected.
    wv = []
    for lo, hi, l_sh, r_sh in WV_WINDOWS:
        inw = good & (w >= lo) & (w <= hi)
        sl, sr = good & (np.abs(w - l_sh) <= 8), good & (np.abs(w - r_sh) <= 8)
        if inw.sum() < 2 or not (sl.any() or sr.any()):
            continue
        # With one shoulder missing (saturated or left out), compare with the
        # other one: a hump would otherwise become a vertex of the continuum.
        yl = float(np.mean(spec[sl])) if sl.any() else float(np.mean(spec[sr]))
        yr = float(np.mean(spec[sr])) if sr.any() else yl
        base = np.interp(w[inw], [l_sh, r_sh], [yl, yr])
        ratio = float(np.max(spec[inw] / base)) if np.mean(spec[inw]) > np.mean(base) else float(np.min(spec[inw] / base))
        if ratio > 1.15 or ratio < 0.75:
            wv.append(
                {
                    "window_nm": f"{lo}-{hi}",
                    "peak_to_shoulders": round(ratio, 2),
                    "reading": "over-corrected water vapour (hump)" if ratio > 1 else "under-corrected water vapour (trough)",
                }
            )
            good &= ~((w >= lo - 10) & (w <= hi + 10))
    # A rising tail past 2370 nm: low signal next to the 2500 nm water band, or
    # a residual of the correction; vegetation, soils and rocks do not rise there.
    tail, ref = good & (w >= 2370), good & (w >= 2280) & (w <= 2330)
    if tail.sum() >= 3 and ref.any() and np.mean(spec[tail]) > 1.15 * np.mean(spec[ref]):
        wv.append(
            {
                "window_nm": f"{round(float(w[tail].min()))}-{round(float(w[tail].max()))}",
                "peak_to_shoulders": round(float(np.mean(spec[tail]) / np.mean(spec[ref])), 2),
                "reading": "rising tail (low signal or water-vapour residual)",
            }
        )
        good &= w < 2370
    return good, spikes, wv


def spectrum_features(arr: np.ndarray, wl: list[float | None], max_report: int = 8) -> dict:
    """Mean spectrum and continuum-removed band depths at diagnostic features."""
    idx = [i for i, w in enumerate(wl) if w is not None]
    if len(idx) < 20:
        return {}
    w = np.array([wl[i] for i in idx])
    order = np.argsort(w)
    w = w[order]
    sub = arr[[idx[i] for i in order]]
    # Bands missing in many real spectra (saturation) are dropped, and the mean
    # is taken over the pixels complete in the remaining bands, so that every
    # band averages the same pixels.
    miss, _ = missing_bands(sub)
    spec, n_complete = complete_mean(sub, miss <= 0.2)
    good = np.isfinite(spec) & (spec > 0) & (miss <= 0.2)
    dropped = [round(float(x)) for x in w[miss > 0.2]]
    # Exclude the opaque atmospheric windows from the hull.
    # Their shoulders are where over- or under-corrected water vapour shows first.
    good &= ~(((w > 1330) & (w < 1490)) | ((w > 1760) & (w < 2000)))
    if good.sum() < 10:
        return {}
    good, spikes, wv = residual_bands(w, spec, good)
    ws, ss = w[good], spec[good]
    hull = _upper_hull(ws, ss)
    cont = np.interp(ws, ws[hull], ss[hull])
    cr = ss / cont
    feats = []
    for f in load_data("spectral_features.json")["features"]:
        sel = np.abs(ws - f["nm"]) <= f["width"] / 2
        if sel.sum() == 0 or f["class"] == "gas" or f["class"] == "atmosphere" and f["nm"] in (1400, 1900):
            continue
        depth = 1 - float(np.min(cr[sel]))
        if depth > 0.02:
            feats.append({"nm": f["nm"], "depth": round(depth, 3), "feature": f["name"], "class": f["class"]})
    feats.sort(key=lambda d: -d["depth"])
    # In a vegetated scene, iron crystal-field windows overlap the leaf-water
    # bands (970, 1200 nm) and the red edge: the depth there is not evidence of
    # iron on its own.
    chl = next((f["depth"] for f in feats if f["nm"] == 670), 0)
    if chl > 0.2:
        for f in feats:
            if f["class"] == "mineral" and 850 <= f["nm"] <= 1100:
                f["ambiguous"] = "overlaps leaf water (970 nm) and the red edge in a vegetated scene; not evidence of iron alone"
    step = max(1, len(ws) // 40)
    return {
        "range_nm": [round(float(w.min())), round(float(w.max()))],
        "n_bands_with_wavelength": int(len(w)),
        "mean_spectrum_sampled": [[round(float(a)), round(float(b), 4)] for a, b in zip(ws[::step], ss[::step], strict=False)],
        "diagnostic_features": feats[:max_report],
        "mean_over": f"{n_complete} pixels complete in every band used" if n_complete else "per-band mean",
        **(
            {
                "bands_left_out_nm": _ranges(dropped),
                "left_out_note": "Missing in more than 20 % of the spectra (saturation or no-data inside the spectrum).",
            }
            if dropped
            else {}
        ),
        **({"water_vapour_residuals": wv} if wv else {}),
        **(
            {
                "spikes_nm": _ranges(spikes),
                "spike_note": "Bands far from their neighbours (atmospheric-correction residuals or a detector join): "
                "excluded from the continuum and the band depths; check the correction there.",
            }
            if spikes
            else {}
        ),
        "note": "Methane is not assessed here (needs radiance and a matched filter). Band depths on the scene-mean spectrum; a feature present in a few pixels only is diluted. Use view_image with band combinations or crop to inspect.",
    }


def _ranges(nm: list[int], gap: int = 25) -> list[str]:
    """Group wavelengths into ranges such as '925-950'."""
    out: list[list[int]] = []
    for v in sorted(nm):
        if out and v - out[-1][1] <= gap:
            out[-1][1] = v
        else:
            out.append([v, v])
    return [f"{a}" if a == b else f"{a}-{b}" for a, b in out]


def _upper_hull(x: np.ndarray, y: np.ndarray) -> list[int]:
    hull: list[int] = []
    for i in range(len(x)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (x[b] - x[a]) * (y[i] - y[a]) - (y[b] - y[a]) * (x[i] - x[a]) >= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


def thermal_stats(a: np.ndarray, unit_hint: str | None = None) -> dict:
    """Temperature statistics and hotspot count from a single thermal band."""
    v = a[np.isfinite(a)]
    if v.size == 0:
        return {}
    med = float(np.median(v))
    if unit_hint:
        unit = unit_hint
    elif 180 < med < 400:
        unit = "K"
    elif -60 < med < 180:
        unit = "degC"
    else:
        unit = "raw counts (needs radiometric calibration)"
    t = v - 273.15 if unit == "K" else v
    out = {"assumed_unit": unit}
    if unit in ("K", "degC"):
        mu, sd = float(np.mean(t)), float(np.std(t))
        out.update(
            {
                "min_c": round(float(t.min()), 2),
                "median_c": round(float(np.median(t)), 2),
                "max_c": round(float(t.max()), 2),
                "p99_c": round(float(np.percentile(t, 99)), 2),
            }
        )
        hot = t > mu + 3 * sd
        out["hotspot_fraction_3sigma"] = round(float(hot.mean()), 5)
        hints = []
        if out["max_c"] > 60:
            hints.append("pixels above 60 degC: active fire, flare, furnace, hot exhaust, sun-heated metal roof, or solar glint")
        if out["max_c"] - out["median_c"] > 15:
            hints.append("strong thermal contrast: look for heat sources (industry, vents, people/animals at night, leaks)")
        if out["median_c"] < 0:
            hints.append("sub-zero scene median: night, winter, snow/ice, or high altitude")
        out["interpretation"] = hints
    else:
        out.update({"min": float(v.min()), "median": med, "max": float(v.max())})
    return out


def sar_stats(a: np.ndarray, is_db: bool | None = None) -> dict:
    """Backscatter classes from a SAR amplitude/intensity band."""
    v = a[np.isfinite(a)]
    if v.size == 0:
        return {}
    if is_db is None:
        is_db = float(np.median(v)) < 0
    if is_db:
        db = a
    else:
        lin = a.astype(np.float64)
        med = np.nanmedian(lin)
        if med > 5:  # Amplitude digital numbers (e.g. S1 GRD uint16): normalise.
            lin = (lin / med) ** 2 * 0.05
        with np.errstate(divide="ignore", invalid="ignore"):
            db = 10 * np.log10(lin)
    dbv = db[np.isfinite(db)]
    valid = np.isfinite(db)
    out = {
        "median_db": round(float(np.median(dbv)), 2),
        "p05_db": round(float(np.percentile(dbv, 5)), 2),
        "p95_db": round(float(np.percentile(dbv, 95)), 2),
        "dark_fraction (<-18 dB: calm water, smooth tarmac, oil slick, radar shadow)": _frac(db < -18, valid),
        "bright_fraction (>0 dB: buildings, ships, metal, double bounce)": _frac(db > 0, valid),
        "note": "Calibration unknown unless the product says sigma0; class fractions are relative.",
    }
    try:
        import cv2

        dark = (np.nan_to_num(db, nan=0) < -18).astype(np.uint8)
        bright = (np.nan_to_num(db, nan=-99) > np.percentile(dbv, 99.5)).astype(np.uint8)
        if dark.mean() > 0.3:
            n, _lab, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
            small = int(((stats[1:, cv2.CC_STAT_AREA] >= 2) & (stats[1:, cv2.CC_STAT_AREA] < 400)).sum())
            out["bright_targets_on_dark_background"] = small
            if small:
                out["hint"] = (
                    "Compact bright targets over a dark (water) background: candidate ships, platforms, buoys or wind turbines."
                )
    except ImportError:
        pass
    return out


DEM_SENTINELS = (-9999.0, -32768.0, -32767.0, -3.4028234663852886e38)


def dem_stats(a: np.ndarray, pixel_m: float | None, height_model: bool = False) -> dict:
    """Elevation statistics, or for a height model (CHM, nDSM, LiDAR HD MNH) heights above ground.

    Slope and landform describe terrain; on a height model they would describe
    tree crowns and roof edges, so they are replaced by cover shares.
    """
    a = a.astype(np.float64, copy=True)
    # Fill values that the file does not declare as nodata.
    sentinel = np.isin(a, DEM_SENTINELS) | (a < -1e30)
    a[sentinel] = np.nan
    v = a[np.isfinite(a)]
    if v.size == 0:
        return {}
    out = {
        "min_m": round(float(v.min()), 1),
        "max_m": round(float(v.max()), 1),
        "mean_m": round(float(v.mean()), 1),
        "relief_m": round(float(v.max() - v.min()), 1),
    }
    if height_model:
        out = {
            "quantity": "height above ground (m)",
            "median_m": round(float(np.median(v)), 1),
            "p95_m": round(float(np.percentile(v, 95)), 1),
            "max_m": round(float(v.max()), 1),
            "share_above_m": {f">{t:g}": round(float((v > t).mean()), 3) for t in (0.5, 2, 5, 10, 20)},
            "note": "Height model: share above 2 m is roughly woody cover and buildings; above 5 m, trees and taller buildings.",
        }
    elif pixel_m:
        gy, gx = np.gradient(a, pixel_m)  # NaN next to nodata, so edges add no false cliffs.
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        fin = np.isfinite(slope)
        out["mean_slope_deg"] = round(float(slope[fin].mean()), 1) if fin.any() else None
        out["steep_fraction (>30 deg)"] = round(float((slope[fin] > 30).mean()), 3) if fin.any() else None
        rel = out["relief_m"]
        out["landform"] = (
            "plain or plateau"
            if rel < 50 and (out["mean_slope_deg"] or 0) < 3
            else "hills"
            if rel < 500
            else "mountains"
            if rel < 2500
            else "high mountains"
        )
    if sentinel.any():
        out["undeclared_nodata"] = (
            f"{sentinel.mean():.1%} of samples hold a fill value (e.g. -9999) the file does not declare as nodata: excluded."
        )
    if not height_model and out["min_m"] < -20 and out["max_m"] < 0:
        out["hint"] = "All negative: bathymetry or a depression below sea level (Dead Sea, Caspian, polders)."
    return out


def rgb_cues(rgb: np.ndarray) -> dict:
    """Cheap visual cues on an 8-bit RGB array (rows, cols, 3)."""
    import cv2

    img = rgb.astype(np.float32)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    tot = r + g + b + 1e-6
    exg = (2 * g - r - b) / tot
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    rows = rgb.shape[0]
    top = slice(0, rows // 3)
    sky = ((b > r) & (b > g * 0.95) & (v > 120) & (s < 180)) | ((s < 25) & (v > 200))
    sky_top = float(sky[top].mean())
    sky_bottom = float(sky[2 * rows // 3 :].mean())
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 60, minLineLength=max(20, rgb.shape[1] // 20), maxLineGap=5)
    vert = horiz = obl = 0
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180
            if ang < 10 or ang > 170:
                horiz += 1
            elif 80 < ang < 100:
                vert += 1
            else:
                obl += 1
    nlines = vert + horiz + obl
    out = {
        "brightness_mean": round(float(v.mean()), 1),
        "colourfulness_sat_mean": round(float(s.mean()), 1),
        "vegetation_fraction_ExG": round(float((exg > 0.08).mean()), 3),
        "sky_fraction_top_third": round(sky_top, 3),
        "edge_density": round(float((edges > 0).mean()), 4),
        "straight_lines": nlines,
        "vertical_line_share": round(vert / nlines, 2) if nlines else None,
        "red_brown_soil_fraction": round(float((((h < 15) | (h > 170)) & (s > 80) & (v > 60)).mean()), 3),
        "snow_white_fraction": round(float(((s < 20) & (v > 220)).mean()), 3),
    }
    view = []
    if sky_top > 0.25 and sky_bottom < 0.05:
        view.append("horizon visible with sky at top: ground-level or low oblique view")
    elif sky_top < 0.02:
        view.append("no sky: nadir (overhead) view, close-up, or indoor")
    if out["brightness_mean"] < 50:
        view.append("dark frame: night, dusk, or a thermal/NIR rendering")
    if nlines and vert / nlines > 0.35 and out["edge_density"] > 0.05:
        view.append("many vertical straight lines: built environment (facades, poles)")
    if out["vegetation_fraction_ExG"] > 0.4:
        view.append("vegetation dominated")
    out["interpretation"] = view
    return out
