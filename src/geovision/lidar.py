"""LiDAR point clouds: LAS/LAZ header, CRS, class histogram, heights.

Uncompressed LAS is read directly with numpy (memory-mapped, subsampled).
LAZ/COPC needs PDAL (``pdal`` CLI) or laspy with a LAZ backend; without
them only the header is reported.
"""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import numpy as np

from .util import load_data, which


def read_header(path: Path) -> dict:
    with open(path, "rb") as fh:
        h = fh.read(375)
        if h[:4] != b"LASF":
            raise ValueError(f"<{path}> is not a LAS/LAZ file (no LASF signature).")
        vmaj, vmin = h[24], h[25]
        hsize = struct.unpack_from("<H", h, 94)[0]
        off_pts = struct.unpack_from("<I", h, 96)[0]
        nvlr = struct.unpack_from("<I", h, 100)[0]
        pdf_raw = h[104]
        prl = struct.unpack_from("<H", h, 105)[0]
        npts = struct.unpack_from("<I", h, 107)[0]
        scale = struct.unpack_from("<3d", h, 131)
        offset = struct.unpack_from("<3d", h, 155)
        maxx, minx, maxy, miny, maxz, minz = struct.unpack_from("<6d", h, 179)
        if (vmaj, vmin) >= (1, 4) and hsize >= 375:
            npts = struct.unpack_from("<Q", h, 247)[0] or npts
        day, year = struct.unpack_from("<HH", h, 90)
        system = h[26:58].split(b"\0")[0].decode("ascii", "replace")
        software = h[58:90].split(b"\0")[0].decode("ascii", "replace")
        fh.seek(hsize)
        crs_wkt, epsg = None, None
        for _ in range(nvlr):
            vh = fh.read(54)
            if len(vh) < 54:
                break
            user = vh[2:18].split(b"\0")[0].decode("ascii", "replace")
            rid, rlen = struct.unpack_from("<HH", vh, 18)
            body = fh.read(rlen)
            if user == "LASF_Projection" and rid == 2112:
                crs_wkt = body.split(b"\0")[0].decode("ascii", "replace")
            elif user == "LASF_Projection" and rid == 34735 and len(body) >= 8:
                vals = struct.unpack_from(f"<{len(body) // 2}H", body)
                nkeys = vals[3]
                for k in range(nkeys):
                    key, loc, _cnt, val = vals[4 + 4 * k : 8 + 4 * k]
                    if key in (3072, 2048) and loc == 0:
                        epsg = epsg or val
        if (vmaj, vmin) >= (1, 4) and hsize >= 375 and crs_wkt is None:
            evlr_start = struct.unpack_from("<Q", h, 235)[0]
            n_evlr = struct.unpack_from("<I", h, 243)[0]
            if evlr_start and n_evlr:
                fh.seek(evlr_start)
                for _ in range(min(n_evlr, 64)):
                    eh = fh.read(60)
                    if len(eh) < 60:
                        break
                    user = eh[2:18].split(b"\0")[0].decode("ascii", "replace")
                    rid = struct.unpack_from("<H", eh, 18)[0]
                    rlen = struct.unpack_from("<Q", eh, 20)[0]
                    if user == "LASF_Projection" and rid == 2112 and rlen < 1_000_000:
                        crs_wkt = fh.read(rlen).split(b"\0")[0].decode("ascii", "replace")
                        break
                    fh.seek(rlen, 1)
    return {
        "version": f"{vmaj}.{vmin}",
        "point_format": pdf_raw & 0x3F,
        "compressed_laz": bool(pdf_raw & 0x80) or path.suffix.lower() in (".laz", ".copc"),
        "point_record_length": prl,
        "offset_to_points": off_pts,
        "points": npts,
        "scale": scale,
        "offset": offset,
        "bounds": [minx, miny, minz, maxx, maxy, maxz],
        "epsg": epsg,
        "crs_wkt": crs_wkt,
        "system": system,
        "software": software,
        "creation": f"{year}-day{day}" if year else None,
    }


def _sample_las(path: Path, hd: dict, max_points: int = 2_000_000) -> dict | None:
    if hd["compressed_laz"]:
        return None
    n = hd["points"]
    rec = hd["point_record_length"]
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=hd["offset_to_points"], shape=(n, rec))
    step = max(1, n // max_points)
    sub = np.ascontiguousarray(mm[::step])
    xyz = sub[:, :12].copy().view("<i4").reshape(-1, 3).astype(np.float64)
    xyz = xyz * np.array(hd["scale"]) + np.array(hd["offset"])
    if hd["point_format"] >= 6:
        cls = sub[:, 16].copy()
    else:
        cls = sub[:, 15].copy() & 0x1F
    return {"xyz": xyz, "cls": cls, "step": step}


def _pdal_stats(path: Path) -> dict | None:
    exe = which("pdal")
    if not exe:
        return None
    try:
        res = subprocess.run(
            [exe, "info", "--stats", "--enumerate", "Classification", str(path)], capture_output=True, text=True, timeout=600
        )
        return json.loads(res.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError):
        return None


def _laspy_sample(path: Path, max_points: int = 2_000_000) -> dict | None:
    try:
        import laspy
    except ImportError:
        return None
    try:
        with laspy.open(path) as fh:
            pts = fh.read()
    except Exception:  # No LAZ backend installed, or a corrupt file.
        return None
    step = max(1, len(pts) // max_points)
    xyz = np.vstack([pts.x[::step], pts.y[::step], pts.z[::step]]).T
    return {"xyz": np.asarray(xyz), "cls": np.asarray(pts.classification[::step]), "step": step}


def analyse(path: Path) -> dict:
    hd = read_header(path)
    out: dict = {"header": {k: v for k, v in hd.items() if k not in ("crs_wkt",)}}
    minx, miny, minz, maxx, maxy, maxz = hd["bounds"]
    if not hd.get("crs_wkt") and not hd.get("epsg"):
        out["crs_warning"] = (
            "No CRS in the file (no GeoKeys or WKT VLR/EVLR): look for a .prj/.wkt sidecar or the provider's metadata."
        )
        if 100000 <= minx <= 900000 and 0 <= miny <= 10_000_000:
            out["crs_guess"] = (
                f"Coordinates look like UTM metres: northing {miny:.0f} is about {miny / 110600:.1f} deg latitude "
                "if northern hemisphere (zone unknown; the provider name or folder may tell it)."
            )
    area = max((maxx - minx) * (maxy - miny), 1e-9)
    out["approx_density_pts_m2"] = round(hd["points"] / area, 2) if area > 1 else None
    samp = _sample_las(path, hd) or _laspy_sample(path)
    names = load_data("asprs_classes.json")
    cmap = {**names["classes"], **names["ign_lidarhd_extra"]}
    if samp is not None:
        cls, xyz = samp["cls"], samp["xyz"]
        u, c = np.unique(cls, return_counts=True)
        tot = c.sum()
        out["classes"] = {
            f"{int(k)} {cmap.get(str(int(k)), 'user-defined')}": round(float(v) / tot, 4)
            for k, v in sorted(zip(u, c, strict=False), key=lambda t: -t[1])
        }
        z = xyz[:, 2]
        ground = z[cls == 2]
        out["z"] = {"p01": round(float(np.percentile(z, 1)), 2), "p99": round(float(np.percentile(z, 99)), 2)}
        if ground.size > 100:
            g = float(np.median(ground))
            out["z"]["ground_median"] = round(g, 2)
            for label, codes in (("high_vegetation", [5]), ("building", [6])):
                sel = np.isin(cls, codes)
                if sel.sum() > 100:
                    out[f"{label}_height_p95_above_ground_median_m"] = round(float(np.percentile(z[sel], 95) - g), 1)
        hints = []
        fr = {int(k.split()[0]): v for k, v in out["classes"].items()}
        if fr.get(6, 0) > 0.15:
            hints.append("large building share: urban or industrial area")
        if sum(fr.get(k, 0) for k in (3, 4, 5)) > 0.5:
            hints.append("vegetation dominated: forest, woodland or orchards")
        if fr.get(9, 0) > 0.1:
            hints.append("water present (rivers, lakes, coast; water returns are sparse, so the true share is higher)")
        if fr.get(14, 0) or fr.get(15, 0):
            hints.append("power lines/towers classified: transmission corridor")
        if fr.get(17, 0):
            hints.append("bridge decks present")
        unc = np.isin(cls, [0, 1])
        hag = _height_above_local_ground(xyz, cls)
        if hag is not None and unc.mean() > 0.05:
            ok = np.isfinite(hag) & unc
            above = float((hag[ok] > 2.0).mean()) if ok.any() else 0.0
            out["unclassified_above_2m_share"] = round(above, 3)
            share = above * float(unc.mean())
            if share > 0.01:
                hints.append(
                    f"{share:.1%} of all points are unclassified and more than 2 m above local ground: "
                    "objects outside the standard classes (vehicles, aircraft, containers, equipment, stockpiles); "
                    "render with view_image style=height to identify them"
                )
        if set(fr) <= {0, 1}:
            hints.append("unclassified cloud: only geometry is usable; consider PDAL SMRF ground filtering")
        out["interpretation"] = hints
        out["sample_every_nth_point"] = samp["step"]
    else:
        pd = _pdal_stats(path)
        if pd:
            out["pdal"] = pd.get("stats", {}).get("statistic", pd)
        else:
            out["note"] = (
                "LAZ is compressed: install PDAL (`sudo apt install pdal`) or laspy with lazrs "
                "in the geovision venv for class statistics; header only."
            )
    return out


def _height_above_local_ground(xyz: np.ndarray, cls: np.ndarray, cell: float = 10.0) -> np.ndarray | None:
    """Height of each point above the lowest ground point of its cell."""
    g = cls == 2
    if g.sum() < 100:
        return None
    x0, y0 = xyz[:, 0].min(), xyz[:, 1].min()
    ix = ((xyz[:, 0] - x0) // cell).astype(np.int64)
    iy = ((xyz[:, 1] - y0) // cell).astype(np.int64)
    key = ix * (iy.max() + 1) + iy
    gmin = np.full(key.max() + 1, np.inf)
    np.minimum.at(gmin, key[g], xyz[g, 2])
    base = gmin[key]
    base[~np.isfinite(base)] = np.nan
    return xyz[:, 2] - base


def rasterise(path: Path, size: int = 768, mode: str = "elevation") -> np.ndarray | None:
    """Max-z (or dominant class) grid for previews."""
    hd = read_header(path)
    samp = _sample_las(path, hd, 4_000_000) or _laspy_sample(path, 4_000_000)
    if samp is None:
        return None
    xyz, cls = samp["xyz"], samp["cls"]
    minx, miny, _, maxx, maxy, _ = hd["bounds"]
    sx = (maxx - minx) or 1
    sy = (maxy - miny) or 1
    ncol = size if sx >= sy else max(1, int(size * sx / sy))
    nrow = size if sy > sx else max(1, int(size * sy / sx))
    ci = np.clip(((xyz[:, 0] - minx) / sx * (ncol - 1)).astype(int), 0, ncol - 1)
    ri = np.clip(((maxy - xyz[:, 1]) / sy * (nrow - 1)).astype(int), 0, nrow - 1)
    grid = np.full((nrow, ncol), np.nan, dtype=np.float32)
    if mode == "classification":
        grid[ri, ci] = cls
    else:
        flat = ri * ncol + ci
        zmax = np.full(nrow * ncol, -np.inf)
        np.maximum.at(zmax, flat, xyz[:, 2])
        zmax[~np.isfinite(zmax)] = np.nan
        grid = zmax.reshape(nrow, ncol).astype(np.float32)
    return grid


# Classified LiDAR HD (IGN) and other ASPRS clouds: grids from the classes.
GROUND_CLASSES = (2, 9, 66)  # Ground, water surface, IGN virtual points (added over water).
NOISE_CLASSES = (7, 18, 65)  # Low and high noise, IGN artefacts.
VEG_CLASSES = (3, 4, 5)
GRID_CLASSES = (1, 2, 3, 4, 5, 6, 9, 17, 64, 66, 67)


def _tiles(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in (".laz", ".las") and p.is_file())
    return [path]


def _points(path: Path, bbox: tuple[float, float, float, float] | None, chunk: int = 5_000_000):
    """(x, y, z, class) arrays from a LAS/LAZ/COPC file, inside bbox when given (COPC is queried)."""
    import laspy

    if bbox is not None and path.name.lower().endswith(".copc.laz"):
        with laspy.CopcReader.open(str(path)) as r:
            pts = r.query(laspy.Bounds(mins=np.array(bbox[:2]), maxs=np.array(bbox[2:])))
            yield np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z), np.asarray(pts.classification)
        return
    with laspy.open(str(path)) as fh:
        for pts in fh.chunk_iterator(chunk):
            yield np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z), np.asarray(pts.classification)


def _fill(a: np.ndarray) -> np.ndarray:
    """Nearest-neighbour fill of NaN cells."""
    from scipy import ndimage

    bad = ~np.isfinite(a)
    if not bad.any() or bad.all():
        return a
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def classified_grids(
    path: Path,
    bbox: tuple[float, float, float, float] | None = None,
    res: float = 0.5,
    min_tree_m: float = 3.0,
    write: bool = True,
) -> dict:
    """Terrain, surface, height above ground, dominant class, tree tops and buildings from a classified cloud.

    ``bbox`` (minx, miny, maxx, maxy) is in the cloud's CRS; without it the
    union of the tiles' bounds is used. Terrain comes from the ground, water
    and IGN virtual points, so the height above ground over water is zero:
    an interpolated surface model has no returns there and draws facets
    across ponds and rivers instead.
    """
    from scipy import ndimage

    tiles = _tiles(path)
    if not tiles:
        raise FileNotFoundError(f"No LAS/LAZ file in {path}.")
    hds = [read_header(t) for t in tiles]
    if bbox is None:
        bbox = (
            min(h["bounds"][0] for h in hds),
            min(h["bounds"][1] for h in hds),
            max(h["bounds"][3] for h in hds),
            max(h["bounds"][4] for h in hds),
        )
    x0, y0, x1, y1 = bbox
    use = [
        t
        for t, h in zip(tiles, hds, strict=True)
        if h["bounds"][0] < x1 and h["bounds"][3] > x0 and h["bounds"][1] < y1 and h["bounds"][4] > y0
    ]
    if not use:
        raise ValueError(f"No tile of {path} intersects {bbox}.")
    nc, nr = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
    n = nc * nr
    dsm = np.full(n, -np.inf)
    veg = np.full(n, -np.inf)
    gsum = np.zeros(n)
    gcnt = np.zeros(n, np.int64)
    counts = np.zeros((len(GRID_CLASSES), n), np.int64)
    total = 0
    for t in use:
        for x, y, z, c in _points(t, bbox):
            m = (x >= x0) & (x < x1) & (y > y0) & (y <= y1) & ~np.isin(c, NOISE_CLASSES)
            x, y, z, c = x[m], y[m], z[m], c[m]
            k = ((y1 - y) // res).astype(np.int64) * nc + ((x - x0) // res).astype(np.int64)
            k = np.clip(k, 0, n - 1)
            total += len(k)
            np.maximum.at(dsm, k, z)
            g = np.isin(c, GROUND_CLASSES)
            np.add.at(gsum, k[g], z[g])
            np.add.at(gcnt, k[g], 1)
            v = np.isin(c, VEG_CLASSES)
            np.maximum.at(veg, k[v], z[v])
            for i, code in enumerate(GRID_CLASSES):
                s = c == code
                if s.any():
                    counts[i] += np.bincount(k[s], minlength=n)
    shape = (nr, nc)
    dtm = np.where(gcnt > 0, gsum / np.maximum(gcnt, 1), np.nan).reshape(shape)
    dtm = _fill(dtm)
    dsm = np.where(np.isfinite(dsm), dsm, np.nan).reshape(shape)
    dsm = np.where(np.isfinite(dsm), dsm, dtm)  # No return at all: water or shadow, take the terrain.
    dom = np.where(counts.sum(0) > 0, np.array(GRID_CLASSES)[counts.argmax(0)], 0).reshape(shape)
    # Cells with no return at all; compact areas of them are mostly water (specular or absorbing at 1064 nm),
    # which some clouds leave unclassified and without virtual points.
    empty = counts.sum(0).reshape(shape) == 0
    elab, ne = ndimage.label(empty)
    no_return = []
    if ne:
        idx = np.arange(1, ne + 1)
        ea = ndimage.sum(np.ones(shape), elab, idx) * res * res
        com_e = ndimage.center_of_mass(np.ones(shape), elab, idx)
        big = idx[ea >= 20]
        for i in np.argsort(-ea):
            if ea[i] < 20:
                break
            r_, c_ = com_e[i]
            no_return.append(
                {"x": round(x0 + (c_ + 0.5) * res, 1), "y": round(y1 - (r_ + 0.5) * res, 1), "area_m2": round(float(ea[i]), 1)}
            )
        empty_big = np.isin(elab, big)
    else:
        empty_big = np.zeros(shape, bool)
    water = counts[GRID_CLASSES.index(9)].reshape(shape) + counts[GRID_CLASSES.index(66)].reshape(shape)
    water_cells = (dom == 9) | (dom == 66) | ((water > 0) & (counts.sum(0).reshape(shape) == water))
    hag = np.clip(dsm - dtm, 0, None)
    hag[water_cells | empty_big] = 0.0
    chm = np.where(np.isfinite(veg), veg, np.nan).reshape(shape) - dtm
    chm = np.clip(np.nan_to_num(chm, nan=0.0), 0, None)
    # Tree tops: local maxima of the smoothed canopy, window about 3 m.
    sm = ndimage.gaussian_filter(chm, 1.0)
    win = max(3, int(round(3.0 / res)) | 1)
    peaks = (sm == ndimage.maximum_filter(sm, win)) & (sm >= min_tree_m)
    pr, pc = np.nonzero(peaks)
    tops = sorted(
        (
            {"x": round(x0 + (c_ + 0.5) * res, 2), "y": round(y1 - (r_ + 0.5) * res, 2), "height_m": round(float(chm[r_, c_]), 1)}
            for r_, c_ in zip(pr, pc, strict=True)
        ),
        key=lambda d: -d["height_m"],
    )
    # Buildings: connected class-6 cells of at least 10 m2.
    lab, nb = ndimage.label(dom == 6)
    blds = []
    if nb:
        idx = np.arange(1, nb + 1)
        area = ndimage.sum(np.ones(shape), lab, idx) * res * res
        hmax = ndimage.maximum(hag, lab, idx)
        com = ndimage.center_of_mass(np.ones(shape), lab, idx)
        for i in np.argsort(-area):
            if area[i] < 10:
                break
            r_, c_ = com[i]
            blds.append(
                {
                    "x": round(x0 + (c_ + 0.5) * res, 1),
                    "y": round(y1 - (r_ + 0.5) * res, 1),
                    "area_m2": round(float(area[i]), 1),
                    "height_m": round(float(hmax[i]), 1),
                }
            )
    tot_cells = dom.size
    names = load_data("asprs_classes.json")
    cmap = {**names["classes"], **names["ign_lidarhd_extra"]}
    shares = {
        f"{code} {cmap.get(str(code), '?')}": round(float((dom == code).sum()) / tot_cells, 4)
        for code in GRID_CLASSES
        if (dom == code).any()
    }
    out = {
        "tiles": [t.name for t in use],
        "bbox": [round(v, 2) for v in bbox],
        "res_m": res,
        "points": int(total),
        "density_pts_m2": round(total / ((x1 - x0) * (y1 - y0)), 1),
        "dominant_class_share": dict(sorted(shares.items(), key=lambda kv: -kv[1])),
        "water_m2": round(float(water_cells.sum()) * res * res, 1),
        "no_return_m2": round(float(empty_big.sum()) * res * res, 1),
        "no_return_areas": no_return[:10],
        "height_above_ground": {
            "share_over_2m": round(float((hag > 2).mean()), 4),
            "share_over_5m": round(float((hag > 5).mean()), 4),
            "max_m": round(float(hag.max()), 1),
            "max_over_water_m": round(float(hag[water_cells].max()), 1) if water_cells.any() else None,
            "max_over_no_return_m": round(float(hag[empty_big].max()), 1) if empty_big.any() else None,
        },
        "trees": {
            "count": len(tops),
            "height_p50_p95_m": [round(float(np.percentile([t["height_m"] for t in tops], p)), 1) for p in (50, 95)]
            if tops
            else None,
            "tallest": tops[:10],
        },
        "buildings": {"count": len(blds), "largest": blds[:10]},
        "guide": "Terrain from ground, water and virtual points; height above ground is 0 over water and over compact areas with no return (20 m2 or more, mostly water), so no facets. Tree tops are local maxima of the vegetation canopy (3 m window, at least min_tree_m).",
        "_grids": {"dtm": dtm, "dsm": dsm, "hag": hag, "class": dom, "chm": chm, "no_return": empty_big},
    }
    if write:
        out["raster"] = _write_grids(out, hds[0], x0, y1, res)
    return out


def _write_grids(out: dict, hd: dict, x0: float, y1: float, res: float) -> str:
    """dtm, dsm, hag, class, chm as one GeoTIFF in the cache."""
    import hashlib

    from osgeo import gdal, osr

    from .util import CACHE_DIR

    g = out["_grids"]
    d = CACHE_DIR / "lidar"
    d.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{out['tiles']}{out['bbox']}{res}".encode()).hexdigest()[:12]
    p = d / f"grids_{key}.tif"
    nr, nc = g["dtm"].shape
    ds = gdal.GetDriverByName("GTiff").Create(str(p), nc, nr, 5, gdal.GDT_Float32, ["COMPRESS=DEFLATE", "PREDICTOR=3"])
    ds.SetGeoTransform((x0, res, 0, y1, 0, -res))
    srs = osr.SpatialReference()
    if hd.get("crs_wkt"):
        srs.ImportFromWkt(hd["crs_wkt"])
    elif hd.get("epsg"):
        srs.ImportFromEPSG(int(hd["epsg"]))
    ds.SetProjection(srs.ExportToWkt())
    for i, name in enumerate(("dtm", "dsm", "hag", "class", "chm"), 1):
        b = ds.GetRasterBand(i)
        b.WriteArray(g[name].astype(np.float32))
        b.SetDescription(name)
    ds = None
    return str(p)
