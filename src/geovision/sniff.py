"""Recognise what kind of image a file is, and from which platform.

Modalities: ground_photo, aerial_photo (oblique or nadir), panorama_360,
nir_photo, multispectral, hyperspectral, thermal_radiometric,
thermal_rendered, sar, sar_complex, dem, lidar, night_lights,
thematic_map, scanned_map, video, unknown. Every decision carries the
evidence it rests on.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .util import load_data

LIDAR_EXT = {".las", ".laz", ".copc"}
POINTCLOUD_EXT = {".e57", ".ply", ".pcd", ".xyz", ".pts"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".mts", ".ts"}
PHOTO_EXT = {".jpg", ".jpeg", ".heic", ".heif", ".png", ".webp", ".dng", ".cr2", ".nef", ".arw", ".rjpeg"}


def _match_patterns(name: str) -> dict | None:
    for p in load_data("sensors.json")["patterns"]:
        if re.search(p["re"], name):
            return p
    return None


def sniff(path: Path, meta: dict | None = None) -> dict:
    ext = path.suffix.lower()
    ev: list[str] = []
    res = {"modality": "unknown", "platform": "unknown", "confidence": 0.3, "evidence": ev}
    if path.is_dir():
        for pat, mod in (("*.SAFE", "multispectral"), ("MTD_MSIL*.xml", "multispectral"), ("manifest.safe", "sar")):
            if list(path.glob(pat)):
                res.update(modality=mod, platform="satellite", confidence=0.7)
                ev.append(f"directory contains {pat}")
                return res
        ev.append("directory: pass a file inside it")
        return res
    if ext in LIDAR_EXT:
        res.update(modality="lidar", platform="airborne_or_terrestrial", confidence=0.95)
        ev.append(f"extension {ext}")
        return res
    if ext in POINTCLOUD_EXT:
        res.update(modality="point_cloud_other", platform="terrestrial_or_photogrammetric", confidence=0.8)
        ev.append(f"extension {ext} (point cloud; convert with PDAL to LAS for full analysis)")
        return res
    if ext in VIDEO_EXT:
        res.update(modality="video", confidence=0.9)
        ev.append(f"extension {ext}")
        srt = path.with_suffix(".SRT") if path.with_suffix(".SRT").exists() else path.with_suffix(".srt")
        if srt.exists():
            res["platform"] = "drone"
            ev.append(f"telemetry sidecar {srt.name} (DJI-style SRT: GPS, altitude, camera settings per frame)")
        return res

    from . import emit

    if emit.is_emit(path):
        dsc = emit.describe(path)
        res.update(
            modality="hyperspectral",
            platform="satellite (ISS)",
            confidence=0.98,
            sensor="NASA EMIT imaging spectrometer",
            raster={
                "size": dsc["shape"][1::-1],
                "bands": dsc["shape"][2],
                "georeferenced": "lat/lon arrays (swath + GLT)",
                "pixel_size_m": 60,
            },
        )
        ev.append(
            f"EMIT NetCDF, variable '{dsc['variable']}', {dsc['shape'][2]} bands "
            f"{dsc['wavelengths'].min():.0f}-{dsc['wavelengths'].max():.0f} nm"
        )
        return res
    pat = _match_patterns(path.name)
    if pat:
        res.update(modality=pat["modality"], platform=pat["platform"], confidence=0.8, sensor=pat["sensor"])
        ev.append(f"filename matches {pat['sensor']}")

    meta = meta or {}
    sens = load_data("sensors.json")
    model = f"{meta.get('make', '')} {meta.get('model', '')}"
    if meta.get("thermal_hint") or any(t.lower() in model.lower() for t in sens["thermal_cameras"]):
        if meta.get("planck") or meta.get("thermal_hint"):
            res.update(modality="thermal_radiometric", confidence=0.9)
            ev.append("radiometric thermal block (FLIR/DJI R-JPEG) in the file")
        else:
            res.update(modality="thermal_rendered", confidence=0.6)
            ev.append(f"thermal camera model '{model.strip()}' but no radiometric data found")
    elif (
        meta.get("central_wavelength_nm")
        or meta.get("band_name")
        or any(t.lower() in model.lower() for t in sens["multispectral_cameras"])
    ):
        res.update(modality="multispectral", confidence=0.85)
        ev.append(f"multispectral camera band {meta.get('band_name') or ''} {meta.get('central_wavelength_nm') or ''} nm".strip())

    if meta.get("relative_alt_m") is not None or meta.get("gimbal_pitch") is not None:
        res["platform"] = "drone"
        ev.append(f"drone XMP (relative altitude {meta.get('relative_alt_m')} m, gimbal pitch {meta.get('gimbal_pitch')})")
        if res["modality"] in ("unknown",):
            pitch = meta.get("gimbal_pitch")
            res["modality"] = "aerial_photo"
            res["view"] = "nadir" if pitch is not None and pitch < -75 else "oblique"
            res["confidence"] = 0.85
    if meta.get("gpano_projection") == "equirectangular":
        res.update(modality="panorama_360", confidence=0.9)
        ev.append("GPano equirectangular projection tag")

    # Pixel structure through GDAL.
    try:
        from .raster import band_wavelengths, info, open_raster, read_sample

        ds = open_raster(path)
    except Exception as exc:  # Not a GDAL-readable raster.
        ev.append(f"GDAL cannot open the file ({type(exc).__name__})")
        if res["modality"] == "unknown" and ext in PHOTO_EXT:
            res.update(modality="ground_photo", confidence=0.4)
        return res
    nb = ds.RasterCount
    dt = ds.GetRasterBand(1).DataType
    from osgeo import gdal

    dtn = gdal.GetDataTypeName(dt)
    rinfo = info(path)
    res["raster"] = {k: rinfo.get(k) for k in ("size", "bands", "dtype", "georeferenced", "pixel_size_m")}
    w, h = ds.RasterXSize, ds.RasterYSize
    wl = band_wavelengths(ds, path)
    nwl = sum(1 for v in wl if v)

    if dtn.startswith("C"):
        res.update(modality="sar_complex", confidence=0.9, platform="satellite_or_airborne")
        ev.append(f"complex data type {dtn}: single-look complex SAR (or interferogram)")
        return res
    if nb >= 30 and nwl >= 30:
        res.update(modality="hyperspectral", confidence=0.95)
        ev.append(f"{nb} bands with wavelengths {min(v for v in wl if v):.0f}-{max(v for v in wl if v):.0f} nm")
        px = rinfo.get("pixel_size_m")
        if res["platform"] == "unknown" and px:
            # Spaceborne imaging spectrometers stop near 5 m (EnMAP, PRISMA,
            # EMIT, Tanager: 30-60 m); centimetres mean a drone, metres an aircraft.
            res["platform"] = "drone" if px < 0.25 else "airborne" if px < 5 else "satellite"
            ev.append(f"pixel {px} m: {res['platform']} imaging spectrometer")
    elif nb >= 30:
        res.update(modality="hyperspectral", confidence=0.6)
        ev.append(f"{nb} bands but no wavelength metadata")
    elif nwl >= 3 and res["modality"] not in ("thermal_radiometric",):
        res.update(modality="multispectral", confidence=max(res["confidence"], 0.85))
        ev.append(f"{nwl} bands with wavelengths: {[round(v) for v in wl if v]}")
    elif nb in (4, 5, 6, 8, 10, 12, 13) and dtn in ("UInt16", "Int16", "Float32") and res["modality"] == "unknown":
        res.update(modality="multispectral", confidence=0.55)
        ev.append(f"{nb} bands of {dtn}: typical of a multispectral product (band order unknown)")

    if nb == 1 and res["modality"] in (
        "unknown",
        "multispectral",
        "dem",
        "sar",
        "thermal_radiometric",
        "night_lights",
        "thematic_map",
    ):
        band = ds.GetRasterBand(1)
        a = read_sample(ds, 256)[0]
        v = a[np.isfinite(a)]
        has_ct = band.GetColorTable() is not None
        if v.size:
            med, lo, hi = float(np.median(v)), float(np.percentile(v, 1)), float(np.percentile(v, 99))
            uniq = np.unique(v[:20000]).size
            if has_ct or (dtn in ("Byte", "UInt8", "UInt16") and uniq <= 40 and res["modality"] == "unknown"):
                res.update(modality="thematic_map", confidence=0.7)
                ev.append(
                    f"single band with {'a colour table' if has_ct else f'{uniq} distinct values'}: classified/thematic raster"
                )
            elif res["modality"] in ("sar",):
                pass
            elif (
                res["modality"] == "unknown"
                and dtn.startswith("Float")
                and lo >= 0
                and hi < 3
                and float(np.std(v)) / max(float(np.mean(v)), 1e-9) > 0.5
            ):
                res.update(modality="sar", confidence=0.5)
                ev.append("non-negative float with heavy speckle (coefficient of variation > 0.5): linear SAR backscatter?")
            elif res["modality"] == "unknown" and dtn.startswith("Float") and -40 < lo and hi < 15 and med < -3:
                res.update(modality="sar", confidence=0.45)
                ev.append(f"float values {lo:.0f} to {hi:.0f} with negative median: SAR backscatter in dB?")
            elif res["modality"] == "unknown" and dtn.startswith("Float") and 180 < med < 360 and hi - lo < 120:
                res.update(modality="thermal_radiometric", confidence=0.55)
                ev.append(f"float values {lo:.0f}-{hi:.0f}: brightness temperature in kelvin?")
            elif (
                res["modality"] in ("unknown", "dem")
                and dtn in ("Float32", "Float64", "Int16", "Int32")
                and -500 < lo
                and hi < 9000
            ):
                gy, gx = np.gradient(np.nan_to_num(a, nan=med))
                rough = float(np.nanmedian(np.abs(gx) + np.abs(gy)))
                if rough < max((hi - lo) * 0.05, 0.5) or res["modality"] == "dem":
                    res.update(modality="dem", confidence=max(res["confidence"], 0.65), platform="derived")
                    ev.append(f"smooth single band {lo:.0f}-{hi:.0f}: elevation model")
            if res["modality"] == "unknown" and dtn == "UInt16" and 20000 < med < 40000 and [w, h] in sens["thermal_core_sizes"]:
                res.update(modality="thermal_radiometric", confidence=0.6)
                ev.append(f"{w}x{h} UInt16 around {med:.0f}: raw thermal counts")
    if res["modality"] == "unknown" and [w, h] in sens["thermal_core_sizes"] and nb in (1, 3):
        res.update(modality="thermal_rendered", confidence=0.4)
        ev.append(f"{w}x{h} frame: a typical thermal core resolution")
    if res["modality"] == "unknown" and nb >= 3 and dtn == "Byte":
        georef = rinfo.get("georeferenced")
        px = rinfo.get("pixel_size_m")
        if abs(w / max(h, 1) - 2.0) < 0.01 and w >= 2000 and not georef:
            res.update(modality="panorama_360", confidence=0.6)
            ev.append("2:1 aspect ratio: equirectangular 360 panorama")
        elif georef:
            res.update(
                modality="aerial_or_satellite_rgb",
                confidence=0.75,
                platform="satellite" if px and px > 2 else "airborne_or_drone",
            )
            ev.append(f"georeferenced 8-bit RGB, pixel {px} m")
        else:
            arr = read_sample(ds, 256, bands=[1, 2, 3])
            r, g = np.nanmean(arr[0]), np.nanmean(arr[1])
            if r > 1.25 * g and np.nanmean(arr[2]) < g and meta.get("make") is None:
                res.update(modality="nir_photo", confidence=0.4)
                ev.append("red channel dominant: possibly a colour-infrared (NIR-R-G) rendering")
            else:
                res.update(
                    modality="ground_photo" if res["platform"] != "drone" else "aerial_photo",
                    confidence=0.6 if meta.get("make") else 0.45,
                )
                ev.append(f"8-bit RGB, not georeferenced, camera '{model.strip() or 'unknown'}'")
                if meta.get("lat") is not None:
                    ev.append("EXIF GPS present")
    if res["modality"] == "unknown" and rinfo.get("driver") == "PDF":
        res.update(modality="scanned_map", confidence=0.5)
        ev.append("PDF raster (GeoPDF?)")
    return res
