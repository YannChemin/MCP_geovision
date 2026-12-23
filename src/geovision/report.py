"""One-call interpretation of an image: the 'geovision' report.

Order of work: what is it (modality, platform) -> where (georeference, GPS,
place names) -> when (capture time, sun) -> what does it show (modality
measures) -> what to ask next (context requests). Every claim carries its
evidence so the LLM can weigh it.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import analysis, sniff as sniff_mod
from .meta import read_metadata
from .util import resolve_path


def _is_emit(p: Path) -> bool:
    from .emit import is_emit

    return is_emit(p)


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def vector_summary(path: Path, max_layers: int = 5) -> dict | None:
    """Layers, feature counts, geometry types, fields and WGS84 extent of a vector file (OGR)."""
    from osgeo import ogr, osr

    try:
        src = ogr.Open(str(path))
    except RuntimeError:
        return None
    if src is None:
        return None
    wgs = osr.SpatialReference()
    wgs.ImportFromEPSG(4326)
    wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    layers, boxes = [], []
    for i in range(min(src.GetLayerCount(), max_layers)):
        lyr = src.GetLayer(i)
        defn = lyr.GetLayerDefn()
        info = {
            "name": lyr.GetName(),
            "features": lyr.GetFeatureCount(),
            "geometry": ogr.GeometryTypeToName(lyr.GetGeomType()),
            "fields": [defn.GetFieldDefn(k).GetName() for k in range(defn.GetFieldCount())][:20],
        }
        try:
            if not lyr.GetFeatureCount():
                raise RuntimeError("empty layer")  # GPX route and track layers report a (0, 0) extent.
            x0, x1, y0, y1 = lyr.GetExtent()
            srs = lyr.GetSpatialRef()
            if srs is not None:
                srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                tr = osr.CoordinateTransformation(srs, wgs)
                (x0, y0, _), (x1, y1, _) = tr.TransformPoint(x0, y0), tr.TransformPoint(x1, y1)
            if -180 <= x0 <= 180 and -90 <= y0 <= 90:
                info["bbox_wgs84"] = [round(v, 6) for v in (x0, y0, x1, y1)]
                boxes.append((x0, y0, x1, y1))
        except RuntimeError:
            pass
        layers.append(info)
    out = {"driver": src.GetDriver().GetName(), "layers": layers}
    if boxes:
        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        out["centre_lonlat"] = [round((x0 + x1) / 2, 6), round((y0 + y1) / 2, 6)]
    return out


def analyse(path: str, deep: bool = False, place: bool = True) -> dict:
    p = resolve_path(path)
    out: dict = {"file": str(p), "size_mb": round(p.stat().st_size / 1e6, 2) if p.is_file() else None}
    meta: dict = {}
    if p.is_file() and p.suffix.lower() not in sniff_mod.LIDAR_EXT:
        try:
            meta = read_metadata(p)
        except Exception as exc:  # Metadata is optional; keep going without it.
            out["metadata_error"] = f"{type(exc).__name__}: {exc}"
    s = sniff_mod.sniff(p, meta)
    out["type"] = s
    if meta:
        out["camera_metadata"] = meta
    mod = s["modality"]
    lat = lon = None
    when = meta.get("capture_utc")

    if mod == "lidar":
        from .lidar import analyse as lidar_analyse

        la = lidar_analyse(p)
        out["lidar"] = la
        hd = la["header"]
        try:
            from pyproj import CRS, Transformer

            from .lidar import read_header

            wkt = read_header(p).get("crs_wkt")
            src = CRS.from_wkt(wkt) if wkt else CRS.from_epsg(hd["epsg"]) if hd.get("epsg") else None
            if src is not None and src.is_compound:
                src = src.sub_crs_list[0]
            if src is not None:
                la["header"]["crs"] = src.name
            if src:
                b = hd["bounds"]
                tr = Transformer.from_crs(src, 4326, always_xy=True)
                lon, lat = tr.transform((b[0] + b[3]) / 2, (b[1] + b[4]) / 2)
        except Exception:  # Unknown or compound CRS: no place lookup.
            pass
    elif mod == "hyperspectral" and _is_emit(p):
        from . import emit

        dsc = emit.describe(p)
        lon, lat = dsc["center_lonlat"]
        when = when or dsc["time_coverage_start"]
        wl = [float(w) if g else None for w, g in zip(dsc["wavelengths"], dsc["good"], strict=False)]
        out["raster"] = {
            "driver": "EMIT NetCDF",
            "size": dsc["shape"][1::-1],
            "bands": dsc["shape"][2],
            "crs": "lat/lon arrays (EPSG:4326)",
            "pixel_size_m": 60,
            "bbox_wgs84": [round(v, 5) for v in dsc["bbox_wgs84"]],
            "extent_km": [round(dsc["shape"][1] * 0.06, 1), round(dsc["shape"][0] * 0.06, 1)],
            "wavelengths_nm": [round(w, 1) for w in dsc["wavelengths"]],
            "acquired": dsc["time_coverage_start"],
        }
        arr = emit.sample(p, 160)
        out["spectral"] = analysis.spectral_indices(arr, wl)
        out["spectral"]["absorption"] = analysis.spectrum_features(arr, wl)
    elif mod not in ("video", "point_cloud_other", "unknown") or s.get("raster"):
        from .raster import band_wavelengths, info, open_raster, pixel_size_m, read_sample

        try:
            ri = info(p)
            out["raster"] = ri
            ds = open_raster(p)
        except Exception as exc:
            out["raster_error"] = f"{type(exc).__name__}: {exc}"
            ds = None
        if ds is not None:
            if ri.get("center_lonlat"):
                lon, lat = ri["center_lonlat"]
            wl = band_wavelengths(ds, p)
            if mod in ("multispectral", "hyperspectral"):
                # Hyperspectral: nearest sampling, so that each sample is a measured
                # spectrum (averaging skips no-data pixels band by band and
                # mixes saturated and unsaturated pixels unevenly).
                arr, fill = analysis.mask_fill(
                    read_sample(ds, 512 if mod == "multispectral" else 192, nearest=mod == "hyperspectral")
                )
                # ENVI headers may declare the integer scaling of reflectance.
                try:
                    rsf = float((ds.GetMetadata("ENVI") or {}).get("reflectance_scale_factor") or 0)
                except ValueError:
                    rsf = 0.0
                if rsf > 1:
                    arr = arr / rsf
                out["spectral"] = analysis.spectral_indices(arr, wl)
                if rsf > 1:
                    out["spectral"]["notes"].append(f"Values divided by the header's reflectance scale factor ({rsf:g}).")
                if p.suffix.lower() == ".hyspex" or (
                    "_raw" in p.stem.lower() and arr.dtype.kind in "f" and ri.get("dtype", "").startswith("UInt")
                ):
                    # Raw detector counts: the response falls in the NIR, so
                    # ratios such as NDVI are not physical (green canopy reads
                    # as negative NDVI).
                    out["spectral"]["indices"] = {}
                    out["spectral"]["fractions"] = {}
                    out["spectral"]["notes"].insert(
                        0,
                        "Raw detector counts (not radiance or reflectance): indices and cover fractions withheld. "
                        "Use the radiometrically calibrated or reflectance product.",
                    )
                if fill > 0.001:
                    out["spectral"]["notes"].insert(
                        0,
                        f"{fill:.1%} of sampled pixels have a flat spectrum (undeclared fill or outside the footprint): excluded.",
                    )
                    out["spectral"]["fill_fraction"] = round(fill, 3)
                sat = analysis.saturation_report(arr, wl)
                if sat:
                    out["spectral"]["saturation"] = sat
                    out["spectral"]["notes"].insert(
                        0,
                        f"{sat['bands']} bands ({', '.join(sat['ranges_nm'])} nm) are missing inside valid spectra, "
                        f"up to {sat['worst_share']:.0%} of pixels at {sat['worst_band_nm']} nm: saturation or a capped "
                        f"value written as no-data. Only {sat['complete_spectra_share']:.0%} of spectra are complete.",
                    )
                if mod == "hyperspectral":
                    out["spectral"]["absorption"] = analysis.spectrum_features(arr, wl)
            elif mod in ("thermal_radiometric",) and ds.RasterCount == 1:
                out["thermal"] = analysis.thermal_stats(read_sample(ds, 512)[0])
            elif mod == "thermal_radiometric":
                from .thermal import radiometric

                rad = radiometric(p, meta)
                if rad.get("status") == "ok":
                    out["thermal"] = analysis.thermal_stats(rad["celsius"].astype(np.float32), "degC")
                    out["thermal"]["source"] = "FLIR raw counts + Planck constants"
                else:
                    out["thermal"] = {"status": rad["status"]}
            elif mod in ("sar", "sar_complex"):
                out["sar"] = analysis.sar_stats(read_sample(ds, 1024)[0])
            elif mod == "dem":
                a = read_sample(ds, 768, nearest=True)[0]
                px = pixel_size_m(ds)
                height = bool(
                    re.search(
                        r"(_MNH_|\bCHM\b|_CHM|nDSM|canopy.?height|height above ground)", f"{p.name} {s.get('sensor', '')}", re.I
                    )
                )
                out["dem"] = analysis.dem_stats(a, px * ds.RasterXSize / a.shape[1] if px else None, height_model=height)
            if ds.RasterCount >= 3 and ds.GetRasterBand(1).DataType == 1 and mod not in ("multispectral", "hyperspectral"):
                rgb = np.moveaxis(np.nan_to_num(read_sample(ds, 512, [1, 2, 3]), nan=0), 0, -1).astype(np.uint8)
                out["visual_cues"] = analysis.rgb_cues(rgb)

    if mod == "unknown" and p.is_file():
        vec = vector_summary(p)
        if vec:
            out["vector"] = vec
            out["type"] = {**s, "modality": "vector", "confidence": 0.9, "evidence": [f"OGR {vec['driver']} vector data"]}
            mod = "vector"
            if vec.get("centre_lonlat"):
                lon, lat = vec["centre_lonlat"]
                out["location_source"] = "centre of the vector extent"
    if lat is None and meta.get("lat") is not None and meta.get("lon") is not None:
        lat, lon = meta["lat"], meta["lon"]
        out["location_source"] = "EXIF GPS of the camera (the photographed scene can be up to several km away for distant views)"
    elif lat is not None:
        out["location_source"] = "georeferencing of the data (scene centre)"
    if lat is not None and place:
        from .context import plan
        from .places import name_place
        from .tiles import tiles_for

        try:
            out["place"] = name_place(lat, lon)
        except Exception as exc:
            out["place_error"] = f"{type(exc).__name__}: {exc}"
        out["tiles"] = tiles_for(lat, lon)
        try:
            from . import alphaearth

            if alphaearth.files_at(lon, lat):
                out["embedding_profile"] = alphaearth.profile(lon, lat)
        except Exception as exc:  # Optional context: never break the report.
            out["embedding_error"] = f"{type(exc).__name__}: {exc}"
        iso = (out.get("place", {}).get("country") or {}).get("ISO_A2")
        names = [x["name"] for x in out.get("place", {}).get("nearest_places", [])[:1]]
        themes = {
            "lidar": ["overview", "buildings", "infrastructure"],
            "sar": ["overview", "maritime", "infrastructure"],
            "thermal_radiometric": ["overview", "energy", "industry", "fires"],
            "hyperspectral": ["overview", "industry", "agriculture", "landcover"],
            "multispectral": ["overview", "landuse", "agriculture", "landcover"],
            "dem": ["overview", "elevation"],
        }.get(mod, ["overview", "landuse", "infrastructure"])
        if when:
            themes.append("news")
        radius = 1500
        ext = (out.get("raster") or {}).get("extent_km")
        if ext:
            radius = int(min(max(ext) * 500, 20000))
        cp = plan(lat, lon, radius, when, themes, iso, names[0] if names else None, mod)
        out["context_requests"] = cp["requests"]
        try:
            from .catalog import near

            out["local_data"] = near(lat, lon, max(radius / 1000, 2), 15)
        except Exception as exc:
            out["local_data"] = {"status": f"catalogue unavailable: {exc}"}
    if not when and p.is_file():
        from .raster import envi_header_time

        hdr_when, hdr_basis = envi_header_time(p)
        if hdr_when:
            when = hdr_when
            out["capture_utc_basis"] = hdr_basis
    if lat is not None and not when and meta.get("datetime_original"):
        when, basis = _local_to_utc(str(meta["datetime_original"]), out.get("place") or {})
        if basis:
            out["capture_utc_basis"] = basis
    if lat is not None and when:
        from .sun import sun_position

        sp = sun_position(lat, lon, datetime.fromisoformat(str(when).replace("Z", "+00:00")))
        out["sun_at_capture"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in sp.items()}
        if sp["elevation_deg"] < -6:
            out["sun_at_capture"]["check"] = "Sun below civil twilight: a daylit image contradicts the time or place."
    if deep:
        from . import models

        if mod in ("ground_photo", "panorama_360"):
            out["geoclip"] = models.geoclip_predict(p)
            from .photo import ocr

            out["ocr"] = ocr(p, lat=lat, lon=lon)
        if mod in ("ground_photo", "aerial_photo", "aerial_or_satellite_rgb"):
            out["detections"] = models.yolo_detect(p, overhead=mod != "ground_photo")
    if when:
        out["capture_utc"] = str(when)
    out["next_steps"] = _next_steps(mod, lat is not None, bool(when))
    return json.loads(json.dumps(out, default=_jsonable))


def _next_steps(mod: str, located: bool, timed: bool) -> list[str]:
    steps = ["Look at the picture: call view_image (it renders non-visual data as an interpretable image)."]
    if not located:
        steps.append(
            "No location: reason from visual clues (resource geovision://clues), OCR text (read_text), "
            "optional GeoCLIP prior (deep=true), then test candidates with name_place and sun_check."
        )
    else:
        steps.append("Run the context_requests your environment allows (OSM, Wikidata, news) to name what is visible.")
    if mod in ("hyperspectral",):
        steps.append("Identify materials: spectral_match on pixels of interest (local spectral library).")
    if mod in ("aerial_photo", "aerial_or_satellite_rgb", "ground_photo") and located:
        steps.append("Pin a drone or air frame on a local orthophoto: locate_in_reference (references in local_data).")
    if not timed:
        steps.append("No capture time: estimate it from shadows (sun_check with shadow azimuth/ratio) and vegetation phenology.")
    steps.append("State the confidence of each conclusion and which evidence supports it.")
    return steps


def _local_to_utc(dto: str, place: dict) -> tuple[str | None, str | None]:
    """Convert a camera's local time to UTC from the place's time zone.

    The GeoNames IANA zone of the nearest locality gives the exact offset,
    daylight saving included; the Natural Earth layer only the standard one.
    """
    try:
        local = datetime.strptime(dto[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None, None
    tzname = (place.get("geonames") or {}).get("timezone")
    if tzname:
        try:
            from zoneinfo import ZoneInfo

            aware = local.replace(tzinfo=ZoneInfo(tzname))
            off = aware.utcoffset().total_seconds() / 3600
            return (
                aware.astimezone(timezone.utc).isoformat(),
                f"Local camera time in {tzname} (UTC{off:+g} on that date, daylight saving included); "
                "wrong if the camera clock was not set to local time.",
            )
        except Exception:
            pass
    tz = place.get("time_zone")
    if tz and tz.get("zone") is not None:
        return (
            (local - timedelta(hours=tz["zone"])).isoformat() + "+00:00",
            f"Local camera time minus the standard offset UTC{tz['zone']:+g} of the time-zone layer; "
            "one hour off if daylight saving applied, and wrong if the camera clock was not set to local time.",
        )
    return None, None


def to_markdown(rep: dict) -> str:
    """Compact Markdown rendering of a report for the LLM."""
    t = rep["type"]
    lines = [
        f"# geovision: {Path(rep['file']).name}",
        f"**Type:** {t['modality']} | platform: {t['platform']} | confidence {t['confidence']:.2f}"
        + (f" | sensor: {t['sensor']}" if t.get("sensor") else "")
        + (f" | view: {t['view']}" if t.get("view") else ""),
        "Evidence: " + "; ".join(t["evidence"]),
    ]
    pl = rep.get("place")
    if pl:
        c = pl.get("country") or {}
        a1 = pl.get("admin1") or {}
        g = pl.get("gadm") or {}
        finer = ", ".join(v["name"] for k, v in g.items() if k.startswith("level_") and v.get("name"))
        lines.append(
            f"\n## Where\n{pl['lat']:.5f}, {pl['lon']:.5f} ({rep.get('location_source', '')})\n"
            f"{c.get('NAME_EN', '?')} ({c.get('ISO_A2', '?')}, wikidata {c.get('WIKIDATAID', '-')}) > "
            f"{a1.get('name', '?')} [{a1.get('type_en', '')}, {a1.get('region', '')}, wikidata {a1.get('wikidataid', '-')}]"
            + (f"\nGADM: {finer} (non-commercial licence)" if finer else "")
        )
        ep = rep.get("embedding_profile")
        if ep:
            steps = ", ".join(f"{x['from']}-{x['to']} {x['change']}" for x in ep["change_year_to_year"])
            lines.append(
                f"AlphaEarth embeddings (local, {ep['years'][0]}-{ep['years'][-1]}): year-to-year change at the "
                f"centre {steps}. More: embedding_context(similar|change)."
            )
        near_ = pl.get("nearest_places") or []
        if near_:
            lines.append(
                "Nearest towns: " + "; ".join(f"{x['name']} {x['distance']} {x['direction_from_point']}" for x in near_[:5])
            )
        ph = pl.get("physical") or {}
        bits = [f"on land: {ph.get('on_land')}", f"coast {ph.get('distance_to_coast')}"]
        if ph.get("named_regions"):
            bits.append("regions: " + ", ".join(ph["named_regions"]))
        if ph.get("rivers_within_50km"):
            bits.append("rivers: " + ", ".join(ph["rivers_within_50km"][:3]))
        lines.append("Physical: " + "; ".join(bits))
    elif "place_error" in rep:
        lines.append(f"\n## Where\nplace lookup failed: {rep['place_error']}")
    else:
        lines.append("\n## Where\nNo coordinates in the file: geolocate from content.")
    meta = rep.get("camera_metadata") or {}
    if rep.get("capture_utc") or meta.get("datetime_original"):
        lines.append(
            f"\n## When\ncapture: {rep.get('capture_utc') or str(meta.get('datetime_original')) + ' (local, offset unknown)'}"
        )
        if rep.get("capture_utc_basis"):
            lines.append(f"Basis: {rep['capture_utc_basis']}")
        if meta.get("clock_warning"):
            lines.append(f"Warning: {meta['clock_warning']}")
    if rep.get("sun_at_capture"):
        s = rep["sun_at_capture"]
        lines.append(
            f"Sun: elevation {s['elevation_deg']} deg, azimuth {s['azimuth_deg']} deg, shadows toward {s['shadow_azimuth_deg']} deg, "
            f"shadow/height {s.get('shadow_ratio')}" + (f". {s['check']}" if s.get("check") else "")
        )
    if meta:
        cam = {
            k: meta[k]
            for k in (
                "make",
                "model",
                "focal_mm",
                "focal_35mm",
                "relative_alt_m",
                "gimbal_pitch",
                "gimbal_yaw",
                "gps_img_direction",
                "band_name",
                "central_wavelength_nm",
            )
            if k in meta
        }
        if cam:
            lines.append("\n## Camera\n" + json.dumps(cam))
        if meta.get("footprint"):
            lines.append("Footprint: " + json.dumps(meta["footprint"]))
    if rep.get("raster"):
        r = rep["raster"]
        lines.append(
            "\n## Raster\n"
            + json.dumps(
                {
                    k: r[k]
                    for k in ("driver", "size", "bands", "dtype", "crs", "pixel_size_m", "extent_km", "bbox_wgs84")
                    if k in r
                }
            )
        )
        if r.get("wavelengths_nm"):
            w = [x for x in r["wavelengths_nm"] if x]
            lines.append(f"Wavelengths: {len(w)} bands, {min(w):.0f}-{max(w):.0f} nm")
    for key in ("spectral", "thermal", "sar", "dem", "lidar", "visual_cues", "ocr", "geoclip", "detections"):
        if rep.get(key):
            lines.append(f"\n## {key.replace('_', ' ').title()}\n```json\n{json.dumps(rep[key], indent=0)[:3000]}\n```")
    if rep.get("local_data", {}).get("hits"):
        lines.append("\n## Local data covering the place")
        for h in rep["local_data"]["hits"][:12]:
            lines.append(f"- {h['kind']}: {h['path']}" + (f" [{h['layer']}]" if h.get("layer") else ""))
    if rep.get("context_requests"):
        lines.append("\n## Context requests (not run: run what your environment allows)")
        for q in rep["context_requests"]:
            lines.append(f"- **{q['theme']}**: {q['source']}: {q['why']}")
        lines.append("Call context_plan(lat, lon, themes=...) for the full query texts.")
    lines.append("\n## Next steps\n" + "\n".join(f"- {s}" for s in rep["next_steps"]))
    return "\n".join(lines)
