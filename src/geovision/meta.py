"""Camera metadata: EXIF, XMP (drone and multispectral tags), GPS, footprint.

ExifTool is used when installed (it knows every maker note, FLIR and DJI
thermal blocks included); otherwise EXIF comes from exifread and XMP from the
raw XMP packet embedded in the file.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .util import which

_XMP_ATTR = re.compile(r"([A-Za-z][\w\-]*):([A-Za-z][\w\-]*)=\"([^\"]*)\"")
_XMP_ELEM = re.compile(r"<([A-Za-z][\w\-]*):([A-Za-z][\w\-]*)>([^<]+)</\1:\2>")


def read_xmp(path: Path, max_bytes: int = 4_000_000) -> dict:
    """Extract XMP key/values (``prefix:Name``) from the raw file bytes."""
    with open(path, "rb") as fh:
        blob = fh.read(max_bytes)
    out: dict[str, str] = {}
    start = blob.find(b"<x:xmpmeta")
    while start != -1:
        end = blob.find(b"</x:xmpmeta>", start)
        if end == -1:
            break
        text = blob[start : end + 12].decode("utf-8", "replace")
        for ns, key, val in _XMP_ATTR.findall(text):
            if ns not in ("xmlns", "x", "rdf"):
                out.setdefault(f"{ns}:{key}", val)
        for ns, key, val in _XMP_ELEM.findall(text):
            out.setdefault(f"{ns}:{key}", val.strip())
        start = blob.find(b"<x:xmpmeta", end)
    return out


def _ratio(v) -> float:
    try:
        return float(v.num) / float(v.den) if v.den else 0.0
    except AttributeError:
        return float(v)


def _dms(vals, ref: str) -> float | None:
    try:
        d, m, s = (_ratio(x) for x in vals)
    except (TypeError, ValueError):
        return None
    deg = d + m / 60 + s / 3600
    return -deg if ref in ("S", "W") else deg


def _exiftool(path: Path) -> dict | None:
    exe = which("exiftool")
    if not exe:
        return None
    try:
        res = subprocess.run(
            [exe, "-j", "-n", "-G1", "-a", "-api", "LargeFileSupport=1", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return json.loads(res.stdout)[0] if res.stdout.strip() else None
    except (subprocess.SubprocessError, json.JSONDecodeError, IndexError):
        return None


def _exifread(path: Path) -> dict:
    import logging

    import exifread

    logging.getLogger("exifread").setLevel(logging.CRITICAL)

    with open(path, "rb") as fh:
        tags = exifread.process_file(fh, details=False)
    return {k: v for k, v in tags.items() if "Thumbnail" not in k}


def _first(d: dict, *keys):
    for k in keys:
        for kk, vv in d.items():
            if kk == k or kk.endswith(":" + k) or kk.endswith(" " + k):
                if vv not in (None, ""):
                    return vv
    return None


def _signed(et: dict, tag: str, negative_ref: str) -> float | None:
    """Read a signed GPS value from exiftool output, honouring its Ref tag."""
    comp = et.get("Composite:" + tag)
    if comp not in (None, ""):
        return _num(comp)
    v = _num(_first(et, tag))
    ref = _first(et, tag + "Ref")
    if v is not None and ref is not None and str(ref).strip().upper().startswith(negative_ref):
        v = -abs(v)
    return v


def _num(v) -> float | None:
    if v is None:
        return None
    s = str(v).replace("+", "").strip().split()[0] if str(v).strip() else ""
    if re.fullmatch(r"-?\d+(\.\d+)?/\d+(\.\d+)?", s):
        a, b = s.split("/")
        return float(a) / float(b) if float(b) else None
    try:
        return float(s)
    except ValueError:
        try:
            return _ratio(v.values[0])
        except (AttributeError, IndexError, TypeError):
            return None


def read_metadata(path: Path) -> dict:
    """Return a normalised metadata dict plus the raw tag dictionaries."""
    et = _exiftool(path)
    raw: dict = {}
    if et is None:
        try:
            raw = _exifread(path)
        except Exception:  # Not an EXIF-capable file.
            raw = {}
    xmp = read_xmp(path)
    # The raw XMP scan also catches packets exiftool skips (e.g. after the JPEG end).
    src = {**xmp, **et} if et is not None else {**{k: str(v) for k, v in raw.items()}, **xmp}
    m: dict = {"source": "exiftool" if et else "exifread+xmp", "xmp_keys": len(xmp)}

    m["make"] = _first(src, "Make")
    m["model"] = _first(src, "Model")
    m["software"] = _first(src, "Software")
    m["lens"] = _first(src, "LensModel", "LensID")
    m["datetime_original"] = _first(src, "DateTimeOriginal", "CreateDate", "DateTime")
    m["offset_time"] = _first(src, "OffsetTimeOriginal", "OffsetTime")
    m["image_width"] = _num(_first(src, "ImageWidth", "ExifImageWidth", "EXIF ExifImageWidth"))
    m["image_height"] = _num(_first(src, "ImageHeight", "ExifImageHeight", "EXIF ExifImageLength"))
    m["focal_mm"] = _num(_first(src, "FocalLength"))
    m["focal_35mm"] = _num(_first(src, "FocalLengthIn35mmFormat", "FocalLengthIn35mmFilm"))
    m["orientation"] = _first(src, "Orientation")

    # GPS.
    if et is not None:
        # The GPS group holds unsigned values with a separate N/S, E/W ref;
        # the Composite group is already signed, so prefer it.
        m["lat"] = _signed(et, "GPSLatitude", "S")
        m["lon"] = _signed(et, "GPSLongitude", "W")
        m["gps_alt_m"] = _signed(et, "GPSAltitude", "1")
        m["gps_img_direction"] = _num(_first(et, "GPSImgDirection"))
    else:
        lat = raw.get("GPS GPSLatitude")
        lon = raw.get("GPS GPSLongitude")
        if lat and lon:
            m["lat"] = _dms(lat.values, str(raw.get("GPS GPSLatitudeRef", "N")))
            m["lon"] = _dms(lon.values, str(raw.get("GPS GPSLongitudeRef", "E")))
        alt = raw.get("GPS GPSAltitude")
        if alt:
            m["gps_alt_m"] = _ratio(alt.values[0])
        d = raw.get("GPS GPSImgDirection")
        if d:
            m["gps_img_direction"] = _ratio(d.values[0])
    gdate = _first(src, "GPSDateStamp")
    gtime = _first(src, "GPSTimeStamp")
    if gdate and gtime:
        m["gps_utc"] = f"{gdate} {gtime}"

    # Drone and gimbal (DJI, Autel, Parrot, MicaSense XMP).
    m["relative_alt_m"] = _num(_first(src, "RelativeAltitude"))
    m["absolute_alt_m"] = _num(_first(src, "AbsoluteAltitude"))
    m["gimbal_pitch"] = _num(_first(src, "GimbalPitchDegree", "CameraPitch", "Pitch"))
    m["gimbal_yaw"] = _num(_first(src, "GimbalYawDegree", "CameraYaw", "FlightYawDegree", "Yaw"))
    m["flight_yaw"] = _num(_first(src, "FlightYawDegree"))
    m["band_name"] = _first(src, "BandName")
    m["central_wavelength_nm"] = _num(_first(src, "CentralWavelength"))
    m["wavelength_fwhm_nm"] = _num(_first(src, "WavelengthFWHM"))
    m["gpano_projection"] = _first(src, "ProjectionType")
    m["thermal_hint"] = bool(
        _first(src, "RawThermalImageType", "PlanckR1", "RawThermalImage", "ThermalData")
        or b"FLIR\x00" in _head(path)
        or b"DJI_THERMAL" in _head(path)
    )
    if et is not None:
        planck = {
            k: _num(_first(et, k))
            for k in (
                "PlanckR1",
                "PlanckR2",
                "PlanckB",
                "PlanckF",
                "PlanckO",
                "Emissivity",
                "ObjectDistance",
                "ReflectedApparentTemperature",
                "AtmosphericTemperature",
                "RelativeHumidity",
            )
        }
        if planck["PlanckR1"]:
            m["planck"] = planck

    m["capture_utc"] = capture_time_utc(m)
    m["clock_warning"] = clock_warning(m.get("datetime_original"))
    m["footprint"] = footprint(m)
    m = {k: v for k, v in m.items() if v not in (None, "", {}, [])}
    m["_raw_tag_count"] = len(et or raw) + len(xmp)
    return m


def _head(path: Path, n: int = 262144) -> bytes:
    try:
        with open(path, "rb") as fh:
            return fh.read(n)
    except OSError:
        return b""


def clock_warning(dto) -> str | None:
    """Flag capture dates that look like an unset or reset camera clock."""
    if not dto:
        return None
    try:
        dt = datetime.strptime(str(dto)[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return "Unparseable date: do not rely on it."
    if (dt.month, dt.day) == (1, 1) and dt.year in (1970, 1980, 2000, 2001, 2002, 2004, 2005, 2010, 2012, 2015, 2016):
        return (
            "1 January of a round year: typical of a camera clock that was never set; verify the date from content (season, sun)."
        )
    if dt.year < 1990 or dt > datetime.now():
        return "Date out of plausible range: camera clock wrong."
    return None


def capture_time_utc(m: dict) -> str | None:
    """Best UTC capture time: GPS time, else local time plus offset."""
    if m.get("gps_utc"):
        g = str(m["gps_utc"]).replace(":", "-", 2)
        try:
            dt = datetime.strptime(g[:19], "%Y-%m-%d %H:%M:%S")
            return dt.replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            pass
    dto = m.get("datetime_original")
    if not dto:
        return None
    try:
        dt = datetime.strptime(str(dto)[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    off = m.get("offset_time")
    if off and re.match(r"^[+-]\d\d:\d\d$", str(off)):
        sign = 1 if str(off)[0] == "+" else -1
        h, mi = int(str(off)[1:3]), int(str(off)[4:6])
        return (dt - sign * timedelta(hours=h, minutes=mi)).replace(tzinfo=timezone.utc).isoformat()
    return None


def footprint(m: dict) -> dict | None:
    """Estimate ground sampling distance and footprint for a drone/aerial frame.

    Uses the 35 mm-equivalent focal length to recover the sensor width. Valid
    for near-nadir frames over flat ground; oblique frames get only the
    look-point offset.
    """
    alt = m.get("relative_alt_m")
    f = m.get("focal_mm")
    f35 = m.get("focal_35mm")
    w = m.get("image_width")
    h = m.get("image_height")
    if not (alt and f and f35 and w and h) or alt <= 0:
        return None
    sensor_w_mm = 36.0 * f / f35
    gsd = sensor_w_mm * alt / (f * w)
    out = {
        "gsd_m": round(gsd, 4),
        "width_m": round(gsd * w, 1),
        "height_m": round(gsd * h, 1),
        "sensor_width_mm": round(sensor_w_mm, 2),
    }
    pitch = m.get("gimbal_pitch")
    if pitch is not None and pitch > -85:
        off_nadir = 90 + pitch
        out["oblique_off_nadir_deg"] = round(off_nadir, 1)
        if off_nadir < 80:
            out["look_point_distance_m"] = round(alt * math.tan(math.radians(off_nadir)), 1)
        out["note"] = "Oblique frame: GSD grows with distance; the figures hold at the image centre only."
    return out
