"""Radiometric thermal JPEGs (FLIR and FLIR-core DJI cameras).

The raw sensor counts are pulled out with ExifTool (``-RawThermalImage``)
and converted to temperature with the camera's Planck constants:

    T = B / ln(R1 / (R2 * (S + O)) + F)

corrected for emissivity and reflected apparent temperature, after
Tattersall's Thermimage (R) and the ExifTool FLIR tag documentation.
DJI R-JPEGs from the H20T/M30T/M3T family use another format and need DJI's
Thermal SDK (``dji_irp``); that case is reported, not guessed.
"""

from __future__ import annotations

import io
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from .util import which


def raw_thermal(path: Path) -> np.ndarray | None:
    exe = which("exiftool")
    if not exe:
        return None
    res = subprocess.run([exe, "-b", "-RawThermalImage", str(path)], capture_output=True, timeout=60)
    blob = res.stdout
    if not blob:
        return None
    if blob[:4] == b"\x89PNG":
        im = np.array(PILImage.open(io.BytesIO(blob)))
        # FLIR stores PNG raw data byte-swapped.
        return im.byteswap().astype(np.float64) if im.dtype == np.uint16 else im.astype(np.float64)
    return None


def to_celsius(raw: np.ndarray, planck: dict) -> np.ndarray:
    r1, r2, b, f, o = (planck.get(k) for k in ("PlanckR1", "PlanckR2", "PlanckB", "PlanckF", "PlanckO"))
    if None in (r1, r2, b, f, o):
        raise ValueError("Incomplete Planck constants in the file.")
    e = planck.get("Emissivity") or 0.95
    trefl = (planck.get("ReflectedApparentTemperature") or 20.0) + 273.15
    raw_refl = r1 / (r2 * (math.exp(b / trefl) - f)) - o
    raw_obj = (raw - (1 - e) * raw_refl) / e
    with np.errstate(divide="ignore", invalid="ignore"):
        t = b / np.log(r1 / (r2 * (raw_obj + o)) + f) - 273.15
    return t


def radiometric(path: Path, meta: dict) -> dict:
    planck = meta.get("planck")
    if not planck:
        if not which("exiftool"):
            return {
                "status": "ExifTool is not installed: radiometric data cannot be read. Ask the user to run `sudo apt install libimage-exiftool-perl`."
            }
        return {
            "status": "No FLIR Planck constants. DJI H20T/M30T/M3T R-JPEGs need DJI Thermal SDK (dji_irp) to decode; values in the visible JPEG are a palette, not temperatures."
        }
    raw = raw_thermal(path)
    if raw is None:
        return {"status": "Planck constants present but no RawThermalImage could be extracted."}
    t = to_celsius(raw, planck)
    return {"status": "ok", "celsius": t, "planck": planck}
