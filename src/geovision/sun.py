"""Solar geometry for chronolocation and shadow checks.

Implements the NOAA solar position equations (after Meeus, Astronomical
Algorithms), accurate to about 0.01 degree between 1800 and 2100, which is far
better than any shadow measured in an image.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone


def _julian_day(dt: datetime) -> float:
    dt = dt.astimezone(timezone.utc)
    y, m = dt.year, dt.month
    d = dt.day + (dt.hour + (dt.minute + (dt.second + dt.microsecond / 1e6) / 60) / 60) / 24
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + b - 1524.5


def sun_position(lat: float, lon: float, when: datetime) -> dict:
    """Return solar elevation and azimuth (degrees, azimuth clockwise from north).

    The elevation includes an approximate atmospheric refraction correction.
    ``when`` must be timezone-aware; naive datetimes are taken as UTC.
    """
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    jc = (_julian_day(when) - 2451545.0) / 36525.0
    l0 = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360
    m = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    e = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    mr = math.radians(m)
    c = (
        math.sin(mr) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + math.sin(2 * mr) * (0.019993 - 0.000101 * jc)
        + math.sin(3 * mr) * 0.000289
    )
    true_long = l0 + c
    omega = 125.04 - 1934.136 * jc
    app_long = true_long - 0.00569 - 0.00478 * math.sin(math.radians(omega))
    eps0 = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
    eps = eps0 + 0.00256 * math.cos(math.radians(omega))
    decl = math.degrees(math.asin(math.sin(math.radians(eps)) * math.sin(math.radians(app_long))))
    y = math.tan(math.radians(eps / 2)) ** 2
    l0r = math.radians(l0)
    eq_time = 4 * math.degrees(
        y * math.sin(2 * l0r)
        - 2 * e * math.sin(mr)
        + 4 * e * y * math.sin(mr) * math.cos(2 * l0r)
        - 0.5 * y * y * math.sin(4 * l0r)
        - 1.25 * e * e * math.sin(2 * mr)
    )
    utc = when.astimezone(timezone.utc)
    minutes = utc.hour * 60 + utc.minute + utc.second / 60
    true_solar = (minutes + eq_time + 4 * lon) % 1440
    hour_angle = true_solar / 4 - 180 if true_solar >= 0 else true_solar / 4 + 180
    latr, declr, har = map(math.radians, (lat, decl, hour_angle))
    cos_zen = math.sin(latr) * math.sin(declr) + math.cos(latr) * math.cos(declr) * math.cos(har)
    cos_zen = max(-1.0, min(1.0, cos_zen))
    zen = math.degrees(math.acos(cos_zen))
    elev = 90 - zen
    if elev > 85:
        refr = 0.0
    elif elev > 5:
        te = math.tan(math.radians(elev))
        refr = 58.1 / te - 0.07 / te**3 + 0.000086 / te**5
    elif elev > -0.575:
        refr = 1735 + elev * (-518.2 + elev * (103.4 + elev * (-12.79 + elev * 0.711)))
    else:
        refr = -20.772 / math.tan(math.radians(elev))
    elev += refr / 3600
    denom = math.cos(latr) * math.sin(math.radians(zen))
    if abs(denom) < 1e-9:
        az = 180.0 if lat > decl else 0.0
    else:
        cos_az = (math.sin(latr) * math.cos(math.radians(zen)) - math.sin(declr)) / denom
        cos_az = max(-1.0, min(1.0, cos_az))
        az = math.degrees(math.acos(cos_az))
        az = (az + 180) % 360 if hour_angle > 0 else (540 - az) % 360
    solar_noon_utc_min = 720 - 4 * lon - eq_time
    return {
        "elevation_deg": elev,
        "azimuth_deg": az,
        "declination_deg": decl,
        "equation_of_time_min": eq_time,
        "solar_noon_utc": (
            datetime(utc.year, utc.month, utc.day, tzinfo=timezone.utc) + timedelta(minutes=solar_noon_utc_min)
        ).strftime("%H:%M"),
        "shadow_azimuth_deg": (az + 180) % 360,
        "shadow_ratio": (1 / math.tan(math.radians(elev))) if elev > 0.5 else None,
    }


def match_shadow(
    lat: float,
    lon: float,
    day: datetime,
    shadow_azimuth: float | None = None,
    shadow_ratio: float | None = None,
    step_min: int = 5,
) -> list[dict]:
    """Find times of a day (UTC) whose sun matches an observed shadow.

    ``shadow_azimuth`` is the direction the shadow points to (degrees from
    north); ``shadow_ratio`` is shadow length / object height. Returns the
    best matches, sorted by a combined angular/ratio misfit.
    """
    base = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    hits = []
    for k in range(0, 1440, step_min):
        t = base + timedelta(minutes=k)
        sp = sun_position(lat, lon, t)
        if sp["elevation_deg"] <= 0.5:
            continue
        cost = 0.0
        if shadow_azimuth is not None:
            d = abs((sp["shadow_azimuth_deg"] - shadow_azimuth + 180) % 360 - 180)
            cost += d / 10.0
        if shadow_ratio is not None and sp["shadow_ratio"]:
            cost += abs(math.log(sp["shadow_ratio"] / shadow_ratio)) * 10
        hits.append((cost, t, sp))
    hits.sort(key=lambda h: h[0])
    out = []
    for cost, t, sp in hits[:5]:
        out.append(
            {
                "utc": t.strftime("%Y-%m-%d %H:%M"),
                "misfit": round(cost, 2),
                "sun_elevation": round(sp["elevation_deg"], 1),
                "shadow_azimuth": round(sp["shadow_azimuth_deg"], 1),
                "shadow_ratio": round(sp["shadow_ratio"], 2) if sp["shadow_ratio"] else None,
            }
        )
    return out


def hemisphere_from_noon_shadow(shadow_azimuth: float) -> str:
    """Interpret a shadow seen near local solar noon."""
    a = shadow_azimuth % 360
    if a > 270 or a < 90:
        return "Shadow points north near noon: sun in the south, so the place is north of the subsolar latitude (northern mid/high latitudes most of the year)."
    return "Shadow points south near noon: sun in the north, so the place is south of the subsolar latitude (southern hemisphere, or the tropics in local summer)."
