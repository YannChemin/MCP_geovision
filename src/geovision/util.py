"""Shared helpers: data files, configuration, small formatting utilities."""

from __future__ import annotations

import json
import math
import os
import shutil
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).with_name("data")
CACHE_DIR = Path(os.environ.get("GEOVISION_CACHE", Path.home() / ".cache" / "geovision"))


@lru_cache(maxsize=None)
def load_data(name: str) -> dict:
    """Load one of the bundled JSON knowledge files."""
    with open(DATA_DIR / name, encoding="utf-8") as fh:
        return json.load(fh)


def env_paths(var: str, default: list[Path]) -> list[Path]:
    """Read a colon-separated list of paths from the environment."""
    raw = os.environ.get(var)
    if not raw:
        return [p for p in default if p.exists()]
    return [Path(p).expanduser() for p in raw.split(":") if p]


def natural_earth_dir() -> Path:
    return Path(os.environ.get("GEOVISION_NATURAL_EARTH", Path.home() / "GISDATA" / "NaturalEarth"))


def geonames_dir() -> Path:
    return Path(os.environ.get("GEOVISION_GEONAMES", Path.home() / "GISDATA" / "GeoNames"))


def mm_slot(slot: str, name: str, done: int, total: int, detail: str, state: str = "running") -> None:
    """Write a MetaMonitor progress slot; best effort, never raises.

    MetaMonitor: https://github.com/YannChemin/MetaMonitor
    """
    import json
    import tempfile

    try:
        spool = Path(
            os.environ.get("METAMONITOR_SPOOL")
            or Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "metamonitor" / "slots"
        )
        spool.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": name,
            "percent": round(100 * done / max(total, 1), 1),
            "detail": detail[:120],
            "state": state,
            "pid": os.getpid(),
        }
        fd, tmp = tempfile.mkstemp(prefix=f".{slot}", dir=spool)
        with os.fdopen(fd, "w") as fh:
            json.dump(payload, fh)
        os.replace(tmp, spool / slot)
    except OSError:
        pass


def gadm_path() -> Path:
    return Path(os.environ.get("GEOVISION_GADM", Path.home() / "GISDATA" / "GADM" / "gadm_410-levels.gpkg"))


def models_dir() -> Path:
    return Path(os.environ.get("GEOVISION_MODELS", Path.home() / "models"))


def which(cmd: str) -> str | None:
    """Find a program on PATH, then in ~/.local/bin (user builds such as PDAL)."""
    return shutil.which(cmd) or shutil.which(cmd, path=str(Path.home() / ".local" / "bin"))


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def compass(deg: float) -> str:
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return names[int((deg % 360) / 22.5 + 0.5) % 16]


def fmt_dist(m: float) -> str:
    return f"{m:.0f} m" if m < 1000 else f"{m / 1000:.1f} km"


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)


def resolve_path(path: str) -> Path:
    """Expand and check an input path; fail loudly when it is missing.

    A ``grass:<GISDBASE>/<project>/<mapset>/<map>`` name is read through GRASS
    and returns the cached export (whole map, reduced to a bounded size; use the
    ``grass_map`` tool for a window or a resolution).
    """
    if str(path).startswith("grass:"):
        from .grass_io import export

        return export(path)
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"No such file or directory: {p}")
    return p
