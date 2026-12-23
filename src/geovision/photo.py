"""Ground-photo cues: text and script on signs, language and country hints."""

from __future__ import annotations

import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

from .util import load_data, which


def _confident_lines(tsv: str, min_conf: float = 60) -> str:
    """Words Tesseract is confident about, grouped by line (words on different signs never join)."""
    lines: dict = {}
    for row in tsv.splitlines()[1:]:
        f = row.split("\t")
        if len(f) < 12 or not f[11].strip():
            continue
        try:
            conf = float(f[10])
        except ValueError:
            continue
        word = f[11].strip()
        if conf < min_conf or sum(ch.isalnum() for ch in word) < 2:
            continue
        lines.setdefault((f[2], f[3], f[4]), []).append(word)
    return "\n".join(" ".join(ws) for ws in lines.values())


def ocr(path: Path, langs: str | None = None, timeout: int = 90, lat: float | None = None, lon: float | None = None) -> dict:
    """Run Tesseract (if installed); return text, script detection and GeoNames places named in it."""
    exe = which("tesseract")
    if not exe:
        return {"status": "tesseract not installed (sudo apt install tesseract-ocr tesseract-ocr-all, or chosen language packs)."}
    out: dict = {}
    try:
        osd = subprocess.run([exe, str(path), "-", "--psm", "0"], capture_output=True, text=True, timeout=timeout)
        for line in osd.stdout.splitlines():
            if line.startswith(("Script:", "Script confidence:", "Orientation in degrees:")):
                k, v = line.split(":", 1)
                out[k.strip().lower().replace(" ", "_")] = v.strip()
    except subprocess.SubprocessError:
        pass
    if not langs:
        avail = subprocess.run([exe, "--list-langs"], capture_output=True, text=True).stdout.split()[1:]
        prefer = ["eng", "fra", "deu", "spa", "por", "ita", "rus", "ara", "hin", "chi_sim", "jpn", "kor", "tha"]
        langs = "+".join([lg for lg in prefer if lg in avail][:6]) or "eng"
    res = subprocess.run(
        [exe, str(path), "-", "-l", langs, "--psm", "11", "tsv"], capture_output=True, text=True, timeout=timeout
    )
    text = _confident_lines(res.stdout)
    out["languages_tried"] = langs
    out["text"] = text[:2000]
    out.update(script_hints(text))
    if text:
        from .geonames_names import match_text, names_path

        if names_path().exists():
            out["place_names"] = match_text(text, lat, lon, k=10)
    return out


def script_hints(text: str) -> dict:
    """Unicode scripts and diacritics in a text, mapped to candidate countries."""
    kb = load_data("geoclues.json")
    scripts: Counter = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        for key in kb["scripts"]:
            if name.startswith(key) or (key == "CJK" and "CJK UNIFIED" in name):
                scripts[key] += 1
                break
        else:
            if name.startswith("LATIN"):
                scripts["LATIN"] += 1
    hints = {s: kb["scripts"].get(s, ["many countries"]) for s, _ in scripts.most_common(3)}
    dia = []
    low = text.lower()
    for chars, countries in kb["latin_diacritics"].items():
        found = [c for c in chars.split() if c in low]
        if found:
            dia.append({"letters": "".join(found), "countries": countries})
    return {"scripts": dict(scripts.most_common(5)), "script_country_hints": hints, "diacritic_hints": dia[:6]}
