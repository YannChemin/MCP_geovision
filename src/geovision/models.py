"""Optional deep models, used only when installed with local weights.

Nothing here downloads: every adapter checks for its weights first and
returns installation advice when they are missing.

Adapters:

- GeoCLIP (Vivanco et al., NeurIPS 2023): top-k GPS guesses for a photo,
  through clipcl (OpenCL, a separate package).
- CLIP ViT-L/14 (Radford et al., 2021): zero-shot ranking of any
  descriptions of a photo, through clipcl (OpenCL, a separate package).
- StreetCLIP (Haas et al., 2023): zero-shot country / scene labels,
  through clipcl (OpenCL, a separate package; optional, CC-BY-NC-4.0).
- Delineate Anything field boundaries through delineatecl (OpenCL, a
  separate package; ``delineate.py``).
- IGN FLAIR-HUB land cover of aerial imagery through flairhubcl (OpenCL, a
  separate package; ``flairhub.py``).
- HyperSIGMA hyperspectral features, denoising, clusters and linear probe
  through hscl (OpenCL, a separate package; ``hypersigma.py``).
- YOLO through yolocl (OpenCL, a separate package), including the
  DOTA-trained oriented-box models (planes, ships, storage tanks, vehicles,
  bridges, harbours, sports fields) for overhead imagery. There is no PyTorch
  fallback.

- EarthDial, a second opinion in words on an image (captions, questions,
  object boxes, change between two dates), through edcl (OpenCL, a separate
  package; ``earthdial.py``).
"""

from __future__ import annotations

from pathlib import Path

from . import delineate, earthdial, flairhub, hypersigma
from .util import models_dir

# CLIP, GeoCLIP and StreetCLIP run through clipcl (python3-clipcl), the Python
# module of the libclipcl OpenCL library (sources: ~/dev/clip_opencl). The
# weights live under the models root; clipcl reports what is missing and
# fetches them only on request ('clipcl fetch'). There is no PyTorch
# fallback.
_CLIPCL_ENABLE = (
    "install the clipcl package (sources: https://github.com/YannChemin/clip_opencl), "
    "then fetch the checkpoints once with 'clipcl fetch' (weights go to ~/models)"
)
_CLIPCL_KINDS = {  # kind -> what to run when its weights are missing.
    "geoclip": _CLIPCL_ENABLE,
    "streetclip": _CLIPCL_ENABLE + "; StreetCLIP is optional (CC-BY-NC-4.0): 'clipcl fetch streetclip'",
    "clip": _CLIPCL_ENABLE + "; for CLIP alone: 'clipcl fetch clip'",
}
_CLIPCL_CACHE: dict = {}  # kind -> (Context, Model), loaded once per process.


def _clipcl():
    """The clipcl Python module, or None when it is not installed."""
    try:
        import clipcl
    except ImportError:
        return None
    return clipcl


def _clipcl_model(clipcl, kind: str):
    """The (Context, Model) of one kind, loaded once per process (the
    backbone is 1.7 GB); the GPS gallery is cached on disk by the library."""
    if kind not in _CLIPCL_CACHE:
        ctx = clipcl.Context()
        model = clipcl.Model(ctx, kind)
        _CLIPCL_CACHE[kind] = (ctx, model)
    return _CLIPCL_CACHE[kind]


def _photo(path: Path):
    """The photo as a HWC uint8 array, the layout clipcl takes."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


# Weights known by folder under the models root, with what each one adds to
# geovision and the OpenCL tool that runs it (no PyTorch at run time). Run
# adapters exist for some; the others are reported so the LLM can propose the
# tool. Each tool is a separate package or GRASS addon that the user installs;
# "not packaged yet" marks a source tree without a library and Debian package.
_COREG = "GRASS addon i.coregistration.opencl matcher={} (or the matchcl package)"
KNOWN_WEIGHTS = {
    "sam/sam3": (
        "SAM 3: open-vocabulary segmentation from text prompts ('solar panel', 'ship', 'greenhouse')",
        "sam3cl (package; geovision calls it), GRASS addon i.sam3.opencl",
    ),
    "sam/sam2": ("SAM 2: promptable segmentation (points/boxes), also video", "GRASS addon i.sam2.opencl"),
    "sam/sam1": ("SAM 1 ViT-B/L/H: promptable segmentation", "GRASS addon i.sam.opencl"),
    "delineate": (
        "Delineate Anything: agricultural field boundaries (YOLO11 segmentation)",
        "delineatecl (package, ~/dev/delineate_opencl), GRASS addon i.delineate.opencl",
    ),
    "flair-hub": (
        "IGN FLAIR-HUB: land cover (19 COSIA classes) of 0.2 m aerial imagery, Swin-UperNet",
        "flairhubcl (package, ~/dev/flairhub_opencl; geovision calls it)",
    ),
    "geoclip": (
        "GeoCLIP: top-k GPS guesses for a photo (CLIP ViT-L/14 image head, location encoder, 100k GPS gallery)",
        "clipcl (package, ~/dev/clip_opencl; geovision calls it)",
    ),
    "streetclip": (
        "StreetCLIP: zero-shot country / scene labels (CLIP ViT-L/14-336 fine-tuned; CC-BY-NC-4.0, optional)",
        "clipcl (package, ~/dev/clip_opencl; geovision calls it)",
    ),
    "hypersigma": (
        "HyperSIGMA: hyperspectral foundation model - features, dense maps, denoising, clusters, linear probe",
        "hscl (package, ~/dev/hypersigma_opencl; geovision calls it)",
    ),
    "earthdial": (
        "EarthDial 4B: remote sensing vision-language model (captions, questions, boxes, change, RGB and multispectral)",
        "edcl (package, ~/dev/earthdial_opencl; geovision calls it)",
    ),
    "roma": (
        "RoMa dense matcher (DINOv2): match a photo or frame to reference imagery",
        "matchcl (package, ~/dev/matching_opencl; geovision calls it)",
    ),
    "romav2": ("RoMa v2 dense matcher", _COREG.format("roma_v2ref")),
    "matchanything": (
        "MatchAnything: cross-modality matching (optical-SAR, optical-thermal, map-image)",
        _COREG.format("matchanything or matchanything_roma"),
    ),
    "eloftr": ("Efficient LoFTR: fast semi-dense matching", _COREG.format("eloftr")),
    "disk": ("DISK local features", _COREG.format("disk")),
    "olmoearth": (
        "OlmoEarth EO foundation model: embeddings and fine-tuned land-cover heads (Sentinel-1/2, Landsat)",
        "OLMO_opencl (~/dev/OLMO_opencl, not packaged yet)",
    ),
    "maestro": (
        "MAESTRO FLAIR-HUB: land-cover segmentation of French aerial imagery (IGN FLAIR classes)",
        "GRASS addon i.maestro.opencl",
    ),
    "SEN2SR": (
        "SEN2SR: Sentinel-2 super-resolution to 2.5 m",
        "GRASS addon i.sen2sr.opencl; SEN2SR_opencl (~/dev/SEN2SR_opencl, not packaged yet)",
    ),
    "dsen2cr": (
        "DSen2-CR: cloud removal for Sentinel-2 using Sentinel-1",
        "GRASS addon i.dsen2cr.opencl; dsen2crOpencl (~/dev/dsen2crOpencl, not packaged yet)",
    ),
    "opusmt": (
        "OPUS-MT translation (fr-en, en-fr): translate signs and OCR text offline",
        "opusmt_opencl (~/dev/opusmt_opencl, not packaged yet)",
    ),
}


def inventory() -> list[dict]:
    root = models_dir()
    out = []
    if not root.exists():
        return out
    for key, (role, tool) in KNOWN_WEIGHTS.items():
        d = root / key
        if d.exists():
            files = [p for p in d.rglob("*") if p.suffix in (".pt", ".pth", ".safetensors", ".safetensor", ".ckpt", ".onnx")]
            out.append({"model": key, "role": role, "run_with": tool, "weights": [str(p.relative_to(root)) for p in files][:8]})
    return out


def _yolocl_status() -> dict:
    """YOLO on OpenCL: the yolocl command and its exported models, per task."""
    from .describe import YOLOCL_ENABLE, YOLOCL_SUFFIX, _yolocl_exe, _yolocl_models

    exe = _yolocl_exe()
    tasks = {t: [m.stem for m in _yolocl_models(t)] for t in YOLOCL_SUFFIX} if exe else {}
    return {
        "ready": bool(exe and any(tasks.values())),
        "command": exe,
        "models": {t: ms[:1] + ([f"+{len(ms) - 1} more"] if len(ms) > 1 else []) for t, ms in tasks.items()},
        "enable": YOLOCL_ENABLE,
    }


def clipcl_status(kind: str) -> dict:
    """One clipcl kind: the module installed, its weights present, advice.

    The clipcl functions call this rather than status(), which also probes
    every other tool and takes seconds.
    """
    enable = _CLIPCL_KINDS[kind]
    clipcl = _clipcl()
    if clipcl is None:
        return {"ready": False, "clipcl": None, "enable": enable}
    present, missing = clipcl.models_present(kind)
    return {
        "ready": missing == 0,
        "clipcl": clipcl.version(),
        "weights": f"{present}/{present + missing}",
        "enable": "ready" if missing == 0 else enable,
    }


def status() -> dict:
    return {
        **{kind: clipcl_status(kind) for kind in _CLIPCL_KINDS},
        "yolocl": _yolocl_status(),
        "delineate_anything": delineate.status(),
        "flairhub": flairhub.status(),
        "hypersigma": hypersigma.status(),
        "earthdial": earthdial.status(),
    }


def delineate_fields(path: Path, conf: float = 0.15) -> dict:
    """Field parcels through delineatecl (OpenCL); without it, the package to install."""
    return delineate.fields(path, conf)


def land_cover(path: Path, model: str | None = None, bands: list[int] | None = None) -> dict:
    """IGN FLAIR-HUB land cover through flairhubcl (OpenCL); without it, the package to install."""
    return flairhub.landcover(path, model, bands)


def hyper_features(cube: str, **kw) -> dict:
    """HyperSIGMA features + clusters through hscl (OpenCL), as a background job; without it, the package to install."""
    return hypersigma.launch_features(cube, **kw)


def hyper_job(job: str) -> dict:
    """State and result of a HyperSIGMA background job."""
    return hypersigma.status_job(job)


def hyper_probe(cube: str, labels: str, **kw) -> dict:
    """Linear probe of HyperSIGMA features against a label raster through hscl (OpenCL)."""
    return hypersigma.probe(cube, labels, **kw)


def hyper_denoise(cube: str, **kw) -> dict:
    """HyperSIGMA denoising of a hyperspectral cube through hscl (OpenCL)."""
    return hypersigma.denoise(cube, **kw)


def earthdial_ask(path: Path, **kw) -> dict:
    """EarthDial's answer through edcl (OpenCL); without it, the package to install."""
    return earthdial.ask(path, **kw)


def geoclip_predict(path: Path, top_k: int = 5) -> dict:
    st = clipcl_status("geoclip")
    if not st["ready"]:
        return {"status": "unavailable", "enable": st["enable"]}
    clipcl = _clipcl()
    _, model = _clipcl_model(clipcl, "geoclip")
    # The GPS gallery is encoded once and cached on disk by the library.
    top = model.geolocate(_photo(path), top_k=top_k)
    return {
        "status": "ok",
        "model": "GeoCLIP",
        "candidates": [{"lat": round(lat, 5), "lon": round(lon, 5), "p": round(p, 4)} for lat, lon, p in top],
        "caveat": "Retrieval over a GPS gallery: median errors are tens to hundreds of km; use as a prior, then verify with clues.",
    }


def streetclip_rank(path: Path, labels: list[str]) -> dict:
    st = clipcl_status("streetclip")
    if not st["ready"]:
        return {"status": "unavailable", "enable": st["enable"]}
    clipcl = _clipcl()
    _, model = _clipcl_model(clipcl, "streetclip")
    ranked = model.rank(_photo(path), labels)
    return {"status": "ok", "model": "StreetCLIP", "ranking": [{"label": lab, "p": round(p, 4)} for lab, p in ranked[:10]]}


def clip_rank(path: Path, labels: list[str]) -> dict:
    """Zero-shot ranking of descriptions by plain CLIP; the probabilities compare only the labels given."""
    st = clipcl_status("clip")
    if not st["ready"]:
        return {"status": "unavailable", "enable": st["enable"]}
    clipcl = _clipcl()
    _, model = _clipcl_model(clipcl, "clip")
    ranked = model.rank(_photo(path), labels)
    return {"status": "ok", "model": "CLIP", "ranking": [{"label": lab, "p": round(p, 4)} for lab, p in ranked[:10]]}


def _clip_model():
    st = clipcl_status("clip")
    if not st["ready"]:
        raise RuntimeError(f"CLIP is not available: {st['enable']}")
    return _clipcl_model(_clipcl(), "clip")[1]


def clip_embed_array(photo):
    """The 768-float CLIP embedding of a HWC uint8 photo."""
    return _clip_model().image_embed(photo)


def clip_embed(path: Path):
    """The 768-float CLIP embedding of a photo, for use inside geovision (never returned to an LLM)."""
    return clip_embed_array(_photo(path))


def clip_embed_text(texts: list[str]):
    """The (n, 768) CLIP embeddings of n texts, comparable with those of photos."""
    return _clip_model().text_embed(texts)


def yolo_detect(path: Path, overhead: bool, conf: float = 0.25) -> dict:
    """Count objects with yolocl (OpenCL); without it, say which packages to install.

    A spectral cube is detected on true colour and on about a dozen band
    triplets (composites.py), and the detections are merged.
    """
    from collections import Counter

    from .concepts import vehicle_summary
    from .describe import YOLOCL_ENABLE, _yolocl_exe, _yolocl_models, detect, summarise_objects

    if not (_yolocl_exe() and _yolocl_models("obb" if overhead else "detect")):
        return {"status": "unavailable", "enable": YOLOCL_ENABLE}
    from .describe import _n_wavelengths

    if _n_wavelengths(path) >= 6:
        # A spectral cube: true colour plus a dozen band triplets, merged.
        from .composites import detect_cube, for_summary

        det = detect_cube(path, overhead, conf)
        if not det.get("detector"):
            return {"status": "unavailable", "composites": det["composites"]}
        w, h = det["size_px"]
        return {
            "status": "ok",
            "detector": det["detector"],
            "counts": dict(Counter(o["cls"] for o in det["objects"]).most_common()),
            "by_class": summarise_objects(for_summary(det["objects"]), w, h, det["pixel_m"]),
            "composites": det["composites"],
            "false_colour_only": [
                {"cls": o["cls"], "conf": round(o["conf"], 2), "box_px": [round(v) for v in o["box"]], "found_in": o["found_in"]}
                for o in det["objects"]
                if o["false_colour_only"]
            ][:30],
            "note": det["note"],
            "vehicles": vehicle_summary(det["objects"]),
            "caveat": "COCO/DOTA classes only; a class given in false colour is a shape match, not a colour match.",
        }
    det = detect(path, overhead, conf)
    if not det.get("detector"):
        return {"status": "unavailable", "note": det.get("note")}
    try:
        from PIL import Image as PILImage

        w, h = PILImage.open(path).size
    except OSError:
        w = h = 0
    out = {
        "status": "ok",
        "detector": det["detector"],
        "counts": dict(Counter(o["cls"] for o in det["objects"]).most_common()),
        "vehicles": vehicle_summary(det["objects"]),
        "caveat": "COCO/DOTA classes only; out-of-domain imagery (thermal, SAR) gives unreliable detections.",
    }
    if w:
        out["by_class"] = summarise_objects(det["objects"], w, h, None)
    if det.get("tiles"):
        out["tiles"] = det["tiles"]
    return out
