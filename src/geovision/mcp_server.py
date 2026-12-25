"""MCP server: 'geovision', offline understanding of Earth imagery.

Read-only. The server reads the files it is given, local reference data
(Natural Earth, GADM, the local GIS/RS catalogue, the spectral library) and
local model weights. It never downloads; context it lacks is returned as
ready-made queries for the calling LLM to run.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Annotated, Literal

import numpy as np

from mcp.server.mcpserver import Image, MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from . import __version__

INSTRUCTIONS = """\
geovision: understand Earth imagery offline (photos, drone/aerial, satellite,
multispectral, hyperspectral, thermal, SAR, DEM, LiDAR). Nothing is downloaded.

Workflow:
1. geovision_analyze(path): type of image, metadata, place names, capture time and
   sun, modality measures (indices, temperatures, backscatter, LiDAR classes),
   local data covering the place, and context requests.
2. view_image(path, style): look at it. Thermal, SAR, DEM, LiDAR and spectral
   data are rendered as interpretable pictures; use window= to zoom. If you cannot
   take images, use describe_image (or view_image as_text=true) instead: the scene
   in words, from measurements and object detection.
3. Name and contextualise: name_place, then run the context_plan queries your
   environment allows (OSM/Overpass, Wikidata, Wikipedia, GDELT news, STAC,
   national cadastre) with your own fetch/GIS/news tools. geovision does not.
4. Specialist checks: sun_check (time/hemisphere from shadows), read_text (OCR
   and script -> country), spectral_match (materials from the spectral library),
   locate_in_reference (pin a frame on a local orthophoto), detect_objects.
5. Report conclusions with confidence and the evidence for each.

Scope: places, landscapes, infrastructure, land use and events.
"""

RO = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)

server = MCPServer(
    name="geovision", title="GeoVision: offline Earth imagery understanding", version=__version__, instructions=INSTRUCTIONS
)

PathArg = Annotated[str, Field(description="Absolute path to the image, raster, point cloud or video.")]


def _dump(d) -> str:
    return json.dumps(d, indent=1, default=str, ensure_ascii=False)


@server.tool(annotations=RO)
def geovision_analyze(
    path: PathArg,
    deep: Annotated[
        bool, Field(description="Also run optional local models (GeoCLIP, OCR, YOLO) when installed; slower.")
    ] = False,
    output: Annotated[str, Field(description="markdown (compact) or json (everything).")] = "markdown",
) -> str:
    """Full interpretation of one file: type, where, when, what it shows, what to ask next."""
    from .report import analyse, to_markdown

    rep = analyse(path, deep=deep)
    return _dump(rep) if output == "json" else to_markdown(rep)


@server.tool(annotations=RO)
def view_image(
    path: PathArg,
    style: Annotated[
        str, Field(description="auto, true, cir, swir, ndvi, thermal, sar, hillshade, elevation, classification (LiDAR), bands.")
    ] = "auto",
    window: Annotated[list[float] | None, Field(description="Zoom: [x0, y0, x1, y1] as 0-1 fractions of the image.")] = None,
    bands: Annotated[list[int] | None, Field(description="1-based bands to show as R,G,B (or one band).")] = None,
    max_px: Annotated[int, Field(description="Longest side of the rendering (256-2048).")] = 1024,
    as_text: Annotated[
        bool | None,
        Field(description="Return a measured text description instead of a picture (for models that cannot see images)."),
    ] = None,
) -> list:
    """Render the data as a picture you can look at, with a caption on how to read it.

    If you cannot take images, call it with as_text=true (or use describe_image): you get the
    scene layout, line structure, detected objects, text on signs and place in words.
    """
    from .meta import read_metadata
    from .render import render
    from .sniff import LIDAR_EXT, sniff
    from .util import resolve_path

    p = resolve_path(path)
    if as_text is None:
        as_text = os.environ.get("GEOVISION_TEXT_ONLY", "").lower() in ("1", "true", "yes")
    if as_text:
        from .describe import describe

        return [describe(p)["text"]]
    meta = {} if p.suffix.lower() in LIDAR_EXT else read_metadata(p)
    mod = sniff(p, meta)["modality"]
    png, caption = render(p, mod, style, max(256, min(max_px, 2048)), tuple(window) if window else None, bands)
    return [Image(data=png, format="png"), f"{caption} (modality: {mod})"]


@server.tool(annotations=RO)
def describe_image(
    path: PathArg,
    detect_objects: Annotated[bool, Field(description="Run the YOLO detector (yolocl, OpenCL) if installed.")] = True,
    ocr: Annotated[bool, Field(description="Read text on signs (ground photos).")] = True,
    sam3: Annotated[
        str,
        Field(
            description="auto: after YOLO's fast answer, launch SAM 3 (all vehicles and roofs, plus `concepts`) in the "
            "background when the GPU takes it; off: YOLO only."
        ),
    ] = "auto",
    concepts: Annotated[list[str] | None, Field(description="Extra SAM 3 concept prompts (short English nouns).")] = None,
) -> str:
    """Describe an image in words from measurements, for models that cannot see images.

    Layout on a 3x3 grid (land cover classes, or warmer/cooler, strong/weak echoes, heights),
    straight-line structure, detected objects with counts, positions, sizes in metres and
    alignment, text on signs and the places it names, image type, place and time.
    """
    from .describe import describe
    from .util import resolve_path

    p = resolve_path(path)
    d = describe(p, detect_objects, ocr)
    if detect_objects and sam3 == "auto":
        d["sam3"] = _sam3_launch(p, d.get("modality") != "ground_photo", concepts)
        d["text"] += "\n" + _sam3_line(d["sam3"])
    return d["text"] + "\n\n" + _dump({k: v for k, v in d.items() if k != "text"})


def _sam3_launch(p, overhead: bool, concepts: list[str] | None) -> dict:
    """Background SAM 3 pass behind YOLO; never breaks the fast answer."""
    from . import sam3

    try:
        return sam3.launch(p, overhead, concepts)
    except Exception as exc:  # Optional detail.
        return {"state": "off", "reason": f"{type(exc).__name__}: {exc}"}


def _sam3_line(s: dict) -> str:
    if s.get("state") == "off":
        return f"SAM 3: not launched ({s.get('reason')})."
    if s.get("state") == "done":
        return f"SAM 3: done earlier, {len(s.get('objects', []))} objects: detailed_objects(job='{s['job']}')."
    return (
        f"SAM 3: detailed pass {s.get('state')} in the background (about {round((s.get('estimate_s') or 0) / 60)} min); "
        f"detailed_objects(job='{s.get('job')}') gives it."
    )


@server.tool(annotations=RO)
def identify_type(path: PathArg) -> str:
    """Recognise the kind of image (photo, aerial, thermal, SAR, hyperspectral, LiDAR, ...) with evidence."""
    from .meta import read_metadata
    from .sniff import LIDAR_EXT, sniff
    from .util import resolve_path

    p = resolve_path(path)
    meta = {} if p.is_dir() or p.suffix.lower() in LIDAR_EXT else read_metadata(p)
    return _dump(sniff(p, meta))


@server.tool(annotations=RO)
def read_metadata(path: PathArg) -> str:
    """Camera/drone metadata: GPS, time (UTC), gimbal, altitude, ground footprint, band, thermal constants."""
    from .meta import read_metadata as rm
    from .util import resolve_path

    return _dump(rm(resolve_path(path)))


@server.tool(annotations=RO)
def name_place(
    lat: float,
    lon: float,
    gadm: Annotated[bool, Field(description="Add GADM admin levels 1-3 (non-commercial licence).")] = True,
) -> str:
    """Name a point offline: country, region, districts, locality and named features (GeoNames), mountain ranges, rivers, coast, time zone."""
    from .places import name_place as np_
    from .tiles import tiles_for

    d = np_(lat, lon, gadm)
    d["tiles"] = tiles_for(lat, lon)
    return _dump(d)


@server.tool(annotations=RO)
def context_plan(
    lat: float,
    lon: float,
    radius_m: Annotated[int, Field(description="Search radius in metres (50-50000).")] = 1000,
    when: Annotated[str | None, Field(description="ISO date/time of the image, for news, fires and satellite scenes.")] = None,
    themes: Annotated[
        list[str] | None,
        Field(
            description="Any of: overview, landuse, buildings, infrastructure, transport, energy, industry, water, agriculture, maritime, aviation, military, amenities, heritage, news, events, imagery, elevation, landcover, cadastre, fires, disasters."
        ),
    ] = None,
    country_iso2: Annotated[str | None, Field(description="ISO country code, adds national sources (FR, US, GB).")] = None,
    place_name: Annotated[str | None, Field(description="Place name for news searches.")] = None,
) -> str:
    """Ready-to-run external queries (Overpass, SPARQL, REST, STAC, SQL) that would add context. Not executed."""
    from .context import plan

    return _dump(plan(lat, lon, radius_m, when, themes, country_iso2, place_name))


@server.tool(annotations=RO)
def sun_check(
    lat: float,
    lon: float,
    when: Annotated[str, Field(description="ISO date-time (UTC if no offset), or a date when matching shadows.")],
    shadow_azimuth: Annotated[float | None, Field(description="Direction shadows point to, degrees from north.")] = None,
    shadow_ratio: Annotated[float | None, Field(description="Shadow length divided by object height.")] = None,
) -> str:
    """Sun position at a place and time; with shadow measures, the matching times of day (chronolocation)."""
    from .sun import hemisphere_from_noon_shadow, match_shadow, sun_position

    dt = datetime.fromisoformat(when.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    out = {"sun": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in sun_position(lat, lon, dt).items()}}
    if shadow_azimuth is not None or shadow_ratio is not None:
        out["best_matching_times_utc"] = match_shadow(lat, lon, dt, shadow_azimuth, shadow_ratio)
        if shadow_azimuth is not None:
            out["noon_shadow_reading"] = hemisphere_from_noon_shadow(shadow_azimuth)
    return _dump(out)


@server.tool(annotations=RO)
def read_text(
    path: PathArg,
    langs: Annotated[
        str | None, Field(description="Tesseract languages, e.g. 'eng+fra+ara'. Default: installed common ones.")
    ] = None,
    lat: Annotated[float | None, Field(description="Prior latitude, to rank places of the same name by distance.")] = None,
    lon: Annotated[float | None, Field(description="Prior longitude.")] = None,
) -> str:
    """OCR of signs and labels: text, scripts and diacritics mapped to countries, and GeoNames places named in the text."""
    from .photo import ocr
    from .util import resolve_path

    return _dump(ocr(resolve_path(path), langs, lat=lat, lon=lon))


@server.tool(annotations=RO)
def match_place_names(
    text: Annotated[str, Field(description="Text read in the image (signs, plates, shop fronts), one sign per line.")],
    lat: Annotated[float | None, Field(description="Prior latitude, if any: ranks same-name places by distance.")] = None,
    lon: Annotated[float | None, Field(description="Prior longitude.")] = None,
    k: Annotated[int, Field(description="Number of places to return.")] = 15,
) -> str:
    """Find GeoNames places (any language or script) whose name appears in text read in an image.

    Use it on text you read yourself: you often read signs better than OCR. Returns ranked
    candidate places and a vote per country; a common name is weak evidence on its own.
    """
    from .geonames_names import match_text

    return _dump(match_text(text, lat, lon, k))


@server.tool(annotations=RO)
def script_hints(text: Annotated[str, Field(description="Text read in the image (by you or OCR).")]) -> str:
    """Map a text's Unicode scripts and diacritics to candidate countries and languages."""
    from .photo import script_hints as sh

    return _dump(sh(text))


@server.tool(annotations=RO)
def spectral_match(
    path: PathArg,
    lon: float | None = None,
    lat: float | None = None,
    x_frac: Annotated[float | None, Field(description="Column as 0-1 fraction (when not georeferenced).")] = None,
    y_frac: Annotated[float | None, Field(description="Row as 0-1 fraction.")] = None,
    radius_px: Annotated[int, Field(description="Half-size of the averaging window in pixels.")] = 1,
    sources: Annotated[
        list[str] | None,
        Field(
            description="Library partitions: usgs_splib07, relab, gsti, zenodo and any local site partition (default); ecosis, ossl (large)."
        ),
    ] = None,
    continuum: Annotated[bool, Field(description="Continuum-removed SAM (absorption shapes).")] = True,
    top_n: int = 10,
) -> str:
    """Identify materials: match a pixel (or scene-mean) spectrum against the local spectral library."""
    from .speclib import match, query_spectrum
    from .util import resolve_path

    if path.startswith("grass:") and lon is not None and lat is not None:
        from . import grass_io

        gm = grass_io.parse(path)
        if gm.kind == "raster_3d":
            # Full resolution through r3.what, without exporting the cube.
            from pyproj import CRS, Transformer

            x, y = Transformer.from_crs(4326, CRS.from_wkt(grass_io.crs_wkt(gm)), always_xy=True).transform(lon, lat)
            wl, sp = grass_io.spectra_at(gm, [(x, y)], radius_px)
            ok = np.isfinite(sp[0])
            if ok.sum() < 10:
                return f"No spectrum at {lon}, {lat} in <{gm.full}> (null)."
            res = match(wl[ok], sp[0][ok], sources, top_n, continuum)
            res["query"] = {
                "grass_map": gm.full,
                "x": round(x, 3),
                "y": round(y, 3),
                "window_px": 2 * radius_px + 1,
                "pixel_m": float(grass_io.header(gm)["n-s resol"]),
            }
            return _dump(res)
    wl, spec, where = query_spectrum(
        resolve_path(path),
        [lon, lat] if lon is not None and lat is not None else None,
        [x_frac, y_frac] if x_frac is not None and y_frac is not None else None,
        radius_px,
    )
    res = match(wl, spec, sources, top_n, continuum)
    res["query"] = where
    return _dump(res)


@server.tool(annotations=RO)
def locate_in_reference(
    path: PathArg,
    reference: Annotated[str, Field(description="Georeferenced orthophoto or satellite image covering the scene.")],
    ref_bbox: Annotated[
        list[float] | None, Field(description="Search window in the reference: [west, south, east, north] in degrees.")
    ] = None,
    method: Annotated[
        str,
        Field(
            description="auto (SIFT, then RoMa if SIFT fails or is unsure), sift (fast, same sensor and season) or "
            "roma (dense learned matcher across sensors, seasons and modalities, through matchcl on the OpenCL "
            "device; a query smaller than the reference is searched inside it — narrow a very large reference "
            "with ref_bbox, since the search pays one run per window)."
        ),
    ] = "auto",
) -> str:
    """Pin a frame (drone, air photo, chip, other date or sensor) on a georeferenced reference by feature matching;
    a georeferenced query also gets its offset from the reference in metres. A repeat on an unchanged pair is answered
    from the match cache in a tenth of a second and says so as from_cache: true, which means the matcher never ran."""
    from .match import locate
    from .util import resolve_path

    return _dump(locate(resolve_path(path), resolve_path(reference), ref_window_lonlat=ref_bbox, method=method))


@server.tool(annotations=RO)
def georef_point(
    path: PathArg,
    x_frac: Annotated[float, Field(description="Column as 0-1 fraction of the width.")],
    y_frac: Annotated[float, Field(description="Row as 0-1 fraction of the height.")],
) -> str:
    """Longitude/latitude of a point in a georeferenced raster (e.g. an object seen in view_image)."""
    from .raster import open_raster, pixel_to_lonlat
    from .util import resolve_path

    ds = open_raster(resolve_path(path))
    ll = pixel_to_lonlat(ds, x_frac * ds.RasterXSize, y_frac * ds.RasterYSize)
    if ll is None:
        return "Not georeferenced."
    return _dump({"lon": round(ll[0], 7), "lat": round(ll[1], 7)})


@server.tool(annotations=RO)
def detect_objects(
    path: PathArg,
    overhead: Annotated[
        bool, Field(description="True for aerial/satellite (DOTA classes), False for ground photos (COCO).")
    ] = True,
    fields: Annotated[bool, Field(description="Delineate agricultural fields (Delineate Anything) instead.")] = False,
    sam3: Annotated[
        str, Field(description="auto: launch SAM 3 in the background after YOLO when the GPU takes it; off: YOLO only.")
    ] = "auto",
    concepts: Annotated[list[str] | None, Field(description="Extra SAM 3 concept prompts (short English nouns).")] = None,
) -> str:
    """Count objects with local detectors when installed: YOLO at once, SAM 3 in the background (Delineate Anything for fields)."""
    from . import models
    from .util import resolve_path

    p = resolve_path(path)
    if fields:
        return _dump(models.delineate_fields(p))
    out = models.yolo_detect(p, overhead)
    if sam3 == "auto":
        out["sam3"] = _sam3_launch(p, overhead, concepts)
    return _dump(out)


@server.tool(annotations=RO)
def land_cover(
    path: PathArg,
    model: Annotated[
        str | None,
        Field(description="FLAIR-HUB model, e.g. LC-A_IR_swintiny-upernet; default: the best installed one for the bands."),
    ] = None,
    bands: Annotated[
        list[int] | None,
        Field(description="1-based bands to use as R, G, B[, NIR] (IGN order); default: the file's first bands."),
    ] = None,
) -> str:
    """Land-cover map of overhead imagery with IGN FLAIR-HUB (flairhubcl, OpenCL): 19 classes such as building,
    impervious surface, bare soil, water, herbaceous vegetation, vineyard, deciduous, coniferous, brushwood.
    Trained on 0.2 m French orthophotos; finer imagery is averaged to 0.2 m, and non-8-bit data stretched."""
    from . import models
    from .util import resolve_path

    return _dump(models.land_cover(resolve_path(path), model, bands))


CubeArg = Annotated[
    str,
    Field(
        description="Hyperspectral cube: a file (.tif, .npy, ENVI, ...) or grass:<GISDBASE>/<project>/<mapset>/<raster_3d map> "
        "(read natively by hscl, no export)."
    ),
]
BandsArg = Annotated[
    str | None,
    Field(
        description="Band-grid spec when the cube's band count is not what the model takes: window:<a>-<b> (nm), "
        "select:<n>, hyperion[:start]. The 100-band encoders: window:400-1390 on a 408-band HySpex drone cube; "
        "the gaussian denoiser (191 bands): select:191 there."
    ),
]
WindowArg = Annotated[
    list[int] | None, Field(description="[x0, y0, w, h] pixel sub-window of the cube, from the north-west corner.")
]


@server.tool(annotations=RO)
def hyper_features(
    cube: CubeArg,
    k: Annotated[int, Field(description="k-means clusters over the fused per-tile features (2 to 64).")] = 8,
    bands: BandsArg = None,
    pca: Annotated[int | None, Field(description="Project the dense map onto K principal components (needs 2+ tiles).")] = None,
    window: WindowArg = None,
    job: Annotated[str | None, Field(description="Job id from a previous call: its state and, when done, its result.")] = None,
) -> str:
    """Clusters and a similarity map of a hyperspectral cube with HyperSIGMA (hscl, OpenCL): per-tile tokens,
    a dense feature map (and its PCA), and k-means clusters stamped onto the pixel grid. Runs as a background
    job; hscl reports its own progress to MetaMonitor. Call again with job=<id> for the result."""
    from . import hypersigma, models

    if job:
        return _dump(hypersigma.status_job(job))
    return _dump(models.hyper_features(cube, k=k, bands=bands, pca=pca, window=window))


@server.tool(annotations=RO)
def hyper_probe(
    cube: CubeArg,
    labels: Annotated[
        str,
        Field(
            description="Label raster: a file, or grass:<GISDBASE>/<project>/<mapset>/<2D raster> (e.g. a reference classification). "
            "It must match the cube's pixel grid (same dimensions after the window); labels are read pixel-for-pixel."
        ),
    ],
    method: Annotated[str, Field(description="ridge (default), logistic or knn.")] = "ridge",
    k: Annotated[int | None, Field(description="k-NN neighbours (knn method).")] = None,
    weighted: Annotated[bool, Field(description="Distance-weighted k-NN vote.")] = False,
    bands: BandsArg = None,
    window: WindowArg = None,
) -> str:
    """Fit a linear probe on HyperSIGMA features against a label raster (hscl, OpenCL): overall and per-class
    agreement, the prediction map and the per-tile predictions. Foreground: minutes on a GPU over a whole
    cube, so pass a window for part of it."""
    from . import models

    return _dump(models.hyper_probe(cube, labels, method=method, k=k, weighted=weighted, bands=bands, window=window))


@server.tool(annotations=RO)
def hyper_denoise(
    cube: CubeArg,
    out: Annotated[str | None, Field(description="Output GeoTIFF (or .npy); default: the geovision cache.")] = None,
    model: Annotated[str, Field(description="denoise-gaussian (191 bands) or denoise-complex.")] = "denoise-gaussian",
    bands: BandsArg = None,
    window: WindowArg = None,
) -> str:
    """Denoise a hyperspectral cube with HyperSIGMA's denoising graph (hscl, OpenCL): the denoised cube as a
    GeoTIFF, on the input's scale. The gaussian graph takes 191 bands: a cube with another count needs a
    bands spec (a 408-band HySpex cube: select:191)."""
    from . import models

    return _dump(models.hyper_denoise(cube, out=out, model=model, bands=bands, window=window))


@server.tool(annotations=RO)
def earthdial_opinion(
    path: PathArg,
    task: Annotated[
        str,
        Field(
            description="caption; grounding (detailed description with object boxes); vqa (question); "
            "refer (question = the object; may answer in words only); identify; classify (question lists the classes); "
            "changedet (after image and a closed question); treeclassify; uhi."
        ),
    ] = "caption",
    question: Annotated[str | None, Field(description="The question (vqa) or the object to find (refer).")] = None,
    after: Annotated[str | None, Field(description="Second image of the same place, later date: change detection.")] = None,
    bands: Annotated[
        list[int] | None, Field(description="1-based bands as R, G, B (or the multispectral band list with norm).")
    ] = None,
    norm: Annotated[
        str | None,
        Field(description="Multispectral input: s2_l2a (12 Sentinel-2 bands), s2_norm, l8_norm, rgbm_norm, tree_norm, s1."),
    ] = None,
    max_new_tokens: Annotated[int, Field(description="Answer length limit; generation is slow on a CPU.")] = 60,
) -> str:
    """A second opinion in words from EarthDial, a remote sensing vision-language model (edcl, OpenCL): caption,
    question answering, object boxes, land-cover class or change between two dates, RGB or multispectral.
    Slow (tens of seconds on a GPU, minutes on a CPU); cached per image and question."""
    from . import models
    from .util import resolve_path

    return _dump(
        models.earthdial_ask(
            resolve_path(path),
            task=task,
            question=question,
            after=resolve_path(after) if after else None,
            bands=bands,
            norm=norm,
            max_new_tokens=max_new_tokens,
        )
    )


@server.tool(annotations=RO)
def detailed_objects(
    job: Annotated[str | None, Field(description="SAM 3 job id from describe_image or detect_objects.")] = None,
    capability: Annotated[bool, Field(description="Instead: the GPU check, benchmark and time estimate.")] = False,
) -> str:
    """The detailed SAM 3 answer behind YOLO's fast one: state, then objects per concept with sizes, composites
    that found them and false-colour-only flags (partial while running)."""
    from . import sam3

    if capability or not job:
        return _dump(sam3.capability())
    s = sam3.status(job)
    if s.get("objects") and len(s["objects"]) > 200:
        s = {**s, "objects": s["objects"][:200], "objects_truncated": True}
    return _dump(s)


@server.tool(annotations=RO)
def target_detect(
    path: PathArg,
    targets: Annotated[
        list[str] | None,
        Field(description="Library record ids or patterns with * (e.g. '<site>_*_079', '*Plastic_ABS*')."),
    ] = None,
    sources: Annotated[list[str] | None, Field(description="Library sources to search; default all main ones.")] = None,
    target_points: Annotated[
        list[list[float]] | None,
        Field(description="[lon, lat] pixels of the cube to use as targets (3x3 mean), for objects not in a library."),
    ] = None,
    target_spectra: Annotated[
        dict[str, list[float]] | None,
        Field(description="Named spectra on the cube's own bands, in reflectance (e.g. the mean over one object's pixels)."),
    ] = None,
    method: Annotated[str, Field(description="ace (default), mf, cem, or rx for anomalies without a target.")] = "ace",
    threshold: Annotated[float | None, Field(description="Score threshold; default adaptive.")] = None,
    window: Annotated[
        list[float] | None,
        Field(description="grass: 3D raster only: [x0, y0, x1, y1] in the map's CRS, to work on part of the cube."),
    ] = None,
    full_resolution: Annotated[
        bool,
        Field(
            description="grass: 3D raster only: score every voxel column at the native cell size, streamed tile row "
            "by tile row (needs window on large cubes; minutes per square hectometre at 3 cm)."
        ),
    ] = False,
) -> str:
    """Find where target materials are in a hyperspectral cube (ACE/MF/CEM), or what is anomalous (RX).

    Returns detections (centroid lon/lat, area, peak score) per target and a GeoTIFF of the scores.
    A grass: cube with a window is exported as a block mean (small objects stay as mixtures);
    full_resolution scores it at its native cell size instead.
    """
    from . import grass_io
    from .target import detect, detect_grass
    from .util import resolve_path

    pts = [tuple(p[:2]) for p in target_points] if target_points else None
    win = tuple(window) if window else None
    if (window or full_resolution) and not grass_io.is_grass(path):
        raise ValueError("window and full_resolution apply to grass: 3D rasters; crop other files first.")
    if full_resolution:
        res = detect_grass(path, win, targets, sources, pts, target_spectra, method=method, threshold=threshold)
    else:
        cube = grass_io.export(path, win) if win else resolve_path(path)
        res = detect(cube, targets, sources, pts, target_spectra, method=method, threshold=threshold)
    return _dump(res)


@server.tool(annotations=RO)
def unmix(
    path: PathArg,
    endmembers: Annotated[
        list[str] | None, Field(description="Library record ids or patterns with * (as for target_detect).")
    ] = None,
    sources: Annotated[list[str] | None, Field(description="Library sources to search; default all main ones.")] = None,
    endmember_points: Annotated[
        list[list[float]] | None, Field(description="[lon, lat] pixels of the cube (3x3 mean) used as endmembers.")
    ] = None,
    endmember_spectra: Annotated[
        dict[str, list[float]] | None,
        Field(description="Named spectra on the cube's own bands, in reflectance (e.g. grass and soil of the site)."),
    ] = None,
    auto_endmembers: Annotated[int, Field(description="Extra endmembers found in the cube (ATGP), e.g. 3-6.")] = 0,
    method: Annotated[
        str, Field(description="fcls (fractions >= 0, sum 1; default), ncls (>= 0), sparse (large libraries).")
    ] = "fcls",
    window: Annotated[list[float] | None, Field(description="grass: 3D raster only: [x0, y0, x1, y1] in the map's CRS.")] = None,
) -> str:
    """Fraction of each endmember in every pixel of a hyperspectral cube (linear unmixing).

    Says how much of a pixel is a material, where target_detect says whether it is there: sub-pixel sheets,
    objects seen through vegetation, grass/soil cover. Returns per-endmember mean fraction and equivalent area,
    and a GeoTIFF of fractions plus the fit error.
    """
    from . import grass_io
    from .unmix import unmix as run
    from .util import resolve_path

    if window and not grass_io.is_grass(path):
        raise ValueError("window applies to grass: 3D rasters; crop other files first.")
    cube = grass_io.export(path, tuple(window)) if window else resolve_path(path)
    pts = [tuple(p[:2]) for p in endmember_points] if endmember_points else None
    return _dump(run(cube, endmembers, sources, pts, endmember_spectra, auto_endmembers, method))


@server.tool(annotations=RO)
def embedding_context(
    lat: float,
    lon: float,
    query: Annotated[
        str,
        Field(description="profile (the place across years), similar (where else it recurs), change (between two years)."),
    ] = "profile",
    year: Annotated[int | None, Field(description="similar: year to use; change: first year (default oldest).")] = None,
    year_b: Annotated[int | None, Field(description="change: second year (default latest).")] = None,
    threshold: Annotated[float, Field(description="similar: cosine at or above which a pixel counts as similar.")] = 0.9,
) -> str:
    """10 m context from AlphaEarth annual embeddings saved locally (~/GISDATA/AlphaEarth): what kind of place this
    is compared with its surroundings, where similar places are, and what changed between years.
    """
    from . import alphaearth as ae

    if query == "profile":
        return _dump(ae.profile(lon, lat))
    if query == "similar":
        return _dump(ae.similar(lon, lat, year, threshold))
    if query == "change":
        return _dump(ae.change(lon, lat, year, year_b))
    raise ValueError("query must be profile, similar or change.")


@server.tool(annotations=RO)
def lidar_products(
    path: PathArg,
    bbox: Annotated[
        list[float] | None,
        Field(description="Window [minx, miny, maxx, maxy] in bbox_crs; default: the whole tile(s)."),
    ] = None,
    bbox_crs: Annotated[str, Field(description="CRS of bbox, e.g. EPSG:4326 (lon/lat), EPSG:32631, EPSG:2154.")] = "EPSG:4326",
    res: Annotated[float, Field(description="Grid cell in metres.")] = 0.5,
    min_tree_m: Annotated[float, Field(description="Lowest tree top counted, metres above ground.")] = 3.0,
) -> str:
    """Grids from a classified point cloud (a LAS/LAZ/COPC file or a folder of tiles, e.g. IGN LiDAR HD): terrain,
    surface, height above ground (0 over water, so no facets across ponds), dominant class, tree tops, buildings."""
    from . import lidar
    from .util import resolve_path

    p = resolve_path(path)
    box = None
    if bbox:
        from osgeo import osr

        tiles = lidar._tiles(p)
        hd = lidar.read_header(tiles[0])
        dst = osr.SpatialReference()
        if hd.get("crs_wkt"):
            dst.ImportFromWkt(hd["crs_wkt"])
        else:
            dst.ImportFromEPSG(int(hd["epsg"]))
        src = osr.SpatialReference()
        src.SetFromUserInput(bbox_crs)
        for s_ in (src, dst):
            s_.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        tr = osr.CoordinateTransformation(src, dst)
        xs, ys = zip(*[tr.TransformPoint(x, y)[:2] for x in bbox[0::2] for y in bbox[1::2]], strict=True)
        box = (min(xs), min(ys), max(xs), max(ys))
    out = lidar.classified_grids(p, box, res, min_tree_m)
    out.pop("_grids", None)
    return _dump(out)


@server.tool(annotations=RO)
def grass_map(
    map: Annotated[str, Field(description="grass:<GISDBASE>/<project>/<mapset>/[raster|raster_3d|vector/]<map>")],
    window: Annotated[
        list[float] | None, Field(description="[x0, y0, x1, y1] in the map's CRS (local_data_near gives extents).")
    ] = None,
    res: Annotated[float | None, Field(description="Output cell size in map units; default bounded by size.")] = None,
    points: Annotated[
        list[list[float]] | None,
        Field(description="3D raster only: [x, y] map coordinates; returns full-resolution spectra (3x3 mean)."),
    ] = None,
    resample: Annotated[
        str,
        Field(
            description="3D raster on a coarser grid: mean (block mean, keeps small objects as mixtures), "
            "nearest (one voxel per pixel, fast), or auto (mean up to 5e9 native voxels)."
        ),
    ] = "auto",
) -> str:
    """Read a GRASS map through GRASS: export a window to a cached file any tool can open, or read point spectra.

    GRASS maps are not readable by GDAL here. The export path can be passed to every other tool;
    a grass: name can also be passed directly (whole map at a bounded resolution).
    """
    from . import grass_io

    gm = grass_io.parse(map)
    if points and gm.kind != "raster_3d":
        raise ValueError(f"points= reads spectra from a 3D raster; <{gm.full}> is a {gm.kind}.")
    info = {
        "map": gm.full,
        "kind": gm.kind,
        "project": str(gm.project),
        "header": grass_io.header(gm) if gm.kind != "vector" else None,
    }
    meta = grass_io.hyper_meta(gm)
    if meta:
        info["hyper"] = {k: v for k, v in meta.items() if k not in ("wavelength", "fwhm")}
        info["hyper"]["bands_nm"] = (
            [round(meta["wavelength"][0], 1), round(meta["wavelength"][-1], 1), len(meta["wavelength"])]
            if meta.get("wavelength")
            else None
        )
    if points:
        wl, sp = grass_io.spectra_at(gm, [tuple(p[:2]) for p in points])
        info["spectra"] = [
            {"x": p[0], "y": p[1], "values": [None if not np.isfinite(v) else round(float(v), 5) for v in row]}
            for p, row in zip(points, sp)
        ]
        info["wavelengths"] = [round(float(x), 2) for x in wl]
        info["guide"] = "To name a material, call spectral_match with this grass: name and lon/lat (read at full resolution)."
        return _dump(info)
    out = grass_io.export(gm, tuple(window) if window else None, res, resample=resample)
    info["file"] = str(out)
    info["guide"] = "Pass this file to geovision_analyze, view_image, describe_image, target_detect or spectral_match."
    return _dump(info)


@server.tool(annotations=RO)
def geolocate_prior(
    path: PathArg,
    top_k: int = 5,
    labels: Annotated[
        list[str] | None,
        Field(
            description="Optional candidate places (countries, regions, cities) for StreetCLIP to rank "
            "zero-shot, e.g. the countries GeoCLIP's guesses fall in; the top 10 are returned."
        ),
    ] = None,
) -> str:
    """GeoCLIP top-k GPS guesses for a ground photo without GPS (a prior to verify, not an answer);
    with labels, also StreetCLIP's ranking of those places."""
    from . import models
    from .util import resolve_path

    p = resolve_path(path)
    out = models.geoclip_predict(p, top_k)
    if labels:
        out["streetclip"] = models.streetclip_rank(p, labels)
    return _dump(out)


@server.tool(annotations=RO)
def rank_labels(
    path: PathArg,
    labels: Annotated[
        list[str],
        Field(
            min_length=1,
            max_length=64,
            description="1 to 64 competing descriptions, best as short captions ('a photo of a harbour'), "
            "including one such as 'none of these' or 'other'.",
        ),
    ],
    model: Annotated[
        Literal["clip", "streetclip"],
        Field(description="clip for any description; streetclip when the labels are places (countries, regions, cities)."),
    ] = "clip",
) -> str:
    """Which of these descriptions fits this photo best (zero-shot): scene type, object class, season, weather, material.

    The probabilities only compare the labels given: they are a softmax over them and always sum to 1, so one label
    wins even when none fits. Always include a "none of these" or "other" label to get a meaningful answer,
    but CLIP matches such a label weakly: a wrong label can still beat it, so check the winner against the image.
    The 10 most probable labels are returned.
    """
    from . import models
    from .util import resolve_path

    rank = {"clip": models.clip_rank, "streetclip": models.streetclip_rank}[model]
    return _dump(rank(resolve_path(path), labels))


@server.tool(annotations=RO)
def local_data_near(lat: float, lon: float, radius_km: float = 5, limit: int = 40) -> str:
    """Local GIS layers, imagery, LiDAR and GRASS mapsets (GISDATA, RSDATA, grassdata) that cover a place."""
    from .catalog import near

    return _dump(near(lat, lon, radius_km, limit))


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False))
def catalog_build(max_seconds: Annotated[float, Field(description="Time budget; call again to resume.")] = 240) -> str:
    """Index (or refresh) the local data catalogue. Writes only ~/.cache/geovision/catalog.sqlite."""
    from .catalog import build

    return _dump(build(max_seconds=max_seconds))


@server.tool(annotations=RO)
def find_photos(
    text: Annotated[
        str | None, Field(description="What the photo shows, as a short English caption, e.g. 'an aerial photo of a harbour'.")
    ] = None,
    like: Annotated[str | None, Field(description="Or the absolute path of an example photo, to find similar ones.")] = None,
    top_k: Annotated[int, Field(ge=1, le=100)] = 10,
) -> str:
    """Local photos (JPEG, PNG, WebP under ~/RSDATA) that best match a description or an example photo, by CLIP:
    ranked paths with cosine scores. Give text or like, not both. Needs photo_index_build once."""
    from .photosearch import search
    from .util import resolve_path

    return _dump(search(text, resolve_path(like) if like else None, top_k))


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False))
def photo_index_build(max_seconds: Annotated[float, Field(description="Time budget; call again to resume.")] = 240) -> str:
    """Index (or refresh) the local photos for find_photos. Writes only ~/.cache/geovision/photos.sqlite."""
    from .photosearch import build

    return _dump(build(max_seconds=max_seconds))


@server.tool(annotations=RO)
def capabilities() -> str:
    """What is available on this machine: external programs, reference data, model weights, spectral library."""
    from . import models
    from .geonames import status as geonames_status
    from .geonames_names import status as geonames_names_status
    from .speclib import store_root
    from .util import gadm_path, natural_earth_dir, which

    progs = {
        c: bool(which(c))
        for c in ("exiftool", "pdal", "tesseract", "gdalinfo", "grass", "saga_cmd", "otbcli_BandMath", "ffprobe")
    }
    return _dump(
        {
            "programs": progs,
            "natural_earth": natural_earth_dir().exists(),
            "gadm": gadm_path().exists(),
            "geonames": {**geonames_status(), **geonames_names_status()},
            "spectral_library": str(store_root()) if store_root().exists() else None,
            "model_adapters": models.status(),
            "model_weights_on_disk": models.inventory(),
        }
    )


@server.tool(annotations=RO)
def function_guide(
    name: Annotated[str | None, Field(description="Function keyword, e.g. 'port', 'oil', 'solar'. Empty for all.")] = None,
) -> str:
    """How functions of places look from above and which OSM tags name them."""
    from .context import function_guide as fg

    return _dump(fg(name))


@server.resource(
    "geovision://clues",
    mime_type="application/json",
    description="Geolocation clues: driving side, scripts, diacritics, checklists.",
)
def res_clues() -> str:
    from .util import load_data

    return _dump(load_data("geoclues.json"))


@server.resource(
    "geovision://spectral-features", mime_type="application/json", description="Diagnostic absorption features (nm)."
)
def res_spectral() -> str:
    from .util import load_data

    return _dump(load_data("spectral_features.json"))


@server.resource(
    "geovision://lidar-classes", mime_type="application/json", description="ASPRS LAS classes and IGN LiDAR HD extras."
)
def res_lidar() -> str:
    from .util import load_data

    return _dump(load_data("asprs_classes.json"))


@server.resource(
    "geovision://functions", mime_type="application/json", description="Place functions: OSM tags and overhead signatures."
)
def res_functions() -> str:
    from .util import load_data

    return _dump(load_data("osm_functions.json"))


@server.prompt(title="Geolocate a ground photo")
def geolocate_photo(path: str) -> str:
    """Structured reasoning to find where a ground photo was taken."""
    return (
        f"Geolocate the photo {path}.\n1. geovision_analyze and read_metadata: use GPS if present, but check it against content.\n"
        "2. view_image; list clues by category (resource geovision://clues): script, signs, driving side, vegetation, "
        "architecture, terrain, sun.\n3. read_text for signs; script_hints on any text.\n4. Optionally geolocate_prior "
        "(GeoCLIP) as a prior.\n5. For each candidate region: name_place, sun_check against shadows, and run context_plan "
        "queries to confirm landmarks.\n6. Give the best estimate with radius and confidence, and the decisive clues."
    )


@server.prompt(title="Interpret an overhead image")
def interpret_overhead(path: str) -> str:
    """Interpret aerial, satellite or drone imagery: land use, infrastructure, functions."""
    return (
        f"Interpret {path}.\n1. geovision_analyze (scale, place, modality measures).\n2. view_image in the relevant styles "
        "(true, cir, swir, ndvi, thermal, sar); zoom with window on details.\n3. Size objects with the pixel size before "
        "naming them; use function_guide for overhead signatures.\n4. Confirm names and functions with context_plan "
        "(Overpass themes matching what you see) and local_data_near.\n5. Report: land cover shares, infrastructure and "
        "their functions, activity indicators (heat, vessels, construction), with confidence."
    )


def main() -> None:
    server.run()


if __name__ == "__main__":
    main()
