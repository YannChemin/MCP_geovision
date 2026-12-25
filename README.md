# geovision-mcp

An offline [MCP](https://modelcontextprotocol.io) server that gives an LLM
"geovision": the ability to understand the place on Earth shown by an image
it is handed. It recognises the kind of data, reads its metadata,
measures what the pixels show, names the place from local reference data,
checks time against the sun, and tells the LLM which external queries
(OpenStreetMap, Wikidata, news, thematic maps, national cadastre) would add
context.

**It never downloads anything.** It reads the files it is given, local
reference data and local model weights. Missing context comes back as
ready-to-run queries, and the LLM runs whichever its environment allows.

## What it recognises

| Modality | How it is recognised | What is measured |
|---|---|---|
| Ground photo, 360 panorama | EXIF, GPano, aspect ratio | GPS, UTC time, sun position, scene cues (sky, vegetation, built lines), OCR and script -> country |
| Drone / aerial photo | DJI/Autel XMP (relative altitude, gimbal) | ground sampling distance, footprint, nadir/oblique, look-point offset |
| Satellite / aerial RGB | georeferenced 8-bit raster | place, scale, local data covering it |
| Multispectral | band wavelengths (metadata, ENVI header, Sentinel-2/Landsat names, MicaSense/Sequoia XMP) | NDVI, (M)NDWI, NDBI, NBR, NDSI, BSI, cover fractions, cloud and haze |
| Hyperspectral (ENVI, GeoTIFF, EMIT NetCDF) | >= 30 bands with wavelengths | indices, continuum-removed absorption features, material matching against the local spectral library; quality checks: undeclared fill, saturation written as no-data (bands missing inside valid spectra), water-vapour residuals, spikes |
| Thermal (radiometric FLIR R-JPEG, LST rasters) | FLIR/DJI thermal blocks, Planck constants, value ranges | temperatures, hotspots |
| SAR (GRD, SLC) | complex type, polarisation names, speckle statistics | backscatter in dB, dark (water/slick) and bright (metal/urban) shares, ships on water |
| DEM / DSM | smooth single band in an elevation range | relief, slope, landform |
| LiDAR (LAS/LAZ/COPC) | LASF header | CRS (GeoKeys, WKT VLR/EVLR), ASPRS + IGN LiDAR HD classes, heights above ground, unclassified objects |
| Thematic map, video, other point clouds | colour tables, extensions, DJI SRT sidecars | type and next steps |

Non-visual data is rendered by `view_image` into pictures the LLM can read:
true colour, colour infrared, SWIR, NDVI, thermal palette, SAR in dB,
hillshaded elevation, LiDAR elevation / height above ground / class maps.

## Tools

| Tool | Purpose |
|---|---|
| `geovision_analyze` | One call: type, where, when, measures, local data, context requests |
| `view_image` | Render any input as a PNG (with zoom window and band choice); `as_text=true` for a text description |
| `describe_image` | The scene in words from measurements and object detection, for models that cannot see images |
| `identify_type`, `read_metadata` | Modality with evidence; EXIF/XMP/GPS/footprint |
| `name_place` | Offline reverse geocoding: country, region, districts, towns, ranges, rivers, coast, tile ids |
| `context_plan` | Overpass, Wikidata SPARQL, Wikipedia, Wikimapia, GeoNames, Overture, WorldCover, Copernicus DEM, STAC, GDELT, ReliefWeb, FIRMS, national sources (FR, US, GB) |
| `sun_check` | Sun position; time of day from shadow direction and length (chronolocation) |
| `read_text`, `script_hints` | OCR of signs (Tesseract), Unicode scripts and diacritics -> candidate countries, places named in the text |
| `match_place_names` | Text read in the image (by OCR or by the model) -> GeoNames places of that name in any language or script, ranked, with a vote per country |
| `spectral_match` | SAM / continuum-removed SAM against the local spectral library store |
| `target_detect` | Where a material is in a hyperspectral cube (ACE, matched filter, CEM) from library records, cube pixels or given spectra; RX anomalies. A GRASS cube can be scored at full resolution, streamed tile row by tile row; saturated spectra are scored on the bands they keep |
| `lidar_products` | Grids from a classified point cloud (LAS/LAZ/COPC file or folder of tiles, e.g. IGN LiDAR HD): terrain, surface, height above ground (0 over water and over compact areas with no return, so no facets across ponds), dominant class, tree tops, buildings, no-return areas |
| `embedding_context` | 10 m context from AlphaEarth annual embeddings saved locally: the place across years, where similar places are, and what changed between two years |
| `unmix` | How much of each pixel is each material (fully constrained, non-negative or sparse unmixing), with endmembers from libraries, cube pixels, given spectra or found in the cube |
| `grass_map` | GRASS rasters, 3D rasters and vectors read through GRASS: export a window (3D rasters as block means, or nearest voxel), or full-resolution point spectra. Every path also accepts `grass:<project>/<mapset>/<map>` |
| `locate_in_reference` | Pin a frame on a local georeferenced reference: SIFT, then RoMa (dense learned matcher on the OpenCL device through matchcl, local weights) across sensors and dates; a query smaller than the reference is searched inside it; a georeferenced query gets its offset in metres and a plausibility check of the matched footprint |
| `georef_point` | Lon/lat of a point seen in a georeferenced image |
| `detailed_objects` | SAM 3 (sam3cl, OpenCL) behind YOLO: `describe_image` and `detect_objects` answer at once with YOLO and, when a GPU check and small benchmark show the GPU takes a full pass (68 vehicle and roof prompts, plus any given; 13 composites on a cube) within an hour, launch SAM 3 in the background; this tool gives its state, partial and final objects, or the GPU capability |
| `land_cover` | IGN FLAIR-HUB land cover (19 classes) through `flairhubcl`, when installed with a downloaded model: the image is averaged to 0.2 m and stretched to 8 bits as the models expect; class shares and the class map |
| `earthdial_opinion` | A second opinion in words from EarthDial through `edcl`, when installed with converted weights: caption, question, object boxes (pixel and WGS84 corners), land-cover class or change between two dates; RGB, or multispectral with `norm`; always offline (`--no-download`), cached per image and question |
| `hyper_features`, `hyper_probe`, `hyper_denoise` | HyperSIGMA hyperspectral analysis through `hscl` (OpenCL), when installed: per-tile features, a dense similarity map and k-means clusters as a background job; a linear probe against a label raster with overall and per-class agreement; denoising graphs. Cubes are files or GRASS 3D rasters (hscl reads them natively); window them to the memory (the dense map is about 3 KB/pixel) |
| `detect_objects`, `geolocate_prior` | Local detectors (YOLO/DOTA, Delineate Anything) and GeoCLIP, when installed; a spectral cube is detected on true colour and about a dozen band composites (at least five VIS/NIR/SWIR), merged; all vehicle types (ground, sea, air) are reported by default, and roof types come with the SAM 3 pass |
| `rank_labels` | Which of the descriptions given fits a photo best (scene type, object class, season, weather, material), by CLIP zero-shot, or StreetCLIP for place names, when installed; the probabilities compare only the labels given, so include a "none of these" label |
| `find_photos`, `photo_index_build` | Local photos (JPEG, PNG, WebP under `~/RSDATA`) that best match a description or an example photo, by CLIP: ranked paths with cosine scores. The index is built once and refreshed on request; map tile caches (`z<level>` folders) are skipped |
| `local_data_near`, `catalog_build` | Local GIS layers, imagery and LiDAR covering a place |
| `capabilities`, `function_guide` | What is installed; how place functions look from above and their OSM tags |

Resources: `geovision://clues`, `geovision://spectral-features`,
`geovision://lidar-classes`, `geovision://functions`. Prompts:
`geolocate_photo`, `interpret_overhead`.

## Local data it uses

| Data | Default | Variable |
|---|---|---|
| Natural Earth 10 m (public domain), including `ne_10m_time_zones` for local-to-UTC time | `~/GISDATA/NaturalEarth` | `GEOVISION_NATURAL_EARTH` |
| GADM levels (non-commercial: flagged in output) | `~/GISDATA/GADM/gadm_410-levels.gpkg` | `GEOVISION_GADM` |
| GeoNames `allCountries.zip` (CC BY 4.0): localities, named features, IANA time zones; indexed once into `allCountries.sqlite` (coordinates) and `allCountries_names.sqlite` (all names, for sign matching) beside it; `featureCodes_en.txt` beside it names every feature code | `~/GISDATA/GeoNames` | `GEOVISION_GEONAMES` |
| Catalogue roots (GIS layers, imagery, GRASS projects) | `~/GISDATA:~/RSDATA:~/grassdata` | `GEOVISION_DATA_ROOTS` |
| Spectral library store (Hive Parquet) | `~/grassdata/hyperspeclib`, else `~/DBDATA/hyperspeclib` | `GEOVISION_SPECLIB` |
| Model weights | `~/models` | `GEOVISION_MODELS` |
| Cache (catalogue index) | `~/.cache/geovision` | `GEOVISION_CACHE` |
| RoMa match cache, keyed on image content; `=0` runs the matcher on every call | `~/.cache/geovision/roma` | `GEOVISION_ROMA_CACHE` |

Data that is missing locally should be downloaded once into the default
folder (`~/RSDATA` imagery, `~/GISDATA` layers, `~/DBDATA` databases) and
read from there, not streamed on the fly; the context requests say so.

## Install

GDAL, OpenCV, pyproj, shapely and numpy come from Debian, so the venv sees
the system packages:

```bash
cd ~/dev/MCP_geovision
./install.sh            # venv + package, then registers in every LLM client found
./install.sh --dry-run  # show what it would change in the client configs
```

`geovision register` finds the clients installed on the machine and adds the
server to each: Claude Code (through `claude mcp`), Claude Desktop, Cursor,
Windsurf, VS Code / VSCodium (`mcp.json`), Cline and Roo Code, Gemini CLI, Qwen
Code, LM Studio, Amazon Q, Kiro, OpenCode, Crush, Zed, OpenAI Codex CLI and
Mistral Vibe. Goose and Continue (YAML) get the snippet to paste. Only clients
that are present are touched; every file is backed up
(`*.bak-geovision-<time>`) and edited in place, so comments survive (Zed, VS
Code); a second run changes nothing. Options: `--dry-run`, `--uninstall`,
`--only zed opencode`, `--text-only`.

### The tools, in one go: `install_tools.sh`

geovision works with what is installed and says what is missing
(`geovision capabilities`); it never installs a tool or downloads anything
itself. The tools below are separate programs, installed by whoever installs
geovision, before geovision uses them. `install_tools.sh` does all of it in
one run, when you choose to run it:

```bash
./install_tools.sh --list      # the repositories and the group each belongs to
./install_tools.sh --dry-run   # the commands it would run
./install_tools.sh             # apt, clones, .deb builds, PDAL, GRASS addons, geovision
./install_tools.sh --only refs     # the reference clones (ports' tests, provenance)
```

It asks before `sudo apt install` (`--yes` does not), clones only what is
missing in `~/dev` (`--dev-dir`), and never pulls, resets or deletes an
existing tree. The OpenCL tools are built as Debian packages
(`dpkg-buildpackage`) and installed with `apt`. Model weights are not part of
it: each tool fetches its own once, on its first run or with its fetch
command, into `~/models`; after that everything runs offline.

Debian packages it installs: build tools and `debhelper`; OpenCL
(`ocl-icd-opencl-dev`, `opencl-c-headers`, `clinfo`, `intel-opencl-icd`,
`mesa-opencl-icd`, `pocl-opencl-icd`); `libgdal-dev`, `libgeos-dev`,
`libopenblas-dev`, `libcurl4-gnutls-dev`; `gdal-bin`, `python3-gdal`,
`python3-opencv`, `python3-pyproj`, `python3-shapely`, `python3-numpy`,
`python3-torch` (only to convert checkpoints and regenerate reference values in the OpenCL
tools' own tests; geovision never imports it), `ffmpeg`, `libimage-exiftool-perl`, `tesseract-ocr`
(+ `eng`, `fra`) for OCR; `grass-core`, `grass-dev`. `uv` is not in Debian:
install it from https://docs.astral.sh/uv/.

Sources, cloned into `~/dev` (`git clone <URL> ~/dev/<name>`):

| Name | Clone URL | Used for |
|---|---|---|
| **Monitoring** | | |
| MetaMonitor | https://github.com/YannChemin/MetaMonitor | progress bars of every long job (`mmctl`) |
| **Object detection & segmentation (OpenCL)** | | |
| yolo_opencl | https://github.com/YannChemin/yolo_opencl | `yolocl`: YOLO detection, oriented boxes, segmentation |
| ultralytics | https://github.com/ultralytics/ultralytics | read by `yolocl-export` to convert `.pt` models |
| sam3_opencl | https://github.com/YannChemin/sam3_opencl | `sam3cl`: SAM 3 open-vocabulary segmentation |
| sam3 | https://github.com/facebookresearch/sam3 | SAM 3 reference |
| delineate_opencl | https://github.com/YannChemin/delineate_opencl | field boundaries (Delineate Anything) |
| Delineate-Anything | https://github.com/Lavreniuk/Delineate-Anything | Delineate Anything reference |
| **Matching and geolocation (OpenCL)** | | |
| matching_opencl | https://github.com/YannChemin/matching_opencl | `matchcl`: RoMa, Efficient LoFTR and DISK dense matching on OpenCL - the `locate_in_reference` tool. Packages `matchcl`, `libmatchcl0`, `libmatchcl-dev`, `python3-matchcl`, **0.1.1 or later** (0.1.0 has no `matchcl_search`, so no chip-in-scene search), **0.1.2 or later where the process stays up** - the MCP server: 0.1.1 leaves its run state allocated on every same-size match, a few MB per `locate()`. Weights: `matchcl fetch roma`, `~/models/roma` |
| clip_opencl | https://github.com/YannChemin/clip_opencl | `clipcl`: CLIP and StreetCLIP zero-shot labels and GeoCLIP GPS priors on OpenCL - the `rank_labels` tool (CLIP, or StreetCLIP for places), the `find_photos` tool (CLIP embeddings) and the `geolocate_prior` tool (StreetCLIP ranks the places given in its `labels`). Packages `clipcl`, `libclipcl0`, `libclipcl-dev`, `python3-clipcl`, 0.1.0 or later (StreetCLIP optional, CC-BY-NC-4.0). Weights: `clipcl fetch`, `~/models/geoclip` |
| **Model ports (OpenCL), not published yet** | | |
| flairhub_opencl | https://github.com/YannChemin/flairhub_opencl | `flairhubcl`: IGN FLAIR-HUB land cover, the `land_cover` tool (0.1.1 or later recommended) |
| FLAIR-HUB | https://github.com/IGNF/FLAIR-HUB | FLAIR-HUB reference |
| earthdial_opencl | https://github.com/YannChemin/earthdial_opencl | `edcl`: EarthDial answers in words, the `earthdial_opinion` tool (0.1.0 or later) |
| EarthDial | https://github.com/hiyamdebary/EarthDial | EarthDial reference |
| Pillow | https://github.com/python-pillow/Pillow | bicubic resampling reference for `edcl` |
| sentencepiece | https://github.com/google/sentencepiece | tokenizer reference for `edcl` |
| hypersigma_opencl | https://github.com/YannChemin/hypersigma_opencl | `hscl`: HyperSIGMA hyperspectral features, denoising, clusters, linear probe - the `hyper_features` / `hyper_probe` / `hyper_denoise` tools (0.1.0 or later) |
| HyperSIGMA | https://github.com/WHU-Sigma/HyperSIGMA | HyperSIGMA reference |
| **Point clouds** | | |
| PDAL | https://github.com/PDAL/PDAL | `pdal` for LiDAR HD (not in Debian 13; built into `~/.local`) |
| **GRASS GIS addons** | | |
| i.sam.opencl | https://github.com/YannChemin/i.sam.opencl | SAM 1 in GRASS |
| i.sam2.opencl | https://github.com/YannChemin/i.sam2.opencl | SAM 2 in GRASS |
| i.sam3.opencl | https://github.com/YannChemin/i.sam3.opencl | SAM 3 in GRASS |
| i.sen2sr.opencl | https://github.com/YannChemin/i.sen2sr.opencl | Sentinel-2 super-resolution |
| i.maestro.opencl | https://github.com/YannChemin/i.maestro.opencl | MAESTRO land cover |
| i.delineate.opencl | https://github.com/YannChemin/i.delineate.opencl | field boundaries in GRASS |
| i.hyper.lib_usgs | https://github.com/YannChemin/i.hyper.lib_usgs | spectral library: USGS splib07 |
| i.hyper.lib_ecosis | https://github.com/YannChemin/i.hyper.lib_ecosis | spectral library: EcoSIS |
| i.hyper.lib_relab | https://github.com/YannChemin/i.hyper.lib_relab | spectral library: RELAB |
| i.hyper.lib_gsti | https://github.com/YannChemin/i.hyper.lib_gsti | spectral library: GSTI leaf traits |
| i.hyper.speclookup | https://github.com/YannChemin/i.hyper.speclookup | lookup over the shared spectral store |
| openspeclib | https://github.com/null-jones/openspeclib | validated spectral library store |
| **Reference clones (`--only refs`, cloned for provenance and the ports' own tests, never imported by geovision)** | | |
| geo-clip | https://github.com/VicenteVivan/geo-clip | GeoCLIP: the network `clipcl` was ported from (its weights come from `clipcl fetch`) |
| clip-vit-large-patch14 | https://github.com/ourml/clip-vit-large-patch14 | CLIP ViT-L/14 files `clipcl` reads (`model.safetensors`, 1.7 GB) |
| RoMa | https://github.com/Parskatt/RoMa | the dense matcher `matchcl` was ported from (weights: `matchcl fetch roma`) |
| RoMaV2 | https://github.com/Parskatt/RoMaV2 | dense matching, version 2 (the refiners `matchcl` carries) |
| MatchAnything | https://github.com/zju3dv/MatchAnything | cross-modality matching (optical-SAR, thermal, map): the Efficient LoFTR weights `matchcl fetch eloftr` downloads |
| olmoearth_pretrain | https://github.com/allenai/olmoearth_pretrain | OlmoEarth foundation model |
| olmoearth_projects | https://github.com/allenai/olmoearth_projects | OlmoEarth fine-tuned heads |
| MAESTRO | https://github.com/IGNF/MAESTRO | MAESTRO reference |
| segment-geospatial | https://github.com/opengeos/segment-geospatial | SAM 1/2 Python reference |
| ThinkGeo | https://github.com/mbzuai-oryx/ThinkGeo | ThinkGeo benchmark scoring (TODO item 11) |

The repositories marked "not published yet" are cloned only once they are
public; until then the script skips them with a warning.

### Models that cannot see images

`view_image` returns a picture. For a client whose model takes no images
(e.g. a local Llama), register it with `--text-only`
(`geovision register --only opencode --text-only`): this sets
`GEOVISION_TEXT_ONLY=1` for that client, and `view_image` then answers with
`describe_image`'s measured description: layout on a 3x3 grid (land-cover-like
classes, or warmer/cooler, strong/weak echoes, heights above ground), straight
line structure, detected objects (counts, positions, sizes in metres,
alignment), text on signs and the places it names, type, place and time. Any
model can also call `describe_image` directly.

Object detection uses the first available of:

1. `yolocl` (YOLO on OpenCL, `apt install yolocl`): the command in
   `GEOVISION_YOLOCL`, else `yolocl` on `PATH`. Models are `.yolocl` files
   made by `yolocl-export`, looked up in `~/models/yolo`, `$YOLOCL_MODEL_PATH`,
   `~/.local/share/yolocl/models` and `/usr/share/yolocl/models`, medium
   size first. Overhead images use the DOTA `-obb` models (planes, ships,
   vehicles, storage tanks, courts, bridges, roundabouts...), tiled when the
   image is larger than 1.5 times the model input; ground photos use the COCO
   detection or segmentation models. Ground photos also get the Cityscapes
   `-sem` class map per grid cell (road, building, vegetation, sky, people,
   cars...) and the ImageNet `-cls` top three. A photo with no camera EXIF
   and no georeferencing runs both detectors, since its viewpoint is
   unknown. The command is
   `{exe} -m {model} -f json -c {conf} -q {extra} {image}`
   (override with `GEOVISION_YOLOCL_ARGS`); the OpenCL device follows
   `YOLOCL_DEVICE`. On the Iris Xe at full clocks each model takes 0.2 to 0.6 s
   on a 1920 x 1080 photo;
2. none: the answer names the packages to install (`yolocl`,
   `yolocl-export`) and the rest of the description still works. There is no
   PyTorch fallback.

Optional Debian programs it uses when present:

```bash
sudo apt install libimage-exiftool-perl     # full EXIF/XMP, FLIR radiometric data
sudo apt install tesseract-ocr tesseract-ocr-osd tesseract-ocr-fra tesseract-ocr-ara \
                 tesseract-ocr-rus tesseract-ocr-hin tesseract-ocr-chi-sim   # OCR of signs
```

Object detection and field boundaries run only through OpenCL packages, with
no PyTorch fallback: YOLO through `yolocl`, Delineate Anything through
`delineatecl` (`apt install delineatecl`, then `delineatecl-fetch --from
~/models/delineate` converts the checkpoints already there; the fields come
back as a GeoPackage with areas in hectares). CLIP,
GeoCLIP and StreetCLIP run through `clipcl` (package `python3-clipcl`, see the
clip_opencl row above): `clipcl fetch` downloads the CLIP and GeoCLIP weights
into `~/models` once, and `clipcl fetch streetclip` adds the optional
StreetCLIP (CC-BY-NC-4.0).

## Command line

```bash
geovision analyze <file> [--json] [--deep]
geovision view <file> -o preview.png [--style cir|swir|ndvi|thermal|sar|hillshade|height|classification]
geovision place <lat> <lon>
geovision catalog [roots...]      # index local data; progress in MetaMonitor
geovision photos [folders...]      # index local photos for find_photos (CLIP); progress in MetaMonitor
geovision geonames [--force] [--names]  # index the GeoNames dump once (--names: all alternate names too)
geovision match "text" [--lat --lon]    # places named in a text
geovision register [--dry-run] [--uninstall] [--only ...] [--text-only]  # add to LLM clients
geovision capabilities
```

The catalogue build reports progress to MetaMonitor
(https://github.com/YannChemin/MetaMonitor) through the slot
`geovision-catalog`.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Synthetic GeoTIFF, JPEG/EXIF/XMP and LAS fixtures; the place tests skip when
Natural Earth is absent.

## Benchmark: ThinkGeo

`bench/thinkgeo/` runs the ThinkGeo agent benchmark (436 optical queries,
downloaded once to `~/RSDATA/benchmarks/ThinkGeo`) with local models and
geovision's own offline tools in place of the authors' CUDA models and web
search:

```bash
cd bench
python3 -m thinkgeo.run --mode step --model qwen2.5-coder:14b --url http://localhost:11434/v1
python3 -m thinkgeo.run --mode e2e  --model qwen2.5-coder:14b --url http://localhost:11434/v1 \
    --vlm-model qwen2.5vl:3b --vlm-url http://localhost:11434/v1
```

Runs resume where they stopped; `--redo-ids` sets records aside (kept in a
backup file) and runs them again; `--score-only` rescores. Results, with the
power state and timings, go to `runs/<mode>_<model>/`; progress to MetaMonitor
(https://github.com/YannChemin/MetaMonitor). With qwen2.5-coder:14b (20
December 2026): step mode instruction 97.9, tool 90.7, arguments 34.2; end to
end, 12.5 % of answers pass every judge question (local judge, not the
paper's gpt-4o-mini). With qwen2.5:7b as agent (21 December 2026): step mode
97.1, 87.9, 28.9; end to end, tool-name F1 84.6/81.2/81.1 and 11.7 % of
answers (the paper's Qwen2.5-7B-Instruct: 64.9, 51.0, 20.1; 29.3/34.0/36.0, 7.3 %).

## Golden checks on real imagery

Two bench scripts re-measure the matching path end to end. They are run by hand,
not by `pytest`, because they take minutes and want imagery on disk.

```bash
cd bench
# 1. a mosaic of IGN BD ORTHO over any place: keyless WMTS, no account, 0.2 m tiles
python3 fetch_geopf_ortho.py --lon 5.7573 --lat 43.5452 --grid 6 --out ~/RSDATA/GEO_PF/ortho.tif
# 2. cut a 50 m chip and an 80 x 65 m window out of it at 0.25 m and search
python3 search_golden.py --rgb ~/RSDATA/GEO_PF/ortho.tif --fresh
```

`fetch_geopf_ortho.py` reads the service's own `GetCapabilities` for the tile
grid (`HR.ORTHOIMAGERY.ORTHOPHOTOS.L93`, a Lambert-93 matrix, so no Mercator
re-projection), fetches a bounded grid of tiles and writes one georeferenced
GeoTIFF. It needs no key; the portal's own department download of the same
imagery is a 30 GB 7-part archive, which is why a tile grid is used for a 300 m
golden. The imagery is IGN, licence Ouverte: keep it local.

`search_golden.py` picks the window origin by texture on a fixed lattice, writes
the chip and the window, reads the truth back from the two files' own
geotransforms rather than assuming it, and searches the chip with RoMa. Measured
23 December 2026 (Iris Xe, libmatchcl0 0.1.2, 0.25 m cells, four windows):
**0.0 m** offset against the chip's own georeferencing, 834 inliers every time,
and **41.8-56.7 s** across five `--fresh` runs — the script prints the median and
peak of the GPU clock it sampled during its own run, and those five runs give no
clock signature for the 35 % spread, so a timing from this machine carries a
third as its error bar. Use `--fresh`, which sets `GEOVISION_ROMA_CACHE=0`:
`locate` caches matches by image content and answers a repeat in 0.1 s without
touching the GPU, saying `from_cache: true`.

## Scope

Places, landscapes, infrastructure, land use and events.

## Troubleshooting

**Everything OpenCL is suddenly several times slower.** The integrated GPU can
drop to its minimum frequency and stay there under load. The live frequency has
to be read **while work is running**, and read repeatedly: the file reads `0`
when the GPU is idle and the clock keeps boosting for several seconds after work
ends, so one `cat` tells you nothing either way (sampled over 40 s around a 2 s
match: 139 of 198 samples read 0, 58 read the 1300 MHz ceiling).

```bash
timeout 120 sh -c 'while :; do cat /sys/class/drm/card0/gt_act_freq_mhz; \
                   sleep 0.2; done' > /tmp/gpu.log   # beside the run
sort -n /tmp/gpu.log | tail -1        # the peak that run reached
cat /sys/class/drm/card0/gt_max_freq_mhz   # the ceiling (1300 here)
cat /sys/class/power_supply/ACAD/online    # 0 = on battery: the GPU holds back
```

A peak of 100 MHz under load is the stuck case; a peak at the ceiling means the
machine ran as fast as it can and the timing is the tool's own.

Observed here on 23 December 2026: a 200x200 RoMa pair that took 8 s in the
morning took 84 s with `gt_act_freq_mhz` at 100 MHz, and one `locate_in_reference`
failed with `CL_OUT_OF_RESOURCES` from inside a RoMa layernorm; it recovered on
its own. If it repeats, pin a floor:

```bash
echo 400 | sudo tee /sys/class/drm/card0/gt_min_freq_mhz
```

**Timings.** Every number in `README.md` and `README_for_LLM.md` was taken at
full clocks; treat a slow machine, not the tool, as the first explanation. A
non-contiguous numpy array is not a cause: `matchcl` packs it, and interleaved
contiguous / strided / contiguous runs of the same pair measured 18.5 / 12.2 /
20.5 s and 11.4 / 17.9 / 17.7 s, i.e. the spread is the clock, not the strides.
Read that as **±35 %, not ±0**: five runs of the same search on the same day, all
`--fresh`, gave 41.8, 43.2, 43.3, 55.3 and 56.7 s with the GPU at its 1300 MHz
ceiling in every one of them, the sampled clock showing nothing. Quote a timing
here with that bar, or twice.

**A matcher answers "load the matcher again".** A matcher keeps the geometry its
first run fixed. geovision drops the cached one and loads a fresh matcher, so
this is only visible if it calls the tools itself; run the command again.

**`bench/search_golden.py` reports 0.0 s.** It is not a timing failure: `locate`
caches RoMa matches by image content in `~/.cache/geovision/roma`, so the second
run on an unchanged pair never reaches the GPU - the result says
`from_cache: true` when that happens. Pass `--fresh`, which sets
`GEOVISION_ROMA_CACHE=0`.

## Licence

Unlicense (public domain). See `LICENSE`.
