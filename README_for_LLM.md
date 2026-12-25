# README for LLM agents: geovision-mcp

This file is for a language model (or a new developer) taking over work on this
repository. It records the goal, the design rules, the code map, how to run and
test, the development history, what was learned, and the open work. The user
README (`README.md`) covers installation and tool use; read it too.

State as of 16 December 2026. Licence: Unlicense (no copyright line).

---

## 1. Goal

geovision is a **Model Context Protocol (MCP) server that lets a language model
understand images of the world**:

- recognise the **kind of image**: ground photo, 360 panorama, drone, aerial,
  satellite RGB, NIR, thermal (radiometric or rendered), SAR, multispectral,
  hyperspectral, DEM, LiDAR, vector layers, scanned maps, video;
- **name and contextualise the place**: country, region, commune, nearby named
  features, physical setting, time zone, tile identifiers;
- put a **time** on it (UTC, sun position) and check it against shadows;
- **measure what the data shows**: spectral indices and absorption features,
  temperatures, backscatter, relief, LiDAR classes and heights;
- identify **objects, infrastructure and their functions**, with physical
  plausibility checks;
- tell the model **which outside sources** would confirm or add context, without
  fetching them itself.

It is built from Debian programs and open-source tools already on the machine,
plus local data and model weights.

## 2. Non-negotiable design rules

1. **The server never downloads anything.** No network calls at run time
   (`HF_HUB_OFFLINE=1` is set at package import). When outside context helps,
   `context_plan` returns ready-made requests and the LLM decides whether to
   run them.
2. **Download once, read locally.** Missing datasets are named with the folder
   to download them into once, never streamed:
   - `~/RSDATA`: imagery and LiDAR;
   - `~/GISDATA`: GIS layers (Natural Earth, GADM, GeoNames);
   - `~/DBDATA`: spectra;
   - `~/models`: weights.
3. **Evidence with every claim.** Each conclusion carries the measurements it
   rests on and a confidence.
4. **Fail loudly, never guess silently.** Undeclared fill, saturation,
   atmospheric residuals and implausible detections are reported as such.
5. **YOLO goes through `yolocl` (OpenCL)**: source
   https://github.com/yannchemin/yolo_opencl (clone `~/dev/yolo_opencl`), Debian
   packages `yolocl`, `libyolocl0`, `libyolocl-dev` 0.1.0. No Ultralytics
   fallback (removed 18 December 2026, TODO item 13). **Delineate Anything**
   (field-parcel delineation) runs through `delineatecl` (`delineate.py`,
   `~/dev/delineate_opencl`; TODO item 14), also with no PyTorch fallback.
6. **Progress reporting** for long jobs goes to MetaMonitor
   (https://github.com/YannChemin/MetaMonitor), for example
   `catalog.build` writes a slot.

User-level rules from `~/.claude/CLAUDE.md` also apply:

- **Git**: never commit or push. The user commits, and their commit message is
  always the single word `update`.
- **Credits**: no tool attribution in published work.
- **Style**: Python formatted with `ruff format`, Sphinx-style docstrings,
  Unlicense headers.
- **Measurements**: benchmark only on mains power, and log the `upower` state.

## 3. Repository map

```
MCP_geovision/
├── install.sh            uv venv --system-site-packages, editable install, then `geovision register`
├── pyproject.toml        package geovision-mcp 0.1.0; scripts geovision, geovision-mcp
├── README.md             user documentation
├── README_for_LLM.md     this file
├── src/geovision/        about 7 000 lines of Python
└── tests/geovision_test.py   29 pytest tests on synthetic files (no network, no external data)
```

### Modules (`src/geovision/`)

| Module | Role |
|---|---|
| `mcp_server.py` | MCP entry point: 20 tools, 4 resources, 2 prompts |
| `cli.py` | `geovision analyze / view / place / catalog / geonames / match / register / capabilities` |
| `report.py` | `analyse()`: the full pipeline (type, metadata, branch per data kind, where, when, context, local data); `vector_summary()` |
| `sniff.py` | type and platform recognition with evidence; for hyperspectral cubes, a drone below 0.25 m pixels, airborne below 5 m, satellite above |
| `meta.py` | EXIF and XMP through ExifTool or exifread; GPS, gimbal, UTC capture time, clock warnings, footprint |
| `raster.py` | GDAL helpers: `read_sample` (no-data to NaN, average or nearest decimation), band wavelengths, `envi_header_time` |
| `emit.py` | EMIT NetCDF (geolocation lookup table, bands, time) |
| `thermal.py` | FLIR and DJI radiometric blocks (ExifTool, Planck constants) |
| `lidar.py` | LAS/LAZ/COPC header, PDAL or laspy sample, classes, height above ground, rasterisation |
| `analysis.py` | indices, `mask_fill`, `missing_bands` / `complete_mean` / `saturation_report`, `residual_bands`, `spectrum_features`, thermal, SAR and DEM statistics (`DEM_SENTINELS`), RGB cues |
| `render.py` | `view_image` styles: auto, true, cir, swir, ndvi, thermal, sar, hillshade, elevation, height, classification, bands |
| `describe.py` | text-only description: viewpoint, 3×3 colour layout, `fill_mask`, yolocl detector chain with tiling, size plausibility (`LENGTH_RANGE_M`), Cityscapes and ImageNet scene models, `to_text` |
| `speclib.py` | `query_spectrum` and `match`: continuum-removed SAM against the Hive Parquet spectral library; `get_records` by id or pattern |
| `target.py` | `detect()`: ACE, matched filter, CEM and RX over a cube, targets from library records, cube pixels or named spectra (`target_spectra`); score GeoTIFF in `~/.cache/geovision/targets`. `detect_grass()`: the same at a GRASS 3D raster's full resolution, streamed by tile rows, background from a nearest-voxel export (keeps full-resolution noise). Internals `_prepare` / `_score_rows` / `_finish` shared by both |
| `alphaearth.py` | AlphaEarth annual embeddings from local `aef_<year>_*.tif` under `~/GISDATA/AlphaEarth` (`GEOVISION_AEF`): dequantise (v/127.5)^2 sign(v); `profile` (year-to-year 1 - cosine at a point), `similar` (cosine map, largest blobs), `change` (1 - cosine between years, threshold max(0.2, median + 6 robust sd)); rasters to `~/.cache/geovision/alphaearth`; `report.analyse` adds the profile when a file covers the place. Never downloads |
| `sam3.py` | SAM 3 through `/usr/bin/sam3cl` (deb `sam3cl`/`libsam3cl0`, weights `~/models/sam/sam3/sam3.pt`, always `-n` offline). `devices()` parses `sam3cl --list-devices`; `pick_gpu` (dgpu first, `GEOVISION_SAM3_DEVICE`); `benchmark()` 512 px synthetic image with 1 and 5 prompts -> fixed_s, per_prompt_s, cached in `~/.cache/geovision/sam3/bench.json` keyed by device, sam3cl version and power (ac/battery); `capability()` heavy if GPU, >= 6 GiB and full pass <= `GEOVISION_SAM3_MAX_S` (3600 s). `launch()` -> detached `python -m geovision.sam3 <jobdir>`, one at a time (flock `gpu.lock`), true colour then composites (2048 px), tiles of 1008 above 1600 px, status.json rewritten after every pass (partial merge + size summary), MetaMonitor slot `geovision-sam3-<job>`. Iris Xe (NEO, ac, full clocks): 10.5 s + 2.5 s/prompt, 68 prompts 180 s/pass, 13 passes about 39 min |
| `lidar.py` (classified grids) | `classified_grids(path\|folder, bbox in cloud CRS, res)`: COPC spatial query (laspy CopcReader) or chunked read; terrain = mean of classes 2/9/66 (nearest fill); surface = max of non-noise (7/18/65 dropped), terrain where empty; HAG 0 over water classes and over no-return blobs >= 20 m2 (water at 1064 nm); dominant class of 1/2/3/4/5/6/9/17/64/66/67; tree tops = local max of smoothed veg canopy, 3 m window, >= min_tree_m; buildings = class-6 blobs >= 10 m2; 5-band GeoTIFF in `~/.cache/geovision/lidar` |
| `unmix.py` | linear unmixing (`unmix` tool): FCLS / NCLS / sparse by vectorised ADMM (SUnSAL), endmembers from records, cube points, given spectra or ATGP (`auto_endmembers`); partial spectra by band pattern; water-vapour bands dropped; fraction + RMSE GeoTIFF in `~/.cache/geovision/unmix` |
| `grass_io.py` | GRASS maps read through GRASS (`grass --tmp-mapset ... --exec`): `parse` of `grass:` names, `export` (raster GeoTIFF, 3D raster ENVI cube in tile-aligned strips, vector GPKG; cached in `~/.cache/geovision/grass`), `spectra_at` via `r3.what`; `stream_3d` yields full-resolution strips through a FIFO (no disk; `select` + 1 MB pipe, else 13 MB/s); 3D export `resample=auto\|mean\|nearest` (block mean up to 5e9 native voxels, about 12 M voxels/s) |
| `match.py` | `locate(query, reference, max_px, ref_window_lonlat, method=auto\|sift\|roma)`: SIFT + FLANN, then RoMa on the OpenCL device through `matchcl` (`python3-matchcl`, no PyTorch at run time) with `~/models/roma/{roma_outdoor,dinov2_vitl14_pretrain}.pth`; same-size images match cell for cell and a smaller query is searched inside the reference by `matchcl_search` (about 10 s per window at full clocks, refused past 24 windows with the `ref_window_lonlat` advice); one matcher per process, dropped and loaded again when the library asks for another geometry; 5000 certainty-sampled pairs cached in `~/.cache/geovision/roma`; homography RANSAC 5 px; georeferenced query -> `own_georef_offset_m`, `footprint_width_m`, `plausible` (width ratio 0.8-1.25 and offset <= max(20 m, width/4)). Iris Xe at full clocks: 8 s for a 200x200 same-size pair, 21 s for a 200x200 chip searched in a 200x260 scene (2 windows), the footprint within 2 m of the truth |
| `places.py` | `name_place`: Natural Earth, GADM, GeoNames, time zones |
| `geonames.py` | GeoNames `allCountries` to SQLite with an R-tree (13.5 M places), feature-code labels |
| `geonames_names.py` | alternate-names index (24.6 M normalised names); `match_text` for OCR and sign matching |
| `photo.py` | Tesseract OCR (confident lines only), `script_hints` (writing system to countries) |
| `sun.py` | NOAA solar position, `match_shadow`, hemisphere from the noon shadow |
| `tiles.py` | UTM zone and EPSG, MGRS, WorldCover, Copernicus DEM, slippy tiles |
| `context.py` | `plan()`: themed requests (Overpass, Nominatim, Wikidata, Wikipedia, GeoNames, Wikimapia, Overture, WorldCover, Copernicus DEM, STAC, GDELT, ReliefWeb, FIRMS, CEMS, GEM, Open Infrastructure Map, IGN API Carto for France) |
| `catalog.py` | walks the data roots into `~/.cache/geovision/catalog.sqlite`; `near()` |
| `photosearch.py` | CLIP index of the local photos (JPEG, PNG, WebP; `z<level>` tile folders skipped): `build()` embeds new or changed files into `~/.cache/geovision/photos.sqlite` (unit vectors, resumable), `search()` ranks them by cosine for a text or an example photo; vectors never leave the module |
| `concepts.py` | object families looked for by default (user rule, 17 December 2026): all vehicles (ground, sea, air) and all roofs. `VEHICLE_DOMAIN` maps DOTA/COCO classes; overhead YOLO passes add the COCO model's vehicles (`describe._add_coco_vehicles`, no double count) and every output carries `vehicles` by domain; `sam3_default_concepts()` (40 vehicle + 28 roof shape/material/fitting prompts + 5 `CONTEXT_CONCEPTS`: swimming pool, paved terrace, sports court, pond, garden furniture, which absorb surfaces SAM 3 otherwise forces into roofs) is what `sam3.py` sends by default; `concept_family()` gives vehicle/<domain>, roof/<kind> or context |
| `composites.py` | three-band composites of a cube for image detectors: true colour first, then about a dozen triplets over the whole range (at least five VIS/NIR/SWIR; spread triplets fill a VNIR cube; no band in water-vapour absorption); `detect_cube` runs the detector on each and merges boxes across composites (`found_in`, `false_colour_only`). Used by `describe_image` and `detect_objects` on any cube with 6+ wavelengths; the SAM 3 adapter must use it too |
| `models.py` | optional models and `status()` for `capabilities`: yolocl, CLIP, GeoCLIP, StreetCLIP, Delineate Anything (through `delineate.py`) |
| `flairhub.py` | IGN FLAIR-HUB land cover through the separate `flairhubcl` package (tool `land_cover`): finds the command (`GEOVISION_FLAIRHUBCL`, PATH), its downloaded models (`flairhubcl info --json`), picks NIR-R-G for 4 bands else RGB; averages input finer than 0.15 m to 0.2 m and stretches non-8-bit data (2-98 %); passes a tile that fits the image and mirror-pads one below the model's minimum (flairhubcl 0.1.0 wrote class 0 on images narrower than its tile; fixed in 0.1.1); runs offline (`--no-download`, `FLAIRHUBCL_OFFLINE=1`); class shares from the argmax map; cached per file, model and bands |
| `earthdial.py` | EarthDial through the separate `edcl` package (tool `earthdial_opinion`): finds the command (`GEOVISION_EDCL`, PATH) and its converted weights (`edcl info --json`); the MS model only with an explicit multispectral `norm`, else RGB (first three bands of a 4+ band file unless `bands` is given); a second image forces `changedet`; every task but caption and grounding needs a question (classify and changedet: the closed set of classes, as EarthDial was evaluated); boxes come reliably from `grounding`; the RGB sensor token follows the pixel size (`s2_rgb_10` at 5-20 m, `l8_rgb_30` above, edcl's `hr_rgb_0.5` below or without georeferencing); runs offline (`--no-download`, `EDCL_OFFLINE=1`); reports answer, boxes (pixel, WGS84 corners), device, profile and timings; cached per files and arguments |
| `hypersigma.py` | HyperSIGMA through the separate `hscl` package (tools `hyper_features`, `hyper_probe`, `hyper_denoise`): finds the command (`GEOVISION_HSCL`, PATH) and checks the weights each command needs (`hscl info --json`); a missing tool or checkpoint names the package or `hscl fetch` (geovision never fetches); cubes are files or `grass:` 3D rasters that hscl reads itself (no export), with `window` and `bands` passed through; features plus k-means clusters run as a background job (`job=` polling, progress from hscl's own MetaMonitor slots); the probe crops the label raster to the window through the world extent and reports overall and per-class agreement; cached per cube and parameters. The dense map takes about 3 KB per pixel, so keep windows near 2 Mpx on 16 GB |
| `bench/thinkgeo/` | ThinkGeo benchmark harness (not part of the server): `llm.py` OpenAI-style client with retries; `protocol.py` the authors' prompt and reply parsing (`_first_json` keeps code fences inside strings); `tools.py` offline stand-ins (sam3cl, yolocl DOTA, tesseract, local VLM, Python Solver/Plot with fences stripped, Pillow, GeoNames search matching only capitalised names, longest first); `score.py` inst/tool/arg accuracy, `arg_acc_equiv`, tool-name F1 by category, yes/no judge; `run.py` step and e2e modes, resumable records, `--redo-ids`, MetaMonitor slot `thinkgeo-<mode>-<model>`. Tests in `tests/thinkgeo_test.py` |
| `bench/hypersigma_heldout.py` | HyperSIGMA held-out test on expeSiteAlpha: `run` covers the labelled `cls_final` block with windows (default 640 px, about 4.5 GB each) through `hscl features`, keeping only the fused per-tile features (`~/.cache/hscl_expeSiteAlpha/heldout`, resumable, MetaMonitor slot `geovision-hyper-heldout`); `score` fits a ridge or 5-NN probe with whole windows (or columns of windows) held out and writes agreement, per-class recall and confusion to `score.json` |
| `delineate.py` | Delineate Anything through the separate `delineatecl` package: finds the command (`GEOVISION_DELINEATECL`, PATH) and the models it reports (`delineatecl info --json`, else its model folders), checks the raster is georeferenced and north-up, runs `delineatecl -q -m <model> -c <conf> -o <cache>/fields.gpkg`, summarises layer `fields` (count, areas in ha, fields on a background class); cached per file, model and confidence; delineatecl reports its own MetaMonitor progress |
| `clients.py` | detects LLM clients and edits their configs, preserving JSONC comments and layout; TOML for Codex and Mistral Vibe; Claude Code through `claude mcp add`; timestamped `.bak-geovision-*` backups |
| `util.py` | paths (`models_dir`, cache), small helpers |
| `data/*.json` | `asprs_classes`, `geoclues`, `osm_functions`, `sensors`, `spectral_features` |

### MCP surface

- **Tools (34)**:
  - analysis and rendering: `geovision_analyze`, `view_image`,
    `describe_image`, `identify_type`, `read_metadata`;
  - place and time: `name_place`, `context_plan`, `sun_check`;
  - text and names: `read_text`, `match_place_names`, `script_hints`;
  - spectra and location: `spectral_match`, `target_detect`,
    `locate_in_reference`, `georef_point`;
  - point clouds: `lidar_products` (classified grids, tree tops, buildings);
  - context at 10 m: `embedding_context` (AlphaEarth annual embeddings read
    from ~/GISDATA/AlphaEarth: profile, similar, change);
  - GRASS: `grass_map` (export a window, or point spectra); every path
    argument also accepts `grass:<GISDBASE>/<project>/<mapset>/[kind/]<map>`;
  - models: `detect_objects`, `detailed_objects` (SAM 3 job state or GPU
    capability), `geolocate_prior` (GeoCLIP; with `labels`, StreetCLIP ranks those places),
    `rank_labels` (zero-shot: which description fits the photo best; CLIP, or
    StreetCLIP for places; a softmax over the labels given, so include "none of these");
  - local data: `local_data_near`, `catalog_build`, `find_photos` (text or example
    photo -> ranked paths, CLIP), `photo_index_build`;
  - reference: `capabilities`, `function_guide`.
- **Resources**: `geovision://clues`, `geovision://spectral-features`,
  `geovision://lidar-classes`, `geovision://functions`.
- **Prompts**: "Geolocate a ground photo" and "Interpret an overhead image".
- **Text-only mode**: `GEOVISION_TEXT_ONLY=1` (set by
  `geovision register --text-only`) makes `view_image` answer in words
  through `describe_image`, for models that cannot see images.

### Environment variables

| Variable | Use |
|---|---|
| `GEOVISION_DATA_ROOTS` | catalogue roots (default `~/GISDATA:~/RSDATA:~/grassdata`; colon-separated) |
| `GEOVISION_PHOTO_ROOTS` | folders indexed for `find_photos` (default `~/RSDATA`; colon-separated) |
| `GEOVISION_MODELS` | weights root (default `~/models`) |
| `GEOVISION_CACHE` | cache folder (default `~/.cache/geovision`) |
| `GEOVISION_NATURAL_EARTH`, `GEOVISION_GADM` | override the boundary data paths |
| `GEOVISION_GEONAMES`, `GEOVISION_GEONAMES_INDEX`, `GEOVISION_GEONAMES_NAMES` | GeoNames dump and its two indexes |
| `GEOVISION_SPECLIB` | spectral library store (default `~/grassdata/hyperspeclib`, else `~/DBDATA/hyperspeclib`) |
| `GEOVISION_YOLOCL`, `GEOVISION_YOLOCL_ARGS` | yolocl executable; command template (default `{exe} -m {model} -f json -c {conf} -q {extra} {image}`) |
| `YOLOCL_MODEL_PATH`, `YOLOCL_DEVICE` | yolocl model folder and OpenCL device |
| `GEOVISION_GEOCLIP_SRC`, `GEOVISION_CLIP_PATH` | GeoCLIP source tree; CLIP ViT-L/14 folder |
| `GEOVISION_TEXT_ONLY` | text answers from `view_image` |

## 4. Local resources (on this machine)

- **Programs** (Debian): GDAL/OGR, PROJ (with the EGM2008 grid
  `us_nga_egm08_25.tif`), OpenCV, SciPy, PyArrow, ExifTool, Tesseract (7
  languages), SAGA, GRASS. PDAL 2.10 is built from source (`~/dev/PDAL`).
- **yolocl**: `/usr/bin/yolocl`, with models in `~/.local/share/yolocl/models`:
  - yolo26{n,s,m,l,x}-{seg,obb,sem,cls,pose,depth};
  - yolo11x (COCO detection).

  CLI: `yolocl -m MODEL [-f text|json|geojson|csv|yolo] [-c conf] [-q]
  [-a annotated.png] [-r raster.tif] [-o out] [--tile PX] [--topk N]
  [--no-masks] IMAGE`. Two catches:
  - **`--tile` takes the tile size in pixels (at least 32), not a count.**
    The help text says "N x N tiles", which misled us once.
  - `-r` (raster output) works only with semantic and depth models.
- **Place data** in `~/GISDATA`:
  - Natural Earth 10 m, including time zones;
  - GADM 4.1 `gadm_410-levels.gpkg`, which is **non-commercial only** and is
    flagged as such in answers;
  - GeoNames: `allCountries.zip` with its `allCountries.sqlite` index,
    `alternateNamesV2` with its names index, and `featureCodes_en.txt`.
- **Spectral library**: the Hive Parquet store shared with the `i.hyper.*`
  GRASS addons (USGS splib07, RELAB, EcoSIS, GSTI, OSSL, field campaigns, the
  `expeSiteAlpha_pourrieres` site library), about 400 000 spectra.
- **GeoCLIP** (working since 16 December 2026, on OpenCL through `clipcl` since
  23 December):
  - weights `~/models/geoclip` (5/5 present, `clipcl info`), whose CLIP backbone
    is `~/models/geoclip/clip-vit-large-patch14` (3/3) with the real 1.7 GB
    `model.safetensors`, sha256 `a2bf730a…26dcb`;
  - StreetCLIP `~/models/streetclip` (3/3; optional, CC-BY-NC-4.0, `clipcl fetch
    streetclip` when named);
  - `clipcl fetch` downloads what is missing into `~/models`. The `~/dev/geo-clip`
    clone is the reference implementation, not an import;
  - the PyTorch stack is **gone**: transformers 5.27.1 (was editable from
    `~/dev/transformers`, tag `v5.27.1`), tokenizers 0.23.3 (built with Rust
    1.97) and huggingface_hub 2.7.0 were uninstalled on 23 December 2026, when
    `clipcl` replaced them. `huggingface_hub` and `safetensors` stay importable
    from `~/.local` through the venv's `--system-site-packages`, which the system
    GDAL bindings need: `tests/conftest.py` blocks them for the suite.

  `~/models/geoclip/ViT-L-14-GmP-ft-TE-only-HF-format.safetensors` is a
  **text-encoder-only** CLIP fine-tune and cannot be used. `capabilities`
  explains why for every candidate folder it rejects.
- Other weights inventoried by `capabilities` (not all have run adapters): SAM
  1-3, Delineate Anything, RoMa, MatchAnything, Efficient LoFTR, OlmoEarth,
  MAESTRO, SEN2SR, OPUS-MT.

## 5. Install, run, test

```bash
./install.sh                        # venv with system site packages, editable install, register in clients
.venv/bin/geovision capabilities    # what is installed
.venv/bin/geovision analyze FILE
.venv/bin/geovision register --dry-run [--only NAME] [--uninstall] [--text-only]
.venv/bin/python -m pytest -q tests # 29 tests, about 15 s (GeoCLIP is not exercised)
ruff format src tests && ruff check --select F,E9 src
```

- **Python**: the venv must keep `--system-site-packages`, so that the GDAL,
  OpenCV and torch bindings match the Debian libraries. `ruff` is
  `/usr/local/bin/ruff`, not in the venv.
- **Lint**: `ruff check` with all rules reports about 70 style findings that
  predate this work; the F and E9 gate is clean.
- **Registered clients** (found by `geovision register`): Claude Code, Claude
  Desktop, Cursor, Windsurf, Gemini CLI, Qwen Code, LM Studio, Amazon Q, Kiro,
  OpenCode, Crush, Zed, OpenAI Codex CLI, Mistral Vibe, VS Code / Insiders /
  VSCodium, Cline and Roo Code. Goose and Continue get a YAML snippet to
  paste. Restart a client after code changes: each client keeps its own server
  process, and loaded models such as GeoCLIP stay in memory.

## 6. Development history (chronological)

1. **Survey and core server.** Literature and tool survey (image geolocation,
   VLMs and their privacy risks, remote-sensing foundation models, detection
   and matching, modality-specific evidence, context data, existing GIS MCP
   servers). The server was built with offline place naming (Natural Earth,
   GADM), type sniffing, per-modality analysis, rendering, context plans and
   the catalogue.
2. **GeoNames.** Offline `allCountries` index with an R-tree, feature labels,
   then a separate alternate-names index for OCR sign matching in any script.
   A GeoNames section was added to the survey.
3. **Clients.** Registration in Mistral Vibe and OpenCode, then an installer
   that finds most LLM client configs and registers itself, editing JSONC and
   TOML safely.
4. **Text-only vision.** `describe_image` turns an image into words, with
   yolocl for objects, for clients whose model
   cannot see images.
5. **yolocl wired to the real CLI** once the user installed the debs: task
   suffixes, model folders, JSON parsing of oriented boxes (`angle_deg`).
6. **Pourrières case study** (HySpex drone flight of 2 April 2026, data in
   `~/RSDATA/Pourrieres`). Every file was run through the server, and each
   answer was checked against an independent source. The faults found were
   fixed (Section 7). The report is
   `~/Documents/LaTex/20261216_PERSO_MCP_Geovision_Study/`.
7. **Map outputs and diagrams.** yolocl map outputs (oriented boxes, Cityscapes,
   depth), per-pixel reflectance maps, the trajectory over the DSM, and 15
   Graphviz diagrams of the system and its sub-systems, each with a plain
   commentary. This pass found the SWIR saturation (Section 7, fault 12) and
   the yolocl tile bug (fault 13).
8. **GeoCLIP made runnable** from local copies (Section 4). Its 100 000-point
   GPS gallery is now encoded once per process (GeoCLIP's own `predict`
   re-encodes it on every call). Tested on 9 GPS-tagged personal photos:
   - top-1 within 35 km for 2 photos, within 500 km for 5, thousands of km
     off for 4;
   - median error 471 km;
   - one photo had the true position in its top 5 but not first.

   This is a prior to verify, not an answer.
9. **expeSiteAlpha working example** (HySpex flight of 13 October 2026, same property
   as Pourrières, GRASS project `~/grassdata/expeSiteAlpha_drone`). The cube was
   exported once (`scripts/expeSiteAlpha_export.sh` in the report folder) and every tool
   was run on it, compared with the field record and the user's manual GRASS
   analysis (report `~/Documents/LaTex/Report/20261030_ORUS_expeSiteAlpha_Drone_Flight_Experiment`).
   Eight more faults were fixed (Section 7, faults 14-21), and the section ends
   with a gap analysis against published tools.

## 7. Faults found on real data, and the checks now in the code

The Pourrières (faults 1-13) and expeSiteAlpha (faults 14-21) drone data broke 21 assumptions. Each now has a check; keep them.

| # | Fault | Effect | Check now in place |
|---|---|---|---|
| 1 | Undeclared spectral fill (−1) | NDVI 0.18 instead of 0.44 | `analysis.mask_fill`: spectra flat across all bands become NaN; share reported |
| 2 | Undeclared RGB fill (1) | 78 % "dark or shadow" | `describe.fill_mask`: one colour over 5 % and in at least 2 corners |
| 3 | DEM fill (−9999), averaged at the edges | relief of 10 578 m | `DEM_SENTINELS` masked; nearest-neighbour sampling for DEMs |
| 4 | Water-vapour residuals | fake iron features; nonsense library matches | `analysis.residual_bands` (940 and 1140 nm windows against their shoulders, 9-band spike median, rising tail beyond 2370 nm), used in features and matching; one-shoulder fallback |
| 5 | Capture time in ENVI headers ignored | no sun position | `raster.envi_header_time` (ISO, or HySpex date plus start time) |
| 6 | Raw DN treated as reflectance | NDVI −0.17, 49 % "water" | indices withheld for `.hyspex` and `_raw` UInt files |
| 7 | SWIR-only cube | crash | validity taken from the first band |
| 8 | No size check on detections | 1.4 m "planes" | `LENGTH_RANGE_M` per DOTA class; IMPLAUSIBLE SIZE |
| 9 | Colour classes on spectral data | 11 % "water", 7 % "snow" | spectral cover reported first |
| 10 | Vector files unsupported | trajectory unreadable | `report.vector_summary` (OGR) |
| 11 | Platform unknown at 4 cm; NaN in JSON | invalid output | platform from pixel size; finite values only |
| 12 | **SWIR saturation written as the declared no-data value (15000 = reflectance cap 1.5)** | fake 4.87× hump at 1140 nm and fake 1200 and 1000 nm features (per-band means over different pixel subsets); SWIR indices computed on dark pixels; library matches on truncated spectra | `missing_bands`, `complete_mean`, `saturation_report`: bands missing in more than 20 % of valid spectra are left out, the others are averaged over the same pixels; indices using them flagged `biased`; nearest sampling for hyperspectral; `query_spectrum` reports `missing_bands_nm` |
| 13 | yolocl `--tile` given a count, not pixels | detection on the whole 3424 px frame | `describe._tile_px`: `max(32, ceil(max(w, h) / n))` |
| 14 | Catalogue blind to GRASS projects, ENVI cubes and GPX | the expeSiteAlpha 3 cm cube, its 450 maps and the field record invisible to `local_data_near` | `catalog._describe_grass`: one row per mapset (extent from 2D/3D cell headers, CRS, map names); `.bsq`, `.bip`, `.gpx`; `~/grassdata` a default root |
| 15 | LiDAR HD rasters (`LHD_*_MNH_*.tif`) sent to the LAS reader | crash | `sensors.json` patterns: MNT/MNS/MNH are `dem` with the product named |
| 16 | Height model (MNH, CHM, nDSM) read as terrain | "hills", mean slope 29 deg | `dem_stats(height_model=True)`: median, p95, shares above 0.5/2/5/10/20 m |
| 17 | Empty GPX route/track layers counted in the extent | field record placed in Algeria | `vector_summary` skips layers with no features |
| 18 | ENVI `reflectance scale factor` ignored | "x10000?" warning | `report.analyse` divides by the declared factor |
| 19 | NDSI is the MNDWI ratio | 9.8 % "snow" (the pond) in Provence in October | snow also needs green reflectance > 0.3 |
| 20 | `describe_image` detected on its ungeoreferenced 1280 px preview | tiling rule never applied to large rasters | georeferenced 8-bit RGB passed as is; `_tiles` aims at ~0.2 m per detector input pixel |
| 21 | NDVI render coloured no data | footprint edge the colour of the pond | no data black |

Lessons that generalise:

- No-data declarations in processed drone products cannot be trusted:
  - fill must be detected from the data;
  - a declared code can mean saturation instead;
  - check the raw counts against full scale (65535 for the HySpex S620).
- A reflectance product carries the residuals of its atmospheric correction.
  Report them, because they are a quality check, and exclude them before
  matching.
- Every learned output needs a physical cross-check: object size against
  ground sampling, time against trajectory, heights against the geoid. Every
  learned or metadata answer was wrong at least once in a plausible way.
- Whole-scene models trained on street views (Cityscapes, ImageNet,
  monocular depth) are meaningless on nadir drone views. The depth model's
  rank correlation with DSM relief was 0.03.

- A catalogue hit "near" a place is not data of the same footprint: compare
  extents. The April Pourrières strip lies 75 m east of the October expeSiteAlpha
  mosaic and the April field targets 250 m north-east of it.
- Detectors must run near their training resolution (DOTA: 0.1-0.5 m). Finer
  tiles on a 3 cm mosaic gave only sub-metre "storage tanks" and "planes".

### expeSiteAlpha facts already established (do not re-derive)

- **Cube**: 408 bands 411-2450 nm, 3 cm, 8471 x 7284, ATCOR reflectance x10000;
  GRASS 3D raster `mosaic_final@PERMANENT` (tiles 31 x 26 x 10). Original ENVI
  delivery deleted; exports in the session scratch were rebuilt with
  `expeSiteAlpha_export.sh` (0.30 m cube, 6 min, read in strips so each tile is
  decompressed once; the 3D cache limit is a 32-bit byte count, so 2 GB max).
- **Place and time**: 43.54348 N, 5.75738 E; 10:11:26 UTC; sun 36.1 deg
  elevation, 157.8 deg azimuth.
- **Quality**: no saturation (max 0.4 % of spectra miss a band) and no
  water-vapour residual: the October product is clean.
- **Scene**: airstrip, algal pond (a mosaic seam crosses it), pool (yolocl
  finds it, 10.6 m), red sports court (missed), outbuilding, woodland; 21
  outlined targets, sheets of 0.03-0.5 m2 (sub-pixel at 0.30 m).
- **Matches at 3 cm** (spectra via `r3.what` 3D points, one per band; 2D
  coordinates return one voxel only): 6 of 15 sheets get a plastic or polymer
  among the two independent matches; continuum-removed angles stay above 13
  deg; the site library (`expeSiteAlpha_pourrieres`) was measured on this cube, so
  it is circular.
- **LiDAR HD MNH**: 14 % of the footprint above 2 m; the pond carries
  interpolated facets up to about 4 m (no returns on water).

### Pourrières facts already established (do not re-derive)

- **Place**: 4.0 km north-east of Hameau des Vernes, Var, Europe/Paris time
  zone.
- **Time**: capture 10:11:49 UTC. The `1210` in the file names is local
  UTC+2.
- **Sun**: elevation 46.8°, azimuth 146.7°. DROACOR agrees: zenith 43.4°,
  azimuth 146.0°.
- **Flight height**: 93.7 m above the surface (88.5 to 98.9 m). The
  trajectory heights are ellipsoidal; EGM2008 N = 50.3 m. DROACOR used ground
  480.1 m, sensor 571.9 m, AGL 91.9 m.
- **Elevation**: the DEM and the DSM are the same surface (±0.31 m).
- **SWIR camera**: recorded at high gain (`Plane (HG)`) with an integration
  time of 23.8 ms in a 24 ms frame. Bands from 970 to 1784 nm are saturated
  in up to 89 % of pixels; only about 10 % of spectra are complete.
- **1140 nm over-correction**: about 2.8× in every unsaturated pixel, so it
  is systematic, not tied to shadow.
- **940 nm hump**: 2.04×.
- **Mosaic contents**: a photovoltaic array of about 120 m² that no DOTA
  class covers.
- **Library matches** (continuum-removed SAM): evergreen crown → pine needles
  (11.5°); leafless crown → dry plant matter (11.5° continuum-removed, 3.8°
  with brightness kept); panel → closest is the site's own expeSiteAlpha target
  (21.4°); soil → weak.

## 8. The study report

`~/Documents/LaTex/20261216_PERSO_MCP_Geovision_Study/` (not a git repository):

- **Main files**: `GeoVision_MCP_Study.tex` (39 pages), `architecture.tex`
  (Section 4, the diagrams with their commentary), `expeSiteAlpha.tex` (Section 7,
  the expeSiteAlpha working example and gap analysis; its match table is
  `tables/expeSiteAlpha_match.tex`), `references.tex`,
  `Makefile`.
- **Figures**: `figures/` holds the PNGs, and `figures/diagrams/*.dot` the
  Graphviz sources with a shared `style.inc`.
- **Scripts**: `scripts/` regenerates the figures (`fig_yolocl.py`,
  `fig_rfl.py`, `fig_spectrum.py`, `fig_track.py`, `fig_expeSiteAlpha.py`,
  `fig_expeSiteAlpha_target.py`), the matches (`rematch.py`, `expeSiteAlpha_match.py`), target
  detection (`expeSiteAlpha_target.py`), the draft outlines (`expeSiteAlpha_review.py`) and the expeSiteAlpha exports (`expeSiteAlpha_export.sh`). Some take arguments pointing at scratch data that may no
  longer exist.
- **Build**:
  - `make` (three pdflatex passes, diagrams first);
  - `make diagrams` (`cpp -P -undef x.dot | dot -Tpdf`);
  - `make check` runs the orphan-heading checker over the main file and every
    `\input` file (`architecture.tex`, `expeSiteAlpha.tex`); before 16 December 2026 it
    read only the main file.
- **Conventions**:
  - `\&` rather than "and" in section titles;
  - every build must show 0 overfull boxes, 0 undefined references and 0
    orphaned headings, and no widowed last page;
  - each diagram stays next to its commentary (`\FloatBarrier` before each
    subsection of Section 4);
  - vertical diagrams (Figures 9 and 12) are set at 50-55 % of the text width;
  - the personal photos used for the GeoCLIP test are reported only as
    aggregate errors, never with locations.

## 9. Open work and known limits

- **Detection**:
  - DOTA, COCO and Cityscapes classes fit badly on woodland and drone scenes,
    and miss solar arrays.
  - Add open-vocabulary segmentation (SAM 3, weights present) prompted with
    `function_guide` signatures.
  - Delineate Anything runs through `delineatecl` since 18 December 2026
    (`delineate.py`); tested against a fake command only until the package is
    installed on this machine.
- **Cross-modality matching**: backed by RoMa through `matchcl` on the OpenCL
  device since 23 December 2026 (`match.py`, TODO item 15): thermal-optical,
  SAR-optical and map-image pairs are the unvalidated ones, and only RoMa is
  wired here — matchcl also carries DISK, Efficient LoFTR and MatchAnything for
  a pair that needs another matcher.
- **Thermal**: DJI R-JPEGs of the H20T, M30T and M3T need DJI's Thermal SDK.
- **Drone products**:
  - The raw HySpex cubes are not georeferenced, although the trajectory gives
    every line's position.
  - The library matcher scans about 400 000 spectra per query (10-26 s); a
    precomputed continuum-removed index would answer in under a second.
  - Saturation should be stored in a mask, not in the no-data code. The SWIR
    camera should fly at low gain on bright days.
- **GeoCLIP speed**: not yet benchmarked on an idle machine. During the test
  an ollama runner held the CPU (load 21), and the CLIP ViT-L vision pass
  took 30-60 s; it should take about 1-2 s on this CPU (OpenBLAS sgemm about
  73 GFLOP/s). Torch is Debian's CPU build with generic BLAS. An OpenCL or
  yolocl path for CLIP would follow the user's OpenCL device-profile rules.
- **Gap analysis** (report Section 7.9): done 17 December 2026: target
  detection (`target_detect`) and GRASS reading (`grass_io`, `grass_map`).
  In progress: SAM 3 through OpenCL (`~/dev/sam3_opencl`, the user's build).
  Remaining: `TODO.md` (12 items ordered by workload; one item per session,
  each validated by the user first, each ending at a shutdown-safe checkpoint).
  - TODO item 1 (complete outlines), done 17 December 2026: 189 draft polygons
    in `draft_objects@geovision_review` (new mapset; PERMANENT untouched),
    `status=draft` for the field team; script `scripts/expeSiteAlpha_review.py` of the
    report. The best evidence is the 42 field waypoints: 21 have no outline,
    and 9 drafts lie within 1.5 m of them (071 white sheet and 090 sand sheet
    found by their own records; target group 074; 091 and 104, which have no
    description, look like clear plastic; next to 104 is the strongest RX
    anomaly, 8.6 times the threshold). Of 215 site-record false alarms (top 15
    per record), 23 fall on field objects, 7 on edges, 21 are soil records on
    soil, 48 pond glint, 36 too small or within 0.24 m of an outline; 80 have no
    explanation.
  - TODO item 2 (independent-test proxy), done 17 December 2026: script
    `scripts/expeSiteAlpha_independent.py`; `target.detect` and the tool take
    `target_spectra` (named spectra on the cube's bands). Half outlines: 12 of
    16 splittable targets find their other half before any background pixel,
    both ways (exceptions: 076, 079, 085 by 1-15 pixels; 087 soil hole by
    hundreds). Twins: sand 080/089 transfer (13 and 42 background pixels above,
    7.7 deg apart, brightness x2); black 078/079 and green 083/088 fail because
    078 and 083 mix with vegetation at 0.12 m (25 and 14.5 deg). Real test still
    needs another flight.
  - TODO item 3 (full resolution), done 17 December 2026: script
    `scripts/expeSiteAlpha_fullres.py` (report Section 7.13, `tab:expeSiteAlpha_fullres`).
    Block mean (0.12 m) brings 072, 085, 087 to 0 background pixels above;
    3 cm streamed + partial spectra recovers the fibreglass 086 (ACE 0.97, 0 of
    9.5 M background above): it is saturated, the processing nulls those bands
    (108-407 of 408 left), and every partial spectrum used to be dropped
    (2.7 % of the window). All 21 targets now separate with own records. Twins
    get worse at 3 cm (noise). Times on mains: block-mean export 5.6 min for
    the window (4.1e9 voxels); 3 cm ACE 27 targets 772 s, RX 670 s.
    The earlier scripts pin `resample="nearest"` to reproduce Tables 14-15.
  - TODO item 4 (AlphaEarth), done 17 December 2026: 16 x 16 km box,
    2018-2025, cut once from the Source Cooperative 31N tiles (south-up; saved
    north-up) by `~/GISDATA/AlphaEarth/expeSiteAlpha_16km/fetch.sh` (941 MB). Script
    `scripts/expeSiteAlpha_alphaearth.py` (report Section 7.15). Targets: year-to-year
    change 0.02-0.09, 2018-2025 0.13 (box median 0.03); similar places 0.2 %
    of the box, 5-9 km SSW. Airstrip query returns itself (8.9 ha). 1.8 % of
    the box changed > 0.2, largest patch 19.6 ha 1.6 km ENE. 12 s.
  - TODO item 6 (classified LiDAR HD), done 17 December 2026: tiles
    0922_6276 / 0923_6276 PTS COPC (IGN_AUTO_V5, flown 2021-06-25, edition
    2025-03-14; URLs from WFS layer `IGNF_LIDAR-HD_METADONNEE:metadata`,
    field `url_npl`) in `~/RSDATA/LidarHD`. Script `scripts/expeSiteAlpha_lidar.py`
    (report Section 7.16). Footprint 856k pts, 6 s; land agrees with IGN MNH
    (median 1 cm); the pond has no return at all (no water class, no virtual
    points): MNH facets up to 6.0 m, classes 0. No-return blobs: pond 2926 m2,
    43 m2 probably the pool. 193 tree tops, 6 buildings.
  - TODO item 9 (cross-sensor matching), done 18 December 2026: drone true
    colour of the targets' window (0.12 m) vs LiDAR HD MNS hillshade and MNH
    (0.5 m). Over 600 m of LiDAR every match was wrong (RoMa 114 and 457 m
    off, SIFT 3 matches). With the search narrowed to the window + ~50 m,
    RoMa on the hillshade: offset 5.7 m, width 104 vs 112 m (plausible);
    MNH and SIFT rejected by the check. Report Section 7.17.
  - TODO item 7 (SAM 3), done 18 December 2026: run 1 (68 prompts, 43 min,
    RoMa sharing the CPU) called the pool terrace a 175 m2 "concrete roof"
    (12 composites) and the pool five "flat roofs"; run 2 with the context
    concepts (73 prompts, 38 min): pool 65 m2, pond 2153 m2, tennis court
    153 m2 named; remaining: white object at the pond edge (car/boat, 13
    composites), stone hut as gable roofs (false colour only), roof fragments.
    Jobs `~/.cache/geovision/sam3/jobs/{8d027d788e00,9a4c96c1444d}`. Report
    Section 7.18, `tab:expeSiteAlpha_sam3`, script `scripts/expeSiteAlpha_sam3.py`.
  - TODO item 5 (unmixing), done 17 December 2026: script
    `scripts/expeSiteAlpha_unmix.py` (report Section 7.14, `tab:expeSiteAlpha_unmix`). FCLS on
    the 0.12 m block mean, 21 site records + 6 cls_final class medians (27
    endmembers, 628k spectra, 182 s). Area from summed fractions within 30 % of
    the digitised area for 12 of 20 targets (median ratio 1.11); fibreglass
    0.07 vs 0.05 m2 (ACE misses it at this grid). Over: soil holes and 078
    (shade); under: 081, 089, 076, outlined as two polygons. Twins: unmixing
    transfers black and green (where ACE failed), not sand (brightness x2,
    where ACE worked): complementary.
  - expeSiteAlpha result (0.12 m, ACE): site-library spectra separate 17 of 21 outlined
    targets from every background pixel; lab libraries alone 3 (red vinyl,
    glycol phthalate, clear vinyl), blue tarp nearly. 0.12 m sampling misses
    the 0.05 m2 fibreglass.
- **Gazetteer**: OSM extracts per area of interest, downloaded once into
  `~/GISDATA`, would add building and land-use outlines.
- **Detection on cubes** (user rule, 17 December 2026): YOLO and SAM 3 never
  see only the true colour of a cube. Objects of the same colour as their
  background show up only when wavelengths are shuffled, so `composites.py`
  runs true colour and about 12 more triplets. On the whole expeSiteAlpha cube at
  0.48 m (13 composites, 28 s): true colour finds the pool (14.8 m) and the
  court; 20 objects come only from false colour, among them the airstrip's
  centre-line dashes called "ship" in the NIR-only composite. Composites
  add shape-only false alarms, so read `found_in` and the size checks.
- **Tests**: no test exercises GeoCLIP, yolocl or the spectral library, which
  are heavy external resources. Synthetic tests cover parsing, fill,
  saturation, plausibility and ENVI time.

## 10. How to work on this repository

- The repository is indexed in XERJ (16 December 2026; 37 files, 393 records)
  under the prefix `dev-mcp-geovision` (XERJ lower-cases it). Look code up with
  `xerj def <symbol> --prefix dev-mcp-geovision` or
  `xerj search "<words>" --prefix dev-mcp-geovision` before grepping. After
  changes, refresh incrementally with
  `xerj autoindex ~/dev/MCP_geovision --prefix dev-mcp-geovision --max-file-mb 2 --code-analyzer code`.
- After a code change: run `ruff format`, the F and E9 check and pytest. Then
  rerun one real file, for example
  `~/RSDATA/Pourrieres/DROACOR_out/*_VS620_rfl.bsq`, and compare it with the
  facts in Section 7.
- Validate any new model output against an independent source before you
  trust it, and add a plausibility check when one fails.
- Do not add network calls to the server. Add a `context_plan` request
  instead, or name the dataset to download once.
- Do not commit. Report what is ready, and the user commits.
