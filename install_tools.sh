#!/usr/bin/env bash
# MODULE:     install_tools.sh
# AUTHOR(S):  Yann Chemin
# PURPOSE:    Install, in one go, the tools geovision can use: Debian packages,
#             source clones in ~/dev, the OpenCL tools built as Debian packages
#             (MetaMonitor, yolocl, sam3cl and the ports once published),
#             PDAL, the GRASS addons, then geovision itself. Run it once, when
#             you choose to; geovision never runs it. It only clones what is
#             missing and never pulls, resets or deletes an existing tree.
#             Progress goes to MetaMonitor when it is installed
#             (https://github.com/YannChemin/MetaMonitor).
# SPDX-License-Identifier: Unlicense
#
# Usage: ./install_tools.sh [options]
#   --list             print the groups and the repositories, and exit
#   --dry-run          print the commands without running them
#   --yes              do not ask before sudo apt install
#   --only G1,G2       run only these groups
#   --skip G1,G2       run every default group except these
#   --dev-dir DIR      where sources are cloned (default ~/dev)
#   --no-register      install geovision without registering it in LLM clients
#
# Groups (in order; * = not in the default run, ask for it with --only):
#   apt          Debian packages (build tools, GDAL, OpenCL, OCR, GRASS, ...)
#   sources      clone every repository below that is missing
#   metamonitor  MetaMonitor .deb (progress bars for every other step)
#   yolocl       yolocl, yolocl-export .debs
#   sam3cl       sam3cl .debs
#   ports        flairhubcl, edcl, hscl, delineate .debs, when their sources exist
#   pdal         PDAL built from ~/dev/PDAL into ~/.local
#   grass        GRASS addons (i.sam*.opencl, i.sen2sr.opencl, i.hyper.lib_*, ...)
#   geovision    the geovision venv and client registration (./install.sh)
#   python*      transformers and tokenizers from the clones into the geovision
#                venv (GeoCLIP; tokenizers needs Rust >= 1.85 and maturin)
#
# Model weights are not downloaded here. geovision is offline at run time:
# each tool fetches its own weights once, when you first run it or with its
# fetch command (sam3cl, flairhubcl --fetch, edcl fetch, hscl fetch), into
# ~/models. Run `.venv/bin/geovision capabilities` afterwards to see what is
# ready and what each missing piece needs.
set -euo pipefail
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)

dev=${DEV_DIR:-$HOME/dev}
dry=0
yes=0
register=1
only=""
skip=""
default_groups="apt sources metamonitor yolocl sam3cl ports pdal grass geovision"
all_groups="$default_groups python"

# Repositories: name | clone URL | group that needs it | note.
# "unpublished" marks a tool whose repository is not public yet: the clone is
# tried without a password prompt and skipped when it fails.
repos=(
    "MetaMonitor|https://github.com/YannChemin/MetaMonitor|metamonitor|progress monitor"
    "yolo_opencl|https://github.com/YannChemin/yolo_opencl|yolocl|YOLO on OpenCL (yolocl)"
    "ultralytics|https://github.com/ultralytics/ultralytics|yolocl|sources yolocl-export reads to convert .pt models"
    "sam3_opencl|https://github.com/YannChemin/sam3_opencl|sam3cl|SAM 3 on OpenCL (sam3cl)"
    "sam3|https://github.com/facebookresearch/sam3|sam3cl|SAM 3 reference (tests, prompts)"
    "flairhub_opencl|https://github.com/YannChemin/flairhub_opencl|ports|FLAIR-HUB land cover (flairhubcl), unpublished"
    "FLAIR-HUB|https://github.com/IGNF/FLAIR-HUB|ports|FLAIR-HUB reference (flairhubcl tests)"
    "earthdial_opencl|https://github.com/YannChemin/earthdial_opencl|ports|EarthDial (edcl), unpublished"
    "EarthDial|https://github.com/hiyamdebary/EarthDial|ports|EarthDial reference"
    "Pillow|https://github.com/python-pillow/Pillow|ports|bicubic resampling reference for edcl"
    "sentencepiece|https://github.com/google/sentencepiece|ports|tokenizer reference for edcl"
    "hypersigma_opencl|https://github.com/YannChemin/hypersigma_opencl|ports|HyperSIGMA (hscl), unpublished"
    "HyperSIGMA|https://github.com/WHU-Sigma/HyperSIGMA|ports|HyperSIGMA reference"
    "delineate_opencl|https://github.com/YannChemin/delineate_opencl|ports|Delineate Anything on OpenCL"
    "Delineate-Anything|https://github.com/Lavreniuk/Delineate-Anything|ports|Delineate Anything reference"
    "PDAL|https://github.com/PDAL/PDAL|pdal|point clouds (LiDAR HD)"
    "i.sam.opencl|https://github.com/YannChemin/i.sam.opencl|grass|GRASS addon, SAM 1"
    "i.sam2.opencl|https://github.com/YannChemin/i.sam2.opencl|grass|GRASS addon, SAM 2"
    "i.sam3.opencl|https://github.com/YannChemin/i.sam3.opencl|grass|GRASS addon, SAM 3"
    "i.sen2sr.opencl|https://github.com/YannChemin/i.sen2sr.opencl|grass|GRASS addon, Sentinel-2 super-resolution"
    "i.maestro.opencl|https://github.com/YannChemin/i.maestro.opencl|grass|GRASS addon, MAESTRO land cover"
    "i.delineate.opencl|https://github.com/YannChemin/i.delineate.opencl|grass|GRASS addon, field boundaries"
    "i.hyper.lib_usgs|https://github.com/YannChemin/i.hyper.lib_usgs|grass|spectral library harvest, USGS splib07"
    "i.hyper.lib_ecosis|https://github.com/YannChemin/i.hyper.lib_ecosis|grass|spectral library harvest, EcoSIS"
    "i.hyper.lib_relab|https://github.com/YannChemin/i.hyper.lib_relab|grass|spectral library harvest, RELAB"
    "i.hyper.lib_gsti|https://github.com/YannChemin/i.hyper.lib_gsti|grass|spectral library harvest, GSTI"
    "i.hyper.speclookup|https://github.com/YannChemin/i.hyper.speclookup|grass|spectral lookup over the shared store"
    "openspeclib|https://github.com/null-jones/openspeclib|grass|validated spectral library store"
    "geo-clip|https://github.com/VicenteVivan/geo-clip|python|GeoCLIP photo geolocation"
    "clip-vit-large-patch14|https://github.com/ourml/clip-vit-large-patch14|python|CLIP ViT-L/14 files (model.safetensors fetched apart)"
    "transformers|https://github.com/huggingface/transformers|python|GeoCLIP, StreetCLIP"
    "tokenizers|https://github.com/huggingface/tokenizers|python|needed by transformers"
    "RoMa|https://github.com/Parskatt/RoMa|python|dense matching"
    "RoMaV2|https://github.com/Parskatt/RoMaV2|python|dense matching v2"
    "MatchAnything|https://github.com/zju3dv/MatchAnything|python|cross-modality matching"
    "olmoearth_pretrain|https://github.com/allenai/olmoearth_pretrain|python|OlmoEarth foundation model"
    "olmoearth_projects|https://github.com/allenai/olmoearth_projects|python|OlmoEarth fine-tuned heads"
    "MAESTRO|https://github.com/IGNF/MAESTRO|python|MAESTRO reference (i.maestro.opencl)"
    "segment-geospatial|https://github.com/opengeos/segment-geospatial|python|SAM 1/2 Python reference"
    "ThinkGeo|https://github.com/mbzuai-oryx/ThinkGeo|python|ThinkGeo benchmark scoring code"
)

# Pinned tags for the Python builds (see README, "GeoCLIP").
transformers_tag=v5.27.1
tokenizers_tag=v0.23.3

apt_packages=(
    # Build tools and Debian packaging.
    build-essential cmake pkgconf git curl ca-certificates dpkg-dev debhelper devscripts
    # OpenCL headers, loader and drivers (Intel NEO, Mesa rusticl, PoCL for CPUs).
    ocl-icd-opencl-dev opencl-c-headers clinfo intel-opencl-icd mesa-opencl-icd pocl-opencl-icd
    # Libraries the OpenCL tools and PDAL link.
    libgdal-dev libgeos-dev libopenblas-dev libcurl4-gnutls-dev zlib1g-dev libzstd-dev liblzma-dev
    libgeotiff-dev libproj-dev libxml2-dev
    # geovision run-time programs and the Python packages it takes from Debian.
    gdal-bin python3-gdal python3-opencv python3-pyproj python3-shapely python3-numpy
    python3-venv python3-pytest ffmpeg libimage-exiftool-perl
    # torch is never imported at run time (every model runs through a packaged
    # OpenCL tool, and tests/conftest.py blocks the import): it is here to
    # convert checkpoints and to regenerate reference values in those tools'
    # own test suites. Remove it if you only run geovision.
    python3-torch
    tesseract-ocr tesseract-ocr-eng tesseract-ocr-fra
    # GRASS GIS for the addons and the GRASS projects in ~/grassdata.
    grass-core grass-dev
    # MetaMonitor's own dependencies.
    python3-gi gir1.2-gtk-4.0 gir1.2-adw-1
)

while (($#)); do
    case $1 in
    --list) list=1 ;;
    --dry-run) dry=1 ;;
    --yes) yes=1 ;;
    --no-register) register=0 ;;
    --only) only=${2//,/ } && shift ;;
    --skip) skip=${2//,/ } && shift ;;
    --dev-dir) dev=$2 && shift ;;
    -h | --help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//' && exit 0 ;;
    *) echo "Unknown option: $1" >&2 && exit 2 ;;
    esac
    shift
done

if [[ ${list:-0} == 1 ]]; then
    printf '%-24s %-12s %s\n' REPOSITORY GROUP URL
    for r in "${repos[@]}"; do
        IFS='|' read -r name url group note <<<"$r"
        printf '%-24s %-12s %s  (%s)\n' "$name" "$group" "$url" "$note"
    done
    exit 0
fi

groups=${only:-$default_groups}
for g in $groups $skip; do
    [[ " $all_groups " == *" $g "* ]] || { echo "Unknown group: $g" >&2 && exit 2; }
done
wanted() { [[ " $groups " == *" $1 "* && " $skip " != *" $1 "* ]]; }

# MetaMonitor progress (best effort, never fatal).
slot="install-tools-$$"
nsteps=0
for g in $all_groups; do
    if wanted "$g"; then nsteps=$((nsteps + 1)); fi
done
step=0
mm() { command -v mmctl >/dev/null 2>&1 && mmctl "$@" >/dev/null 2>&1 || true; }
begin() {
    step=$((step + 1))
    echo
    echo "== [$step/$nsteps] $1"
    mm set "$slot" "$((step - 1))" --of "$nsteps" -n "Install geovision tools" -d "$1" --pid $$
}
trap 'mm fail "$slot" -d "failed at step $step"' ERR

run() {
    echo "+ $*"
    ((dry)) || "$@"
}
warn() { echo "warning: $*" >&2; }

# Build the Debian packages of a source tree and install the ones it produced.
build_debs() {
    local dir=$1
    [[ -f $dir/debian/control ]] || { warn "$dir has no debian/ packaging yet: skipped"; return 0; }
    local v
    v=$(cd "$dir" && dpkg-parsechangelog -S Version)
    (cd "$dir" && run dpkg-buildpackage -us -uc -b)
    local debs=()
    for p in $(sed -n 's/^Package: *//p' "$dir/debian/control"); do
        for f in "$dir"/../"${p}_${v}"_*.deb; do
            [[ -e $f ]] && debs+=("$(readlink -f "$f")")
        done
    done
    if ((dry)); then
        echo "+ sudo apt install <the .debs of $(basename "$dir") $v>"
    elif ((${#debs[@]})); then
        run sudo apt install -y "${debs[@]}"
    else
        warn "no package built in $dir"
    fi
}

if wanted apt; then
    begin "Debian packages"
    echo "sudo apt install ${apt_packages[*]}"
    if ((!dry)); then
        a=y
        if ((!yes)); then
            read -r -p "Run this apt install now? [y/N] " a
        fi
        if [[ $a == [yY]* ]]; then
            sudo apt install -y "${apt_packages[@]}"
        else
            echo "Skipped."
        fi
    fi
    command -v uv >/dev/null || warn "uv is needed for geovision (https://docs.astral.sh/uv/): not in Debian"
fi

if wanted sources; then
    begin "Source clones in $dev"
    run mkdir -p "$dev"
    for r in "${repos[@]}"; do
        IFS='|' read -r name url group note <<<"$r"
        # Clone what the chosen groups need; "--only sources" clones everything.
        if [[ $groups == sources ]] || wanted "$group"; then
            if [[ -d $dev/$name ]]; then
                echo "  have $name"
            elif ((dry)); then
                echo "+ git clone $url $dev/$name"
            else
                GIT_TERMINAL_PROMPT=0 git clone "$url" "$dev/$name" ||
                    warn "could not clone $name ($note): skipped"
            fi
        fi
    done
fi

if wanted metamonitor; then
    begin "MetaMonitor"
    if [[ -d $dev/MetaMonitor ]]; then
        (cd "$dev/MetaMonitor" && run make deb)
        if ((!dry)); then
            deb=$(ls -t "$dev"/MetaMonitor/dist/metamonitor_*_*.deb | grep -v dbgsym | head -1)
            run sudo apt install -y "$deb"
        fi
    else
        warn "no $dev/MetaMonitor: run the sources group first"
    fi
fi

if wanted yolocl; then
    begin "yolocl"
    [[ -d $dev/yolo_opencl ]] && build_debs "$dev/yolo_opencl" || warn "no $dev/yolo_opencl"
    echo "  Models: export .pt files with yolocl-export into ~/.local/share/yolocl/models."
fi

if wanted sam3cl; then
    begin "sam3cl"
    [[ -d $dev/sam3_opencl ]] && build_debs "$dev/sam3_opencl" || warn "no $dev/sam3_opencl"
fi

if wanted ports; then
    begin "OpenCL ports (flairhubcl, edcl, hscl, delineate)"
    for p in flairhub_opencl earthdial_opencl hypersigma_opencl delineate_opencl; do
        if [[ -d $dev/$p ]]; then
            build_debs "$dev/$p"
        else
            warn "no $dev/$p (not published yet, or not cloned): skipped"
        fi
    done
fi

if wanted pdal; then
    begin "PDAL into ~/.local"
    if command -v pdal >/dev/null; then
        echo "  pdal already installed: $(command -v pdal)"
    elif [[ -d $dev/PDAL ]]; then
        run cmake -S "$dev/PDAL" -B "$dev/PDAL/build" -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX="$HOME/.local" -DWITH_TESTS=OFF \
            -DWITH_ZSTD=ON -DWITH_LZMA=ON -DWITH_ZLIB=ON
        run cmake --build "$dev/PDAL/build" -j"$(nproc)"
        run cmake --install "$dev/PDAL/build"
    else
        warn "no $dev/PDAL: run the sources group first"
    fi
fi

if wanted grass; then
    begin "GRASS addons"
    if command -v grass >/dev/null; then
        for a in i.sam.opencl i.sam2.opencl i.sam3.opencl i.sen2sr.opencl i.maestro.opencl \
            i.delineate.opencl i.hyper.lib_usgs i.hyper.lib_ecosis i.hyper.lib_relab \
            i.hyper.lib_gsti i.hyper.speclookup; do
            if [[ -d $dev/$a ]]; then
                # A throwaway project: g.extension installs into ~/.grass8/addons
                # and the temporary project is removed when grass exits.
                run grass --tmp-project XY --exec g.extension extension="$a" url="$dev/$a" ||
                    warn "g.extension failed for $a"
            else
                warn "no $dev/$a: skipped"
            fi
        done
    else
        warn "grass is not installed (apt group): skipped"
    fi
fi

if wanted geovision; then
    begin "geovision"
    if command -v uv >/dev/null; then
        args=()
        ((register)) || args+=(--no-register)
        ((dry)) && args+=(--dry-run)
        run "$here/install.sh" "${args[@]}"
    else
        warn "uv is missing: install it, then run $here/install.sh"
    fi
fi

if wanted python; then
    begin "transformers and tokenizers into the geovision venv"
    py=$here/.venv/bin/python
    [[ -x $py ]] || { warn "no geovision venv: run the geovision group first"; py=""; }
    if [[ -n $py && -d $dev/tokenizers && -d $dev/transformers ]]; then
        warn "checking out $tokenizers_tag and $transformers_tag in your clones (git checkout, nothing deleted)"
        run git -C "$dev/tokenizers" checkout "$tokenizers_tag"
        run git -C "$dev/transformers" checkout "$transformers_tag"
        run uv pip install --python "$py" maturin
        run uv pip install --python "$py" "$dev/tokenizers/bindings/python"
        run uv pip install --python "$py" -e "$dev/transformers"
    fi
    echo "  GeoCLIP also needs ~/dev/clip-vit-large-patch14/model.safetensors (1.7 GB, see README)."
fi

mm done "$slot" -d "$nsteps steps"
echo
echo "Done. Check what geovision can use with:  $here/.venv/bin/geovision capabilities"
