#!/usr/bin/env bash
# MODULE:     install.sh
# PURPOSE:    Install the geovision MCP server in a virtual environment that
#             sees the Debian Python packages (GDAL, OpenCV, PyTorch), then
#             register it in every LLM client found on this machine.
# SPDX-License-Identifier: Unlicense
#
# Usage: ./install.sh [--no-register] [--dry-run]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

register=1
dry=()
for a in "$@"; do
    case $a in
    --no-register) register=0 ;;
    --dry-run) dry=(--dry-run) ;;
    *) echo "Unknown option: $a" >&2 && exit 2 ;;
    esac
done

if ! command -v uv >/dev/null; then
    echo "uv is required (https://docs.astral.sh/uv/)." >&2
    exit 1
fi
[[ -d .venv ]] || uv venv --system-site-packages .venv
uv pip install --python .venv/bin/python -e ".[lidar]"

if ((register)); then
    .venv/bin/geovision register "${dry[@]}"
fi

# Optional local data, indexed once (a few minutes each, progress in MetaMonitor).
gn=${GEOVISION_GEONAMES:-$HOME/GISDATA/GeoNames}
if [[ -f $gn/allCountries.zip && ! -f $gn/allCountries_names.sqlite ]]; then
    echo "GeoNames dump found: index it once with  .venv/bin/geovision geonames --names"
fi
.venv/bin/geovision capabilities | head -12
