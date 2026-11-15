#!/bin/bash
# Zip the traces in traces/ for sharing (Drive etc.). The .npz files are already compressed,
# so the zip only stores them (-0, fast).
#   bash scripts/pack_traces.sh                # -> hisparse_traces.zip with traces/*.npz
#   bash scripts/pack_traces.sh 100k           # only traces whose name contains "100k"
# Teammates unpack it from the repo root:  unzip hisparse_traces.zip   (creates traces/...)
set -euo pipefail
cd "$(dirname "$0")/.."
PAT=${1:-}
FILES=(traces/*${PAT}*.npz)
[ -e "${FILES[0]}" ] || { echo "no traces matching traces/*${PAT}*.npz"; exit 1; }
rm -f hisparse_traces.zip
zip -0 hisparse_traces.zip "${FILES[@]}"
ls -lh hisparse_traces.zip
