#!/usr/bin/env bash
# Download the paper's traces from the shared Google Drive folder instead of collecting them:
# https://drive.google.com/drive/folders/1RWFgzGDhtxbVeqRs3-iZX8UfXK0cJxJ5
#
#   bash scripts/download_traces.sh                 # dev: 3 100k traces + idx0 at 16k-128k (3 GB)
#   bash scripts/download_traces.sh paper           # the 120 traces (3 domains x 40, 52 GB)
#   bash scripts/download_traces.sh k-sweep         # K = 512 / 1024 / 4096, 30 prompts per domain (~108 GB)
#   bash scripts/download_traces.sh long            # the three 5,000-step traces (6 GB)
#   bash scripts/download_traces.sh dev long        # several sets at once
#   bash scripts/download_traces.sh paper --dry-run # only print what would be downloaded
#
# Layout (what scripts/run_all.sh, scripts/bench.py and configs/*.json expect):
#   dev, long  -> traces/*.npz
#   paper      -> traces/longbench-100k-k2048-1000steps-<domain>/<domain>/*.npz, plus a link to
#                 each trace in traces/ so run_all.sh and bench.py find all 120
#   k-sweep    -> traces/<domain>-k<K>/traces/*.npz
# Finished files are skipped, so an interrupted download can be restarted. Zips are deleted after
# unpacking unless KEEP_ZIPS=1.
set -euo pipefail
cd "$(dirname "$0")/.."

declare -a SETS=()
dry_run=false
for arg in "$@"; do
    case "$arg" in
        dev|paper|k-sweep|long) SETS+=("$arg") ;;
        --dry-run) dry_run=true ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        *) echo "Unknown argument: $arg (use dev, paper, k-sweep, long, --dry-run)" >&2; exit 2 ;;
    esac
done
[[ ${#SETS[@]} -gt 0 ]] || SETS=(dev)

url() { echo "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"; }

fetch() {   # fetch FILE_ID DEST
    local id=$1 dest=$2
    if [[ -s "$dest" ]]; then echo "  have $dest"; return; fi
    echo "  download $dest"
    "$dry_run" && return
    mkdir -p "$(dirname "$dest")"
    curl -fL --retry 5 -C - -o "$dest.part" "$(url "$id")"
    mv "$dest.part" "$dest"
}

unpack() {  # unpack ZIP DIR: extract ZIP into DIR (zip64-safe), then remove the zip
    local zip=$1 dir=$2
    echo "  unpack $zip -> $dir/"
    "$dry_run" && return
    mkdir -p "$dir"
    "${PYTHON:-python3}" -m zipfile -e "$zip" "$dir"
    [[ "${KEEP_ZIPS:-0}" == 1 ]] || rm -f "$zip"
}

zip_set() {  # zip_set ZIP_NAME FILE_ID DIR MARKER: download and unpack unless MARKER exists
    local name=$1 id=$2 dir=$3 marker=$4
    if compgen -G "$marker" > /dev/null; then echo "  have $name (found $marker)"; return; fi
    fetch "$id" "traces/$name"
    unpack "traces/$name" "$dir"
}

for set in "${SETS[@]}"; do
    case "$set" in
    dev)
        echo "dev: idx0, idx2, idx7 at 100k and idx0 at 16k/32k/64k/128k (3 GB)"
        # the zip holds traces/*.npz, so it unpacks into the repository root
        zip_set hisparse_traces.zip 18H1V6TflQL7mfL7wgTbpwH-f5X7JN2gy . \
            "traces/qwen3-4b-thinking-2507_oracle_k2048_16k_idx0.npz"
        ;;
    paper)
        echo "paper: 40 traces per domain at 100k, K = 2048 (17 GB per domain)"
        for pair in code:1W3qReD792-x_lI_aaf-ntqG7DLc1cjTr icl:1C8lmjbP4WULXZg-6mla_I3jwhGLYdJcQ \
                    multidoc:1S_OIFWzBbrOEan76g6jwgh67zPWivsEQ; do
            domain=${pair%%:*} id=${pair#*:}
            dir=traces/longbench-100k-k2048-1000steps-$domain
            zip_set "longbench-100k-k2048-1000steps-$domain.zip" "$id" "$dir" "$dir/$domain/*.npz"
            "$dry_run" && continue
            for f in "$dir/$domain"/*.npz; do     # flat links for run_all.sh / bench.py
                [[ -e "traces/${f##*/}" ]] || ln -s "${f#traces/}" "traces/${f##*/}"
            done
        done
        ;;
    k-sweep)
        echo "k-sweep: K = 512, 1024, 4096, 30 prompts per domain"
        for entry in code-k512:1zKTDAafveenpUx2zXtkymao9LVH6EWXg code-k1024:1pE_ysaRZMJlR14klVuhNa4s8iv7CUiHT \
                     code-k4096:1AlMV6ZZS5YsVUdVuygQQzqafRG-r3ncK icl-k512:1knHoFjn-Z0GBbJV7siqd7GBVVEUIjTJg \
                     icl-k1024:1vb_ZYfXY1pzuxZbvqU-nfHSk4flvoyJB icl-k4096:1Ks7U62wOTd2krovNEtJQnx02WZ9jGilO \
                     multidoc-k512:1TNswBvcTbMq8r0IVLpUH0V9xHrS-C0vm multidoc-k1024:13vr0t6C2w36rcVURPIEGLpYDb7V8zj1k \
                     multidoc-k4096:1aF7OexwATDdu_-2EwLfbRqIJBo7pTWt1; do
            name=${entry%%:*} id=${entry#*:}
            zip_set "$name.zip" "$id" "traces/$name" "traces/$name/traces/*.npz"
        done
        ;;
    long)
        echo "long: idx0, idx2, idx7 with 5,000 decode steps (2 GB each)"
        for entry in 0:1CdOsaamsSJgX7xSIAOdfZQjWsOpkr9Ai 2:1Abb4hewB5SnLyRm_7MXRil9FB47a_nNh \
                     7:1pApntgxHUQsWp1ZPK8P-KjDAZDKp_URU; do
            fetch "${entry#*:}" "traces/qwen3-4b-thinking-2507_oracle_k2048_100k_s5000_idx${entry%%:*}.npz"
        done
        ;;
    esac
done
"$dry_run" || echo "done: $(find traces -name '*.npz' | wc -l | tr -d ' ') trace files under traces/"
