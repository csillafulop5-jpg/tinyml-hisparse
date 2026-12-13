#!/usr/bin/env bash
# Collect experiment traces, benchmark CASHS and its experts, and plot the idx0 tradeoff.
set -euo pipefail

cd "$(dirname "$0")/.."

collect=(python3 scripts/collect_batch.py)
idx_only=false
skip_collection=false
for arg in "$@"; do
    case "$arg" in
        --engaging)
            collect=(sbatch --wait --partition=mit_normal_gpu --gres=gpu:l40s:1
                     scripts/collect_traces.sbatch)
            ;;
        --idx-only) idx_only=true ;;
        --skip-collection) skip_collection=true ;;
        *)
            echo "Usage: bash scripts/run_all.sh [--engaging] [--idx-only] [--skip-collection]" >&2
            exit 2
            ;;
    esac
done

trace_prefix=traces/qwen3-4b-thinking-2507_oracle_k2048_100k_idx
collect_one() {
    local index=$1 domain=$2 offset=$3
    if [[ ! -s "${trace_prefix}${index}.npz" ]]; then
        "${collect[@]}" --domains "$domain" --offset "$offset" --count 1 --k 2048
    fi
}

benchmark_traces=(--suite small)
if "$idx_only"; then
    benchmark_traces=(--traces "${trace_prefix}"{0,2,7}.npz)
fi

# Phase 1. Collect traces
# Offsets are zero-based within each domain in longbench_100k_order.tsv.
if "$skip_collection"; then
    echo "Phase 1 — Skip trace collection"
elif "$idx_only"; then
    echo "Phase 1 — Collect idx0, idx2, and idx7"
    collect_one 0 icl 30
    collect_one 2 multidoc 31
    collect_one 7 code 23
else
    echo "Phase 1 — Collect traces"
    "${collect[@]}" --domains code --count 40 --k 2048
    collect_one 0 icl 30
fi

# Phase 2. Benchmark CASHS variants and their component policies
echo "Phase 2 — Benchmark CASHS variants and components"
# bench.py always includes lru-hisparse and belady.
python3 scripts/bench.py "${benchmark_traces[@]}" \
    --add CASHS CASHS-rank attention-recency LeCar lfu lru-2 s3-fifo arc-prio

# Phase 3. Generate the idx0 cache access and performance tradeoff figure for CASHS
echo "Phase 3 — Plot the CASHS performance tradeoff"
bash scripts/CASHS_performance_tradeoff.sh
