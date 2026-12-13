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

# Phases 4-6: the figures of the additional experiments (experiments/README.md). All figures go
# to results/figures/. CPU only; JOBS sets the number of worker processes.
jobs=${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}
figures=results/figures
mkdir -p "$figures"

# Phase 4. Performance over decode steps: miss rate and working set per (step, layer) of every
# 100k trace (the 5,000-step traces are skipped), CASHS per layer, then the two figures.
echo "Phase 4 — Performance over decode steps"
decode=results/decode_steps
for trace in traces/*_k2048_100k_idx*.npz; do
    python3 experiments/decode_steps/per_trace.py "$trace" --out-dir "$decode" --windows 10 --jobs "$jobs"
done
# slow: about 10 min per trace and policy, run JOBS traces at a time
python3 experiments/cashs/per_layer_cashs.py "$decode" traces --policies CASHS-rank CASHS --ratio 2 --jobs "$jobs"
python3 experiments/decode_steps/plot_pooled.py "$decode" --window 10 --ratio 2 --out "$figures" --example-only  # example_ws10_2xK.png, correlations
python3 experiments/decode_steps/plot_pooled.py "$decode" --window 10 --ratio 2 --out "$figures" --side          # miss_vs_ws10_2xK_side.png

# Phase 5. CASHS expert weights over decode steps (from the Phase 4 CASHS runs)
echo "Phase 5 — CASHS expert weights"
python3 experiments/cashs/plot_weights.py "$decode" --policy CASHS-rank --ratio 2 \
    --out "$figures/weights_CASHS-rank_2xK.png"

# Phase 6. Effect of context length: LongBench-v2 index 0 (icl, offset 30) truncated to
# 16k-128k tokens (the 100k trace is the one from Phase 1), every policy at 2xK.
echo "Phase 6 — Effect of context length"
if ! "$skip_collection"; then
    for len in 16000 32000 64000 100000 128000; do
        [[ -s traces/qwen3-4b-thinking-2507_oracle_k2048_$((len / 1000))k_idx0.npz ]] ||
            "${collect[@]}" --domains icl --offset 30 --count 1 --k 2048 --target-len "$len"
    done
fi
context=results/context_length
for len in 16 32 64 100 128; do
    python3 experiments/cashs/per_trace.py "traces/qwen3-4b-thinking-2507_oracle_k2048_${len}k_idx0.npz" \
        --out-dir "$context" --ratios 2 --jobs "$jobs" \
        --policies CASHS CASHS-rank attention-recency s3-fifo LeCar arc lru-2 lfu lru-hisparse belady random
done
python3 experiments/cashs/ctx_table.py "$context/icl" --out "$context"                 # table.md
python3 experiments/cashs/plot_ctx_combined.py "$context/icl" --ratio 2 --out "$figures"  # context_2xK.png

echo "Paper figures in $figures/:"
ls "$figures"
