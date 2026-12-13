#!/usr/bin/env bash
# Plot per-step cache access times and peak retained metadata for CASHS,
# CASHS-rank, and their component policies on the idx0 trace (K=2048, B=4096).
# Reuse complete measurements from results/cashs_components_performance.csv,
# or replay the trace if measurements are missing, incomplete, or --rerun is set.

set -euo pipefail

cd "$(dirname "$0")/.."
trace="traces/qwen3-4b-thinking-2507_oracle_k2048_100k_idx0.npz"
csv="results/cashs_components_performance.csv"

case "${1:-}" in
    --rerun|"") ;;
    *)
        echo "Usage: bash scripts/CASHS_performance_tradeoff.sh [--rerun]" >&2
        exit 2
        ;;
esac

has_measurements() {
    [[ -f "$csv" ]] && awk -F, -v trace_name="${trace##*/}" '
        $3 == 4096 && $4 == 2048 && $5 ~ /^[0-9]+$/ && $5 < 1000 {
            sub(/^.*\//, "", $1)
            if ($1 == trace_name && !seen[$2, $5]++) steps[$2]++
        }
        END {
            n = split("CASHS CASHS-rank attention-recency LeCar lru-hisparse lfu lru-2 s3-fifo", required, " ")
            for (i = 1; i <= n; i++) {
                if (steps[required[i]] != 1000) exit 1
            }
            exit !(steps["arc"] == 1000 || steps["arc-prio"] == 1000)
        }
    ' "$csv"
}

if [[ "${1:-}" == --rerun ]] || ! has_measurements; then
    if [[ ! -f "$trace" ]]; then
        echo "Cannot collect measurements. Place the idx0 trace at $trace." >&2
        exit 1
    fi
    python3 scripts/run_sim.py "$trace" \
        --policies CASHS CASHS-rank attention-recency LeCar lru-hisparse lfu lru-2 s3-fifo arc-prio \
        --ratios 2 --perf-out "$csv"
fi

python3 scripts/plot_performance.py "$csv" --trace "${trace##*/}" --capacity 4096
