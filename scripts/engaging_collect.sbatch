#!/bin/bash
# Collect one ~100k-context oracle trace on MIT Engaging and simulate it.
# Submit from the repo root:   sbatch scripts/engaging_collect.sbatch
# Other prompts / models:      IDX=1 MODEL=Qwen/Qwen3-4B sbatch --export=ALL scripts/engaging_collect.sbatch
# Other context lengths:       LEN=32000 sbatch --export=ALL scripts/engaging_collect.sbatch
# Other Top-K budget:         K=4096 sbatch --export=ALL scripts/engaging_collect.sbatch
# Sequential prompt indices: MODEL=Qwen/Qwen3-4B-Thinking-2507 YARN=off COLLECT_ONLY=1 sbatch --time=03:00:00 scripts/engaging_collect.sbatch 33 10 16
# Ordered cohort: sbatch --time=03:00:00 scripts/engaging_collect.sbatch longbench 10 icl --offset=20
# Editable grid:   sbatch --time=06:00:00 scripts/engaging_collect.sbatch longbench-grid 2 icl --offset=20
# Force YaRN on/off:           LEN=32000 YARN=on sbatch --export=ALL scripts/engaging_collect.sbatch  (default: auto)
#SBATCH --job-name=hisparse-trace
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Only used by longbench-grid. Every K is run at every step count.
GRID_K=(2048)
GRID_STEPS=(4000)

if [[ ${1:-} == longbench-grid ]]; then
    shift
    for steps in "${GRID_STEPS[@]}"; do
        for k in "${GRID_K[@]}"; do
            echo "[job $SLURM_JOB_ID] Starting configuration K=$k STEPS=$steps"
            K="$k" STEPS="$steps" bash scripts/engaging_collect.sbatch longbench "$@"
            echo "[job $SLURM_JOB_ID] Completed configuration K=$k STEPS=$steps"
        done
    done
    exit 0
fi

if [[ ${1:-} == longbench ]]; then
    shift
    for arg in "$@"; do
        if [[ $arg == --dry-run || $arg == --indices-only ]]; then
            echo "Use engaging_sweep.sh directly to preview rows before submitting." >&2
            exit 2
        fi
    done
    selected=$(MANIFEST="${MANIFEST:-longbench_100k_order.tsv}" \
        bash scripts/engaging_sweep.sh longbench "$@" --indices-only)
    mapfile -t indices <<< "$selected"
    set -- "${indices[@]}"
    MODEL=${MODEL:-Qwen/Qwen3-4B-Thinking-2507}
    YARN=${YARN:-off}
    COLLECT_ONLY=${COLLECT_ONLY:-1}
    echo "[job $SLURM_JOB_ID] Selected LongBench rows: $*"
fi
module load miniforge/26.7.2-0
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv

if (( $# == 0 )); then set -- "${IDX:-0}"; fi
for idx in "$@"; do
    if [[ ! $idx =~ ^(0|[1-9][0-9]*)$ ]]; then
        echo "Invalid LongBench row index: $idx" >&2
        exit 2
    fi
done
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
LEN=${LEN:-100000}
K=${K:-2048}
STEPS=${STEPS:-1000}
if [[ ! $STEPS =~ ^[1-9][0-9]*$ ]]; then
    echo "STEPS must be a positive integer" >&2
    exit 2
fi
STEP_TAG=""
if [[ $STEPS != 1000 ]]; then STEP_TAG="_steps$STEPS"; fi
TAG=$(basename "$MODEL" | tr 'A-Z' 'a-z')
# YaRN: auto = only beyond Qwen3's native 32k (40,960 incl. generated tokens); on / off to force
YARN=${YARN:-auto}
YARN_ARGS=(); SUFFIX=""
if [ "$YARN" = "on" ] || { [ "$YARN" = "auto" ] && [ "$LEN" -gt 39000 ]; }; then YARN_ARGS=(--yarn 4); fi
# file name says "_yarn" whenever YaRN is used; no suffix = native RoPE
if [ ${#YARN_ARGS[@]} -gt 0 ]; then SUFFIX="_yarn"; fi
LENGTH_TAG=$LEN
if (( LEN % 1000 == 0 )); then LENGTH_TAG="$((LEN / 1000))k"; fi
for idx in "$@"; do
    OUT=traces/${TAG}_oracle_k${K}_${LENGTH_TAG}${SUFFIX}${STEP_TAG}_idx${idx}.npz
    if [[ ${COLLECT_ONLY:-0} == 1 && -s $OUT ]]; then
        echo "[job $SLURM_JOB_ID] Skipping existing trace for row $idx: $OUT"
        continue
    fi
    mkdir -p traces
    tmp_out=$(mktemp --suffix=.npz "${OUT%.npz}.job-${SLURM_JOB_ID}.XXXXXX")
    trap 'rm -f -- "$tmp_out"' EXIT
    echo "[job $SLURM_JOB_ID] Collecting LongBench row $idx -> $OUT"
    python scripts/collect_traces.py --model "$MODEL" --longbench-v2 --index "$idx" \
        --target-len "$LEN" ${YARN_ARGS[@]+"${YARN_ARGS[@]}"} --steps "$STEPS" --method oracle --k "$K" --record-scores \
        --prefill-chunk 4096 --out "$tmp_out"
    mv -- "$tmp_out" "$OUT"
    trap - EXIT
    echo "[job $SLURM_JOB_ID] Completed row $idx: $OUT"

    if [[ ${COLLECT_ONLY:-0} != 1 ]]; then
        python scripts/run_sim.py "$OUT" --policies lru-hisparse lru fifo random lfu belady \
            --ratios 1 2 4 --csv results/engaging.csv
    fi
done
