#!/bin/bash
# Collect one ~100k-context oracle trace on MIT Engaging and simulate it.
# Submit from the repo root:   sbatch scripts/engaging_collect.sbatch
# Other prompts / models:      IDX=1 MODEL=Qwen/Qwen3-4B sbatch --export=ALL scripts/engaging_collect.sbatch
# Other context lengths:       LEN=32000 sbatch --export=ALL scripts/engaging_collect.sbatch
# Other Top-K budget:         K=4096 sbatch --export=ALL scripts/engaging_collect.sbatch
# Force YaRN on/off:           LEN=32000 YARN=on sbatch --export=ALL scripts/engaging_collect.sbatch  (default: auto)
# More decode steps:           STEPS=5000 sbatch --export=ALL scripts/engaging_collect.sbatch
#                              (~0.16 s and ~0.43 MB on disk per step at 100k; 5,000 steps ~ 2.2 GB)
#SBATCH --job-name=hisparse-trace
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniforge/26.7.2-0
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv

IDX=${IDX:-0}
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
LEN=${LEN:-100000}
K=${K:-2048}
STEPS=${STEPS:-1000}
TAG=$(basename "$MODEL" | tr 'A-Z' 'a-z')
# YaRN: auto = only beyond Qwen3's native 32k (40,960 incl. generated tokens); on / off to force
YARN=${YARN:-auto}
YARN_ARGS=(); SUFFIX=""
if [ "$YARN" = "on" ] || { [ "$YARN" = "auto" ] && [ "$LEN" -gt 39000 ]; }; then YARN_ARGS=(--yarn 4); fi
# file name says "_yarn" whenever YaRN is used; no suffix = native RoPE
if [ ${#YARN_ARGS[@]} -gt 0 ]; then SUFFIX="_yarn"; fi
# "_s<STEPS>" whenever the trace is not the default 1,000 decode steps
if [ "$STEPS" -ne 1000 ]; then SUFFIX="${SUFFIX}_s${STEPS}"; fi
OUT=traces/${TAG}_oracle_k${K}_$((LEN / 1000))k${SUFFIX}_idx${IDX}.npz

python scripts/collect_traces.py --model "$MODEL" --longbench-v2 --index "$IDX" \
    --target-len "$LEN" ${YARN_ARGS[@]+"${YARN_ARGS[@]}"} --steps "$STEPS" --method oracle --k "$K" --record-scores \
    --prefill-chunk 4096 --out "$OUT"

python scripts/run_sim.py "$OUT" --policies lru-hisparse lru fifo random lfu belady \
    --ratios 1 2 4 --csv results/engaging.csv
