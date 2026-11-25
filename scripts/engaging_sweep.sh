#!/bin/bash
# Submit the trace-collection experiments on MIT Engaging (one Slurm job per trace).
#
#   bash scripts/engaging_sweep.sh main     # E1: paper comparison, 3 prompts at 100k
#   bash scripts/engaging_sweep.sh length   # E2: context-length sweep 16k-128k, same prompt
#   bash scripts/engaging_sweep.sh yarn     # E3: does YaRN explain the old Qwen3-1.7B jump?
#   bash scripts/engaging_sweep.sh steps    # E4: the E1 prompts with 5,000 decode steps (STEPS=... to change)
#   bash scripts/engaging_sweep.sh all      # E1-E3 (8 jobs); E4 only when asked for by name
#
# E1/E2 use Qwen3-4B-Thinking-2507: natively 256k context, so no YaRN is needed.
# Download it once on the login node first (see docs/ENGAGING.md).
# LongBench-v2 examples 0, 2, 7 are all >1M characters (translation, government multi-doc QA,
# code repo QA), so every length up to 128k is a real truncation of a longer document.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs traces results

WHICH=${1:-all}
M4=Qwen/Qwen3-4B-Thinking-2507

submit() {  # submit VAR=value ... ; extra time for long contexts
  echo "submitting: $*"
  env "$@" sbatch --time=02:00:00 --export=ALL scripts/engaging_collect.sbatch
}

if [[ $WHICH == main || $WHICH == all ]]; then
  for IDX in 0 2 7; do submit MODEL=$M4 LEN=100000 YARN=off IDX=$IDX; done
fi
if [[ $WHICH == length || $WHICH == all ]]; then
  # 100k for IDX 0 comes from "main"
  for LEN in 16000 32000 64000 128000; do submit MODEL=$M4 LEN=$LEN YARN=off IDX=0; done
fi
if [[ $WHICH == yarn || $WHICH == all ]]; then
  submit MODEL=Qwen/Qwen3-1.7B LEN=32000 YARN=on IDX=0
fi
if [[ $WHICH == steps ]]; then
  # E4: same prompts as E1, more decode steps. At 100k on an L40S decoding takes ~0.16 s/step
  # (prefill ~40 s), so 5,000 steps is ~13 min of decoding and fits the 2 h limit with room to
  # spare up to ~20,000 steps. Disk: ~0.43 MB per step (5,000 steps ~ 2.2 GB per trace).
  STEPS=${STEPS:-5000}
  for IDX in 0 2 7; do submit MODEL=$M4 LEN=100000 YARN=off IDX=$IDX STEPS=$STEPS; done
fi
echo "done. watch with: squeue -u \$USER"
