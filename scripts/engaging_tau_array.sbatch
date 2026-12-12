#!/bin/bash
# One trace, two fixed tau settings, five cache ratios.
#SBATCH --partition=mit_normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=03:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
mapfile -t traces < "${1:?trace list required}"
trace=${traces[${SLURM_ARRAY_TASK_ID:?}]}
[[ -f "$trace" ]]
export ATTENTION_ALPHA=0.5 ATTENTION_DECAY=0.99 RECENCY_TAU=50
out="${2:?output root required}/task_${SLURM_ARRAY_TASK_ID}/job_${SLURM_ARRAY_JOB_ID}"
bash scripts/engaging_evaluate.sbatch --traces "$trace" --no-baselines --policies attention-recency-tau50 attention-recency-tau100 --ratios 1 1.5 2 3 4 --out "$out"
