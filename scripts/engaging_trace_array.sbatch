#!/bin/bash
# Invoked by submit_traditional_arrays.sh; one full trace per task.
#SBATCH --job-name=traditional
#SBATCH --partition=mit_normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
TRACE_LIST=${1:?Trace list required}
OUTPUT_ROOT=${2:?Output root required}
TASK=${SLURM_ARRAY_TASK_ID:?Submit as an array}
mapfile -t TRACES < "$TRACE_LIST"
[[ "$TASK" =~ ^[0-9]+$ && "$TASK" -lt "${#TRACES[@]}" ]] || { echo 'Invalid task index' >&2; exit 1; }
TRACE=${TRACES[$TASK]}
[[ -f "$TRACE" ]] || { echo "Missing trace: $TRACE" >&2; exit 1; }
# A fresh submission ID preserves outputs from earlier attempts.
OUT="$OUTPUT_ROOT/task_${TASK}/job_${SLURM_ARRAY_JOB_ID}"
echo "Task $TASK: $TRACE -> $OUT"
bash scripts/engaging_evaluate.sbatch --traces "$TRACE" --policies lfu arc s3-fifo LeCar --ratios 1 1.5 2 3 4 --out "$OUT"
