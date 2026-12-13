#!/bin/bash
# One array task per trace (CPU only), about 5-10 min each. Submit from this folder, see README.md:
#   find "$TRACE_ROOT" -name '*.npz' | sort > traces.txt
#   sbatch --array=1-$(wc -l < traces.txt)%60 job.sbatch
#SBATCH --job-name=cashs
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniforge/26.7.2-0
source "${VENV:-$HOME/hisparse-sim/.venv}/bin/activate"

TRACE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" traces.txt)
echo "task $SLURM_ARRAY_TASK_ID: $TRACE"
python per_trace.py "$TRACE" --out-dir results ${ARGS:-}
