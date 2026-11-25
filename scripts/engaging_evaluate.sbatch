#!/bin/bash
# Submit from the repository root; all arguments are forwarded to evaluate.py.
# mkdir -p logs
# sbatch scripts/engaging_evaluate.sbatch --policies lru-2 attention-recency --ratios 1 2 4 --out results/cpu_run
# EVAL_MODULE and EVAL_VENV can select an existing cluster Python environment.
#SBATCH --job-name=hisparse-eval
#SBATCH --partition=mit_normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load "${EVAL_MODULE:-miniforge/26.7.2-0}"
EVAL_VENV=${EVAL_VENV:-.venv-eval}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

if [ ! -x "$EVAL_VENV/bin/python" ]; then
    echo "Missing $EVAL_VENV/bin/python; create the Linux evaluation environment first." >&2
    exit 1
fi
srun "$EVAL_VENV/bin/python" scripts/evaluate.py "$@"
