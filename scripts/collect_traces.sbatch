#!/bin/bash
# Submit from the checkout root. Override the Slurm resources for your cluster.
#SBATCH --job-name=hisparse-traces
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
echo "Checkout: $(git rev-parse HEAD)"
exec "${TRACE_PYTHON:-python}" -u scripts/collect_batch.py "$@"
