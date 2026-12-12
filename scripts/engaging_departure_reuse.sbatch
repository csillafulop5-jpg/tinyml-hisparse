#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module load "${EVAL_MODULE:-miniforge/26.7.2-0}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mapfile -t traces < "${1:?trace list required}"
trace=${traces[${SLURM_ARRAY_TASK_ID:?}]}
out="${2:?output root required}/task_${SLURM_ARRAY_TASK_ID}/job_${SLURM_JOB_ID}_restart_${SLURM_RESTART_COUNT:-0}"
srun "${EVAL_VENV:-.venv-eval}/bin/python" -u scripts/analyze_departure_reuse.py --trace "$trace" --domain "${3:?domain required}" --out "$out"
