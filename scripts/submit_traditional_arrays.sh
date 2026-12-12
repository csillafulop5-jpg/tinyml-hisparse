#!/bin/bash
# Run on Engaging: bash scripts/submit_traditional_arrays.sh
# Preview: bash scripts/submit_traditional_arrays.sh --dry-run
set -euo pipefail
[[ $# -eq 0 || ( $# -eq 1 && "$1" == --dry-run ) ]] || { echo 'Usage: bash scripts/submit_traditional_arrays.sh [--dry-run]' >&2; exit 1; }
DRY_RUN=${1:-}
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MAX_PARALLEL=${MAX_PARALLEL:-10}
EVAL_TIME=${EVAL_TIME:-04:00:00}
TRACE_ROOT=${TRACE_ROOT:-traces}
[[ "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo 'MAX_PARALLEL must be a positive integer' >&2; exit 1; }
for file in scripts/engaging_trace_array.sbatch scripts/engaging_evaluate.sbatch scripts/evaluate.py my_policies/arc.py my_policies/s3_fifo.py my_policies/lecar.py hisim/cache.py hisim/cache_replay.py; do
    [[ -f "$file" ]] || { echo "Missing file: $file" >&2; exit 1; }
done
shopt -s nullglob
for domain in code icl multidoc; do
    files=("$TRACE_ROOT/longbench-100k-k2048-1000steps-$domain/$domain/"*.npz)
    [[ ${#files[@]} -gt 0 ]] || { echo "No traces for $domain; no jobs submitted." >&2; exit 1; }
    echo "$domain: ${#files[@]} tasks, at most $MAX_PARALLEL running concurrently"
done
if [[ "$DRY_RUN" == --dry-run ]]; then
    echo 'Preview only. Each task runs one whole trace, six policies, and ratios 1, 1.5, 2, 3, 4.'
    exit 0
fi
command -v sbatch >/dev/null
[[ -x "${EVAL_VENV:-.venv-eval}/bin/python" ]] || { echo 'Missing evaluation Python environment' >&2; exit 1; }
RUN="results/traditional_arrays_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p logs "$RUN"
printf 'domain\tjob_id\ttasks\ttrace_list\toutput_root\n' > "$RUN/jobs.tsv"
for domain in code icl multidoc; do
    files=("$TRACE_ROOT/longbench-100k-k2048-1000steps-$domain/$domain/"*.npz)
    printf '%s\n' "${files[@]}" > "$RUN/$domain-traces.txt"
    job=$(sbatch --parsable --job-name="traditional-$domain" --time="$EVAL_TIME" --array="0-$((${#files[@]}-1))%$MAX_PARALLEL" scripts/engaging_trace_array.sbatch "$RUN/$domain-traces.txt" "$RUN/$domain")
    job=${job%%;*}
    printf '%s\t%s\t%s\t%s\t%s\n' "$domain" "$job" "${#files[@]}" "$RUN/$domain-traces.txt" "$RUN/$domain" >> "$RUN/jobs.tsv"
    echo "Submitted $domain array $job"
done
echo "Results and trace lists: $RUN"
echo 'Monitor: squeue -u "$USER"'
