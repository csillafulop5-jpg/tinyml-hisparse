#!/bin/bash
# Full original K=2048 cohort: 40 traces per domain, unchanged pilot analysis.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --dry-run ) ]]; then
    echo "Usage: bash scripts/submit_departure_full.sh [--dry-run]" >&2
    exit 1
fi
export LC_ALL=C
root=${TRACE_ROOT:-$PWD/traces}
parallel=${MAX_PARALLEL:-5}
[[ "$parallel" =~ ^[1-9][0-9]*$ ]] || { echo 'MAX_PARALLEL must be a positive integer'; exit 1; }
[[ -f scripts/analyze_departure_reuse.py && -f scripts/engaging_departure_reuse.sbatch ]]
shopt -s nullglob
# Validate all domains before any submission.
for domain in code icl multidoc; do
    files=("$root/longbench-100k-k2048-1000steps-$domain/$domain/"*_k2048_100k_idx*.npz)
    [[ ${#files[@]} -eq 40 ]] || { echo "Expected 40 $domain traces, found ${#files[@]} in $root; nothing submitted."; exit 1; }
    for trace in "${files[@]}"; do
        [[ -f "$trace" && -s "$trace" ]] || { echo "Missing or empty trace: $trace"; exit 1; }
    done
    echo "$domain: 40 tasks; horizons 1, 5, 10, 50; concurrency limit $parallel"
done
[[ ${1:-} != --dry-run ]] || exit 0
base="$HOME/orcd/scratch/hisparse_sim"
mkdir -p "$base"
run=$(mktemp -d "$base/departure_full_XXXXXXXX")
echo "SAVE results path: $run"
printf 'domain\tjob_id\n' > "$run/jobs.tsv"
for domain in code icl multidoc; do
    files=("$root/longbench-100k-k2048-1000steps-$domain/$domain/"*_k2048_100k_idx*.npz)
    printf '%s\n' "${files[@]}" > "$run/$domain.txt"
    job=$(sbatch --parsable --job-name="depart-full-$domain" --array="0-39%$parallel" --output="$run/$domain-%A_%a.out" scripts/engaging_departure_reuse.sbatch "$run/$domain.txt" "$run/$domain" "$domain")
    printf '%s\t%s\n' "$domain" "$job" >> "$run/jobs.tsv"
    echo "Submitted $domain: $job"
done
echo "All 120 tasks submitted. Results: $run"
