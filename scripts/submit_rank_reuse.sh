#!/bin/bash
# First five filenames in bytewise order per domain; fixed before viewing results.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ $# -eq 0 || ( $# -eq 1 && $1 == --dry-run ) ]]
export LC_ALL=C
root=${TRACE_ROOT:-$PWD/traces}
shopt -s nullglob
for domain in code icl multidoc; do
    files=("$root/longbench-100k-k2048-1000steps-$domain/$domain/"*_k2048_*.npz)
    [[ ${#files[@]} -ge 5 ]] || { echo "Need at least five $domain traces in $root"; exit 1; }
    echo "$domain: using five of ${#files[@]} traces"
    printf '%s\n' "${files[@]:0:5}"
done
[[ ${1:-} != --dry-run ]] || exit 0
base="$HOME/orcd/scratch/hisparse_sim"
mkdir -p "$base"
run=$(mktemp -d "$base/rank_reuse_XXXXXXXX")
printf 'domain\tjob_id\n' > "$run/jobs.tsv"
for domain in code icl multidoc; do
    files=("$root/longbench-100k-k2048-1000steps-$domain/$domain/"*_k2048_*.npz)
    printf '%s\n' "${files[@]:0:5}" > "$run/$domain.txt"
    job=$(sbatch --parsable --job-name="reuse-$domain" --array=0-4%3 --output="$run/$domain-%A_%a.out" scripts/engaging_rank_reuse.sbatch "$run/$domain.txt" "$run/$domain" "$domain")
    printf '%s\t%s\n' "$domain" "$job" >> "$run/jobs.tsv"
    echo "Submitted $domain: $job"
done
echo "SAVE results path: $run"
