#!/bin/bash
# Default: all three domains at K=512,1024,4096 found under scratch.
# Missing groups are skipped explicitly. Preview with --dry-run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ $# -eq 0 || ( $# -eq 1 && $1 == --dry-run ) ]]
root=${TRACE_ROOT:-$HOME/orcd/scratch/hisparse_sim/traces}
parallel=${MAX_PARALLEL:-5}
[[ "$parallel" =~ ^[1-9][0-9]*$ ]]
shopt -s nullglob
groups=()
for domain in code icl multidoc; do
    for k in 512 1024 4096; do
        group="$domain-k$k"
        files=("$root/$group/traces/"*.npz)
        if [[ ${#files[@]} -eq 0 ]]; then
            echo "SKIP missing group: $group"
            continue
        fi
        [[ ${#files[@]} -eq 30 ]] || { echo "Expected 30 traces for $group, found ${#files[@]}; nothing submitted."; exit 1; }
        groups+=("$group")
        echo "$group: 30 tasks; two tau settings; ratios 1, 1.5, 2, 3, 4"
    done
done
[[ ${#groups[@]} -gt 0 ]]
[[ ${1:-} != --dry-run ]] || exit 0
run=$(mktemp -d "$HOME/orcd/scratch/hisparse_sim/tau_compare_XXXXXXXX")
printf 'group\tjob_id\n' > "$run/jobs.tsv"
for group in "${groups[@]}"; do
    printf '%s\n' "$root/$group/traces/"*.npz > "$run/$group.txt"
    job=$(sbatch --parsable --job-name="tau-$group" --array="0-29%$parallel" --output="$run/$group-%A_%a.out" scripts/engaging_tau_array.sbatch "$run/$group.txt" "$run/$group")
    printf '%s\t%s\n' "$group" "$job" >> "$run/jobs.tsv"
    echo "Submitted $group: $job"
done
echo "SAVE results path: $run"
