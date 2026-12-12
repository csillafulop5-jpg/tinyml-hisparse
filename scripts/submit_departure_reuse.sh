#!/bin/bash
# Reuse the exact trace lists from the original rank-reuse pilot.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ $# -eq 0 || ( $# -eq 1 && $1 == --dry-run ) ]]
pilot=${PILOT_RUN:-$HOME/orcd/scratch/hisparse_sim/rank_reuse_ecvZxE38}
for domain in code icl multidoc; do
    [[ -f "$pilot/$domain.txt" ]] || { echo "Missing pilot list: $pilot/$domain.txt"; exit 1; }
    mapfile -t traces < "$pilot/$domain.txt"
    [[ ${#traces[@]} -eq 5 ]] || { echo "Expected five traces for $domain"; exit 1; }
    for trace in "${traces[@]}"; do
        [[ -f "$trace" ]] || { echo "Missing trace: $trace"; exit 1; }
    done
    echo "$domain: same five traces as original pilot"
    printf '%s\n' "${traces[@]}"
done
[[ ${1:-} != --dry-run ]] || exit 0
base="$HOME/orcd/scratch/hisparse_sim"
mkdir -p "$base"
run=$(mktemp -d "$base/departure_reuse_XXXXXXXX")
printf 'domain\tjob_id\n' > "$run/jobs.tsv"
for domain in code icl multidoc; do
    cp "$pilot/$domain.txt" "$run/$domain.txt"
    job=$(sbatch --parsable --job-name="depart-$domain" --array=0-4%3 --output="$run/$domain-%A_%a.out" scripts/engaging_departure_reuse.sbatch "$run/$domain.txt" "$run/$domain" "$domain")
    printf '%s\t%s\n' "$domain" "$job" >> "$run/jobs.tsv"
    echo "Submitted $domain: $job"
done
echo "SAVE results path: $run"
