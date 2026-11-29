#!/usr/bin/env bash
set -eu

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python=${PYTHON:-python3}
out_dir=${1:-results/lecar_weight_sweep}
trace_prefix=traces/qwen3-4b-thinking-2507_oracle_k2048_100k_idx

policies=(lecar-vote-1ar lecar-vote-rank-1ar)
indices=(0 2 7)
ratio=4
total=$(( ${#policies[@]} * ${#indices[@]} ))
current=0
completed=0
skipped=0
failed=0

for policy in "${policies[@]}"; do
    for idx in "${indices[@]}"; do
        trace="$trace_preflix$idx.npz"
        label="$policy idx$idx ${ratio}xK layers=all default"
        output="$out_dir/${policy}_idx${idx}_${ratio}xK_layers-all_default"
        current=$((current + 1))
        if [[ ! -f "$trace" ]]; then
            printf '[%d/%d] Skipping %s (missing %s)\n' "$current" "$total" "$label" "$trace" >&2
            skipped=$((skipped + 1))
            continue
        fi
        printf '\n[%d/%d] Running %s\n' "$current" "$total" "$label"
        if "$python" -u scripts/log_weights.py --policy "$policy" --trace "$trace" \
            --ratio "$ratio" --out "$output"; then
            completed=$((completed + 1))
        else
            printf '[%d/%d] Failed %s\n' "$current" "$total" "$label" >&2
            failed=$((failed + 1))
        fi
    done
done

printf '\nSweep finished. Completed %d, skipped %d, failed %d.\n' "$completed" "$skipped" "$failed"
[[ "$skipped" -eq 0 && "$failed" -eq 0 ]]
