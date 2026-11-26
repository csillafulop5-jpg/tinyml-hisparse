#!/bin/bash
# Submit the trace-collection experiments on MIT Engaging (one Slurm job per trace).
#
#   bash scripts/engaging_sweep.sh main     # E1: paper comparison, 3 prompts at 100k
#   bash scripts/engaging_sweep.sh length   # E2: context-length sweep 16k-128k, same prompt
#   bash scripts/engaging_sweep.sh yarn     # E3: does YaRN explain the old Qwen3-1.7B jump?
#   bash scripts/engaging_sweep.sh all      # everything (8 jobs)
#   bash scripts/engaging_sweep.sh longbench 1 icl code multidoc --dry-run
#   K=4096 LEN=64000 bash scripts/engaging_sweep.sh longbench 1 icl code multidoc
#
# E1/E2 use Qwen3-4B-Thinking-2507: natively 256k context, so no YaRN is needed.
# Download it once on the login node first (see docs/ENGAGING.md).
# LongBench-v2 examples 0, 2, 7 are all >1M characters (translation, government multi-doc QA,
# code repo QA), so every length up to 128k is a real truncation of a longer document.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs traces results

WHICH=${1:-all}
M4=Qwen/Qwen3-4B-Thinking-2507

submit() {  # submit VAR=value ... ; extra time for long contexts
  echo "submitting: $*"
  env "$@" sbatch --time=02:00:00 --export=ALL scripts/engaging_collect.sbatch
}

if [[ $WHICH == longbench ]]; then
  shift
  if [[ ${1:-} != [1-9]* || ${1:-} == *[!0-9]* ]]; then
    echo "usage: $0 longbench COUNT {icl|code|multidoc}... [--offset=N] [--dry-run]" >&2
    exit 2
  fi
  count=$1
  shift
  dry_run=0
  indices_only=0
  offset=0
  domains=()
  for arg in "$@"; do
    case "$arg" in
      icl) domains+=("Long In-context Learning") ;;
      code) domains+=("Code Repository Understanding") ;;
      multidoc) domains+=("Multi-Document QA") ;;
      --dry-run) dry_run=1 ;;
      --indices-only) indices_only=1 ;;
      --offset=*)
        offset=${arg#*=}
        if [[ ! $offset =~ ^(0|[1-9][0-9]*)$ ]]; then
          echo "--offset must be a nonnegative integer" >&2
          exit 2
        fi
        ;;
      *) echo "unknown domain or option: $arg" >&2; exit 2 ;;
    esac
  done
  if (( ${#domains[@]} == 0 )); then
    echo "specify at least one domain: icl, code, multidoc" >&2
    exit 2
  fi
  manifest=${MANIFEST:-longbench_long.tsv}
  budget=${K:-2048}
  prompt_len=${LEN:-100000}
  steps=${STEPS:-1000}
  if [[ ! $steps =~ ^[1-9][0-9]*$ ]]; then
    echo "STEPS must be a positive integer" >&2
    exit 2
  fi
  step_tag=""
  if [[ $steps != 1000 ]]; then step_tag="_steps$steps"; fi
  if [[ ! $budget =~ ^[1-9][0-9]*$ || ! $prompt_len =~ ^[1-9][0-9]*$ ]]; then
    echo "K and LEN must be positive integers" >&2
    exit 2
  fi
  if (( prompt_len <= 64 )); then
    echo "LEN must exceed the collector's 64-token chat template allowance" >&2
    exit 2
  fi
  length_tag=$prompt_len
  if (( prompt_len % 1000 == 0 )); then length_tag="$((prompt_len / 1000))k"; fi
  indices=()
  for domain in "${domains[@]}"; do
    selected=$(awk -F '\t' -v domain="$domain" -v count="$count" -v offset="$offset" '
      NR > 1 && $3 == domain && $1 ~ /^[0-9]+$/ && !seen[$1]++ {
        if (++rank <= offset) next
        print $1
        if (++n == count) exit
      }
      END {
        if (n < count) {
          printf "%s: requested %d rows after offset %d, found %d\n", domain, count, offset, n > "/dev/stderr"
          exit 1
        }
      }
    ' "$manifest")
    if (( ! indices_only )); then
      echo "$domain: $(tr '\n' ' ' <<< "$selected")"
    fi
    while IFS= read -r idx; do indices+=("$idx"); done <<< "$selected"
  done
  if (( indices_only )); then
    printf '%s\n' "${indices[@]}"
    exit 0
  fi
  pending=()
  for idx in "${indices[@]}"; do
    out="traces/qwen3-4b-thinking-2507_oracle_k${budget}_${length_tag}${step_tag}_idx${idx}.npz"
    if [[ -s $out ]]; then
      echo "existing trace, skipping: $out"
    else
      pending+=("$idx")
      echo "row $idx -> $out"
    fi
  done
  if (( ${#pending[@]} == 0 )); then
    echo "All selected traces already exist."
  elif (( dry_run )); then
    echo "Would submit one GPU job for rows: ${pending[*]} (K=$budget LEN=$prompt_len STEPS=$steps)"
  else
    job_id=$(MODEL="$M4" LEN="$prompt_len" K="$budget" STEPS="$steps" YARN=off COLLECT_ONLY=1 \
      sbatch --parsable --time="${TIME_LIMIT:-03:00:00}" --export=ALL \
        scripts/engaging_collect.sbatch "${pending[@]}")
    echo "Submitted Slurm job $job_id for rows: ${pending[*]}"
    echo "Log: logs/hisparse-trace-${job_id%%;*}.out"
  fi
  exit 0
fi

if [[ $WHICH == main || $WHICH == all ]]; then
  for IDX in 0 2 7; do submit MODEL=$M4 LEN=100000 YARN=off IDX=$IDX; done
fi
if [[ $WHICH == length || $WHICH == all ]]; then
  # 100k for IDX 0 comes from "main"
  for LEN in 16000 32000 64000 128000; do submit MODEL=$M4 LEN=$LEN YARN=off IDX=0; done
fi
if [[ $WHICH == yarn || $WHICH == all ]]; then
  submit MODEL=Qwen/Qwen3-1.7B LEN=32000 YARN=on IDX=0
fi
echo "done. watch with: squeue -u \$USER"
