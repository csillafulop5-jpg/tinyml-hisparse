#!/bin/bash
# From the Engaging project directory: bash scripts/submit_domain_evals.sh
# Preview without submitting: bash scripts/submit_domain_evals.sh --dry-run
# Optional overrides: EVAL_TIME=08:00:00 EVAL_MEM=32G bash scripts/submit_domain_evals.sh
set -euo pipefail

usage() {
    echo "Usage: bash scripts/submit_domain_evals.sh [--dry-run]"
    echo "Submits capacity, K=512, and K=1024 sweeps for code, icl, and multidoc."
}
DRY_RUN=0
if [[ $# -gt 0 ]]; then
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 1 ;;
    esac
fi
[[ $# -le 1 ]] || { usage >&2; exit 1; }
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DOMAINS=(code icl multidoc)
EVAL_TIME=${EVAL_TIME:-04:00:00}
EVAL_MEM=${EVAL_MEM:-16G}
EVAL_VENV=${EVAL_VENV:-.venv-eval}
TRACE_ROOT=${TRACE_ROOT:-traces}

# Check everything before submitting any jobs.
for required in scripts/engaging_evaluate.sbatch scripts/evaluate.py scripts/analyze_evaluation.py; do
    [[ -f "$required" ]] || { echo "Missing required file: $required" >&2; exit 1; }
done
shopt -s nullglob
for domain in "${DOMAINS[@]}"; do
    folder="$TRACE_ROOT/longbench-100k-k2048-1000steps-$domain/$domain"
    files=("$folder"/*.npz)
    if [[ ${#files[@]} -eq 0 ]]; then
        echo "No .npz traces found in $folder; no jobs submitted." >&2
        exit 1
    fi
    echo "$domain: ${#files[@]} traces in $folder"
done
if [[ $DRY_RUN -eq 0 ]]; then
    command -v sbatch >/dev/null || { echo "sbatch unavailable. Run this on Engaging's login node." >&2; exit 1; }
    [[ -x "$EVAL_VENV/bin/python" ]] || {
        echo "Missing $EVAL_VENV/bin/python. Create the evaluation environment first." >&2
        exit 1
    }
fi

RUN="results/domains_$(date +%Y%m%d_%H%M%S)_$$"
if [[ $DRY_RUN -eq 0 ]]; then
    mkdir -p logs results
    mkdir "$RUN"
    printf 'domain\texperiment\tjob_id\toutput\tlog\n' > "$RUN/jobs.tsv"
    trap 'echo "Submission stopped. Previously submitted jobs remain queued/running; see $RUN/jobs.tsv." >&2' ERR
fi

submit() {
    local domain=$1 experiment=$2
    shift 2
    local name="eval-${domain}-${experiment}"
    local output="$RUN/$domain/$experiment"
    local pattern="$TRACE_ROOT/longbench-100k-k2048-1000steps-$domain/$domain/*.npz"
    local command=(sbatch --parsable --export=ALL --job-name="$name"
        --time="$EVAL_TIME" --mem="$EVAL_MEM" scripts/engaging_evaluate.sbatch
        --traces "$pattern" --policies lru-2 attention-recency "$@" --out "$output")
    if [[ $DRY_RUN -eq 1 ]]; then
        printf 'Would run: '; printf '%q ' "${command[@]}"; printf '\n'
    else
        local response jobid
        response=$("${command[@]}")
        jobid=${response%%;*}
        [[ "$jobid" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $response" >&2; return 1; }
        printf '%s\t%s\t%s\t%s\t%s\n' "$domain" "$experiment" "$jobid" "$output" "logs/$name-$jobid.out" >> "$RUN/jobs.tsv"
        echo "Submitted $jobid: $domain / $experiment"
    fi
}

for domain in "${DOMAINS[@]}"; do
    submit "$domain" capacity --ratios 1 1.5 2 3 4
    submit "$domain" k512 --topk 512 --ratios 1 2 4
    submit "$domain" k1024 --topk 1024 --ratios 1 2 4
done
if [[ $DRY_RUN -eq 1 ]]; then
    echo "Preview complete: nine commands shown; no jobs submitted or directories created."
else
    echo "Submitted nine CPU jobs. Results directory: $RUN"
    echo "Job IDs and log paths: $RUN/jobs.tsv"
    echo 'Monitor: squeue -u "$USER"'
    echo "Each completed experiment has its own report.html."
fi
