#!/usr/bin/env bash
# Collect experiment traces, benchmark CASHS and its experts, and plot the idx0 tradeoff.
set -euo pipefail

cd "$(dirname "$0")/.."

usage() {
    cat <<'USAGE'
Usage:
  bash scripts/run_all.sh [--engaging] [--idx-only] [--skip-collection]
  bash scripts/run_all.sh --experiment capacity|k-sweep|tau --out DIR
       [--trace-root DIR] [--workers N] [--resume] [--dry-run]
       [--submit --cluster-config FILE]

Without --experiment, run the existing collection/CASHS workflow.
Experiment mode uses existing traces and runs locally by default.
--submit submits CPU Slurm jobs; --engaging selects GPU trace collection.
--workers is local-only; --cluster-config is submit-only (default: configs/engaging.json).
Experiment paths are relative to the repository root. Set PYTHON to override python3
for experiment mode. After Slurm tasks finish, run evaluate.py report --input DIR.
USAGE
}
fail() { echo "Error: $*" >&2; usage >&2; exit 2; }
need_value() {
    [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "$1 requires a value"
}
collect=(python3 scripts/collect_batch.py)
idx_only=false
skip_collection=false
engaging=false
experiment=""
trace_root=traces
out=""
workers=1
cluster_config=configs/engaging.json
submit=false
experiment_options=false
workers_set=false
cluster_set=false
extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --engaging)
            engaging=true
            collect=(sbatch --wait --partition=mit_normal_gpu --gres=gpu:l40s:1
                     scripts/collect_traces.sbatch)
            shift ;;
        --idx-only) idx_only=true; shift ;;
        --skip-collection) skip_collection=true; shift ;;
        --experiment) need_value "$@"; experiment=$2; shift 2 ;;
        --trace-root) need_value "$@"; trace_root=$2; experiment_options=true; shift 2 ;;
        --out) need_value "$@"; out=$2; experiment_options=true; shift 2 ;;
        --workers) need_value "$@"; workers=$2; workers_set=true; experiment_options=true; shift 2 ;;
        --cluster-config) need_value "$@"; cluster_config=$2; cluster_set=true; experiment_options=true; shift 2 ;;
        --submit) submit=true; experiment_options=true; shift ;;
        --resume|--dry-run) extra+=("$1"); experiment_options=true; shift ;;
        *) fail "Unknown option: $1" ;;
    esac
done

if [[ -n "$experiment" ]]; then
    if "$engaging" || "$idx_only" || "$skip_collection"; then
        fail "Collection flags cannot be combined with --experiment; use --submit for CPU Slurm jobs"
    fi
    case "$experiment" in
        capacity) config=configs/capacity.json ;;
        k-sweep) config=configs/k-sweep.json ;;
        tau) config=configs/tau-sensitivity.json ;;
        *) fail "Unknown experiment: $experiment" ;;
    esac
    [[ -n "$out" ]] || fail "--experiment requires --out"
    if "$submit"; then
        "$workers_set" && fail "--workers is local-only; set parallel in the cluster config"
        command=(submit --cluster-config "$cluster_config")
    else
        "$cluster_set" && fail "--cluster-config requires --submit"
        [[ "$workers" =~ ^[1-9][0-9]*$ ]] || fail "--workers must be a positive integer"
        command=(run --workers "$workers")
    fi
    exec "${PYTHON:-python3}" scripts/evaluate.py "${command[@]}" \
        --config "$config" --trace-root "$trace_root" --out "$out" "${extra[@]}"
fi
"$experiment_options" && fail "Evaluation options require --experiment"

trace_prefix=traces/qwen3-4b-thinking-2507_oracle_k2048_100k_idx
collect_one() {
    local index=$1 domain=$2 offset=$3
    if [[ ! -s "${trace_prefix}${index}.npz" ]]; then
        "${collect[@]}" --domains "$domain" --offset "$offset" --count 1 --k 2048
    fi
}

benchmark_traces=(--suite small)
if "$idx_only"; then
    benchmark_traces=(--traces "${trace_prefix}"{0,2,7}.npz)
fi

# Phase 1. Collect traces
# Offsets are zero-based within each domain in longbench_100k_order.tsv.
if "$skip_collection"; then
    echo "Phase 1 â€” Skip trace collection"
elif "$idx_only"; then
    echo "Phase 1 â€” Collect idx0, idx2, and idx7"
    collect_one 0 icl 30
    collect_one 2 multidoc 31
    collect_one 7 code 23
else
    echo "Phase 1 â€” Collect traces"
    "${collect[@]}" --domains code --count 40 --k 2048
    collect_one 0 icl 30
fi

# Phase 2. Benchmark CASHS variants and their component policies
echo "Phase 2 â€” Benchmark CASHS variants and components"
# bench.py always includes lru-hisparse and belady.
python3 scripts/bench.py "${benchmark_traces[@]}" \
    --add CASHS CASHS-rank attention-recency LeCar lfu lru-2 s3-fifo arc-prio

# Phase 3. Generate the idx0 cache access and performance tradeoff figure for CASHS
echo "Phase 3 â€” Plot the CASHS performance tradeoff"
bash scripts/CASHS_performance_tradeoff.sh
