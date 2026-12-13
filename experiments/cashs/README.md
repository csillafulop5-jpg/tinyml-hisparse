# CASHS, expert weights, and context length

`per_trace.py` runs CASHS (approval vote, called CASHS-vote in the plots), CASHS-rank and any other
policies on one trace and stores, per ratio, the miss rate per decode step (mean over layers) and
CASHS's expert weights per step. About 5 min per trace on 8 cores.

| File | |
|---|---|
| `per_trace.py` | one trace → `<out-dir>/<domain>/<trace>.npz` |
| `job.sbatch` | Slurm array, one task per trace |
| `plot_weights.py` | CASHS expert weights over decode steps (paper figure) |
| `summarize.py` | table of miss rate and gap closed (all traces and per domain), expert-weight plots |
| `per_layer_cashs.py` | CASHS per (step, layer), written into `../decode_steps` result files |
| `ctx_table.py`, `plot_ctx.py`, `plot_ctx_combined.py` | per-context-length table and plots |
| `plot_ctx_scaled.py` | context length with the cache scaled with the context (not in the paper) |
| `tables/` | the tables we got |

ARC: these runs used the PriorityCache ARC, which is registered as `arc-prio` (`arc` is the
full-Cache ARC). `per_trace.py` maps `arc` to `arc-prio` and stores it under `arc`.

## All traces (CASHS table and expert weights)

```bash
TRACE_ROOT=/path/to/traces                      # holds code/ icl/ multidoc/
find "$TRACE_ROOT" -name '*.npz' | sort > traces.txt
mkdir -p logs results
sbatch --array=1-$(wc -l < traces.txt)%60 job.sbatch          # 2×K and 4×K
# 1.5×K: ARGS="--ratios 1.5 --out-dir results_b15" ... (or run per_trace.py with those options)
python summarize.py results --out plots
```

## Context length

One prompt (LongBench-v2 index 0) truncated to 16k, 32k, 64k, 100k and 128k tokens, 1,000 steps each:

```bash
for t in /path/to/context_traces/*.npz; do
  python per_trace.py "$t" --out-dir results_ctx --ratios 1.5 2 4 --jobs 8 \
    --policies CASHS CASHS-rank attention-recency s3-fifo LeCar arc lru-2 lfu lru-hisparse belady random
done
python ctx_table.py results_ctx/<folder> --out plots_ctx
python plot_ctx_combined.py results_ctx/<folder> --out plots_ctx   # context_2xK.png (paper figure)
```
