# Performance over decode steps

For every trace: the miss rate per (decode step, layer) of LRU, Bélády, Attention-Recency (default
and tuned), LeCaR, ARC, LRU-2, LFU and S3-FIFO at 2×K, plus each layer's working set (distinct
tokens selected in the last W = 10/25/50/75/100/150 steps). About 25 s per trace on 8 cores.

| File | |
|---|---|
| `per_trace.py` | one trace → `<out-dir>/<domain>/<trace>.npz` |
| `job.sbatch` | Slurm array, one task per trace |
| `rerun_policy.py` | add or recompute one policy in existing result files |
| `../cashs/per_layer_cashs.py` | add CASHS / CASHS-rank per (step, layer) to these result files |
| `plot_combined.py` | miss rate and working set over decode steps, averaged over traces; correlations; `summary_<r>xK.csv` |
| `plot_pooled.py` | example trace, and miss rate / gap closed grouped by working set size (`--side`: the paper figure) |

## Run

```bash
TRACE_ROOT=/path/to/traces                      # holds code/ icl/ multidoc/
find "$TRACE_ROOT" -name '*.npz' | sort > traces.txt
mkdir -p logs results

# Slurm (set a CPU partition in job.sbatch; VENV=/path/to/venv if not ~/hisparse-sim/.venv)
sbatch --array=1-$(wc -l < traces.txt)%60 job.sbatch
# or locally
while read t; do python per_trace.py "$t" --out-dir results --jobs 8; done < traces.txt

# CASHS per layer (slow: ~10 min per trace and policy)
python ../cashs/per_layer_cashs.py results "$TRACE_ROOT" --policies CASHS-rank CASHS --ratio 2 --jobs 8
```

Finished traces are skipped, so a failed array can be resubmitted as is.

## Paper figures

```bash
python plot_pooled.py results --window 10 --ratio 2 --out plots \
    --example icl/qwen3-4b-thinking-2507_oracle_k2048_100k_idx0.npz   # example_ws10_2xK.png
python plot_pooled.py results --window 10 --ratio 2 --out plots --side   # miss_vs_ws10_2xK_side.png
python plot_combined.py results --window 10 --ratio 2 --out plots     # averages, correlations, summary CSV
```
