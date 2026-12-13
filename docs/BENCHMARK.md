# Run the benchmark (`scripts/bench.py`)


```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
unzip hisparse_traces.zip                     # from the shared Drive; creates traces/*.npz

python scripts/bench.py                       # default: the three 100k traces, LRU + Bélády (~35 s)
python scripts/bench.py --add my-policy       # ... plus your policy (any number of names)
python scripts/bench.py --all-policies        # every registered policy
python scripts/bench.py --suite all           # all 7 traces (adds the 16k-128k length sweep)
python scripts/bench.py --steps 200           # first 200 steps only: quick iteration
python scripts/bench.py --traces traces/X.npz # specific file(s)
python scripts/bench.py --list                # available traces and policies
```

`lru-hisparse` (the paper's LRU) and `belady` (the offline optimum) always run. The output shows, per trace and on average:

| Column | Meaning |
|---|---|
| `1xK` `2xK` `4xK` | Miss rate: the share of selected tokens not on the GPU, averaged over steps and layers. This is the paper's metric. |
| `removes` | The share of 1×K misses removed at 2×K. Use it to compare across models. |
| `gap closed` | `(LRU − policy) / (LRU − Bélády)` at 2×K. **The number to improve:** 0% means no better than LRU, 100% means optimal. |

Results are saved to `results/bench_<suite>_<time>.csv`. With `--steps` below 1000, cold-start misses inflate the rates, so compare policies only with each other there.

