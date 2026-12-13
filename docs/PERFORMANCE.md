# Profile policy performance


### CASHS performance tradeoff

Reproduce the idx0 plot for CASHS vote, CASHS rank, and their seven component
policies at K = 2,048 and B = 4,096. The figure shows CPU cache access time per
decode step and a table of peak retained metadata. Plotting requires Matplotlib.

```sh
bash scripts/CASHS_performance_tradeoff.sh
```

The script checks `results/cashs_components_performance.csv` for a full set of
idx0 measurements at K = 2,048 and B = 4,096. If it finds them, it plots directly
from the CSV. If they are missing or incomplete, it runs the simulation first.
Both paths write `results/cashs_components_performance.png`.

Collecting measurements requires
`traces/qwen3-4b-thinking-2507_oracle_k2048_100k_idx0.npz`.
To refresh an existing set of measurements, run:

```sh
bash scripts/CASHS_performance_tradeoff.sh --rerun
```

This replays all 1,000 decode steps across all 36 layers on the CPU and replaces
the CSV and figure. The saved CSV uses ARC, while fresh runs use ARC-prio,
the current CASHS expert. Access times depend on the machine and its load. For the
metadata table, each policy's retained bytes are summed across layers at each
step, and the table reports the largest per-step total.

When the CSV contains either CASHS variant and all seven components for the same
trace, cache capacity, and decode steps, the access-time panel shows the sum of
the seven standalone policy times as a gray dashed line. Use
`--policies CASHS CASHS-rank` to plot both variants and the sum without plotting
each component curve.

On this 100K trace (1,000 decode steps, 36 layers), the seven standalone policies
totaled 34.44 s of CPU policy access time. Both variants exceeded the sum at
every decode step. The rank variant was measured in a separate replay with the
same trace and cache capacity.

| Variant | CPU policy access time | Above component sum | Peak retained metadata |
|---|---:|---:|---:|
| CASHS vote | 53.06 s | 54.1% | 827.20 MiB |
| CASHS rank | 54.00 s | 56.8% | 827.20 MiB |

[Per-step CSV](../results/cashs_components_performance.csv) ·
[Performance plot](../results/cashs_components_performance.png)

To profile the benchmark suite and plot one trace at 2×K, run:

```sh
python scripts/bench.py --add attention-recency CASHS --jobs 1 \
    --perf-out results/bench_performance.csv
python scripts/plot_performance.py results/bench_performance.csv --capacity 4096 \
    --trace qwen3-4b-thinking-2507_oracle_k2048_100k_idx0.npz
```

To collect CASHS expert weights and performance metrics in the same replay, run:

```sh
python scripts/log_weights.py --policy CASHS --ratio 2 \
    --out results/cashs_weights --perf-out results/cashs_performance.csv
python scripts/plot_performance.py results/cashs_performance.csv
```

The plotter needs Matplotlib and writes a PNG alongside the CSV by default.
The PNG shows per-step access time and a table of retained metadata at each
policy's peak total memory step.
Use `--policies` to filter the plotted policies or `--out` to choose the image path.

Each row sums measurements over the replayed layers and groups for one decode step.
`access_ns` times CPU policy execution, including nested experts. Summing it over
steps gives total policy access time. Setup, simulator checks, and memory accounting
are outside the timer. Use one benchmark job for timing comparisons.

The memory columns count retained NumPy backing buffers after each step, using
the simulator's allocated shapes and dtypes. They include shadow expert state and
exclude shared trace inputs, diagnostic logs, Python object overhead, transient
workspace, and KV payloads. These are simulator metadata bytes. GPU metadata
estimates require the target implementation's buffer layout and dtypes.
