# CASHS Hits Different

A trace-driven simulator for **GPU KV-cache replacement policies in Top-K sparse attention**, following HiSparse ([paper](https://arxiv.org/abs/2608.07009), §4.3).

Run the main experiment workflow from the repository root with
`bash scripts/run_all.sh`, or use `bash scripts/run_all.sh --engaging` on MIT
Engaging. Set up the Python environment below and install Matplotlib for plotting
before running it. The script collects the 40 code traces and collects idx0 if
needed, benchmarks both CASHS variants and their component policies on the 100K
traces, then generates the idx0 access-time and metadata figure. On Engaging, it
waits for each Slurm collection job to finish before continuing.

For a shorter run, use `bash scripts/run_all.sh --idx-only`. This collects and
benchmarks only the three 100K traces idx0, idx2, and idx7, reusing any that are
already present. Combine it with `--engaging` to collect through Slurm.
If you already have the traces in `traces/`, add `--skip-collection` to go
straight to benchmarking and plotting:

```sh
bash scripts/run_all.sh --idx-only --skip-collection
```

## Policy capacity, K, and tau experiments

For the paper's cross-domain policy comparisons and hyperparameter sensitivity,
use the config-driven CPU evaluator. It works locally without a GPU or Engaging:

```bash
python -m pip install -r requirements.txt
python scripts/evaluate.py run --config configs/capacity.json --trace-root traces --out results/capacity_run --workers 1
```

On a system with Bash, the shared runner can select these experiments:

```bash
bash scripts/run_all.sh --experiment capacity --trace-root traces --out results/capacity_run
bash scripts/run_all.sh --experiment k-sweep --trace-root traces --out results/k_run
bash scripts/run_all.sh --experiment tau --trace-root traces --out results/tau_run
```

These commands use existing traces and generate reports after local execution.
Forward `--workers N`, `--resume`, or `--dry-run` as needed. For CPU Slurm jobs,
add `--submit --cluster-config configs/engaging.json`; generate the report after
all jobs finish with `python scripts/evaluate.py report --input OUTPUT_DIR`.
`--engaging` remains specific to GPU collection in the default workflow.
Paths are relative to the repository root; `PYTHON` can override `python3` in
experiment mode. The direct Python command above also works without Bash.

The [evaluation guide](docs/PAPER_EVALUATION.md) describes the required trace layout,
configs for capacity, collected K=512/1024/2048/4096, and tau=50/100, and the CSV,
Markdown and plot outputs. Use `--dry-run` to validate inputs or `--resume` to
continue an interrupted run. [Slurm submission](docs/SLURM_EVALUATION.md) is optional.
This complements the collection/CASHS workflow above and uses the same simulator.
The capacity and K configs compare the eight individual policies; CASHS remains
in the existing run-all workflow.

## Trace Collection Overview

From the repository root, collect 40 code traces at K=2048 using the paper's
[prompt manifest](longbench_100k_order.tsv):

```bash
python scripts/collect_batch.py --domains code --count 40 --k 2048
```

On MIT [Engaging](docs/ENGAGING.md), run this after activating the Python environment:

```bash
sbatch --partition=mit_normal_gpu --gres=gpu:l40s:1 \
  scripts/collect_traces.sbatch --domains code --count 40 --k 2048
```

Add `--dry-run` to the Python command to preview indices and output paths.

On reruns, collection skips nonempty files that match the expected output filenames.

For the paper collections, pass these arguments to either command. Both use 100,000 input tokens, 1,000 decode steps, and offset 0. Count applies per domain.

| Collection | Arguments |
| --- | --- |
| K=2048 archives | `--domains icl code multidoc --count 40 --k 2048` |
| K sweep (beyond K = 2048) | `--domains icl code multidoc --count 30 --k 512 1024 4096` |

See [TRACE_COLLECTION.md](docs/TRACE_COLLECTION.md) for all parameters and how to prepare a new prompt manifest.

## The setup in 30 seconds

- At every decode step, each layer selects the **K = 2048** most important past tokens and attends only to those.
- The full KV cache lives in CPU memory. Each layer has a small GPU cache, and every selected token must be in it. A selected token that isn't there is a **miss** and gets fetched over PCIe.
- Cache size is given as a multiple of K:
  - **1×K:** the cache holds only the current selection. Every policy behaves the same; hits come only from tokens that were also selected in the previous step. This is the baseline.
  - **2×K:** K spare slots. Your policy decides which dropped-out tokens to keep in them. This is the paper's main setting.
  - **4×K:** more spare slots.
- The **traces** record which tokens every layer selected at each of 1,000 decode steps. The simulator replays them, so testing a policy needs no model and no GPU.

## Run the benchmark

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

## Write a policy

Copy [my_policies/_template.py](my_policies/_template.py) to `my_policies/<name>.py`, edit it, and run `python scripts/bench.py --add <name>`. Files in `my_policies/` load automatically, except ones starting with `_`.

A policy is a **cache**: the simulator tells it which tokens step t needs, the cache decides what to keep and evict, and the simulator counts the misses (from what was cached *before* the step) and checks that every selected token is cached and the capacity is respected. There are two ways to write one, both in the template:

```python
@register("my-policy")
class MyPolicy(PriorityCache):           # A) easiest: score tokens, the base class evicts the lowest
    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        self.prio[sel] = t                # after step t

@register("my-cache")
class MyCache(Cache):                    # B) full control: manage the contents yourself
    def access(self, t, sel, hit, new_unit, scores):
        ...                               # self.insert(units) / self.evict(units); all of sel must end up cached
```

- `sel`: the token ids selected at step t. `hit`: a bool mask over `sel` (cached before the step).
- `new_unit`: the token generated at step t. It's produced on the GPU, so the cache may keep it for free (`PriorityCache` does).
- `scores[i]`: the attention probability of `sel[i]`, averaged over heads. Only selected tokens have scores, and probabilities shrink with context length, so normalize them (e.g. by rank). Set `needs_scores = True` to require them.
- `self.capacity` is the cache size; `self.resident`, `self.size` and `self.contents()` describe what's cached.
- `PriorityCache` extras: `victim_priority(t, units)` to compute priorities at eviction time, `evicted(t, units)` to see what's evicted (ARC's ghost lists).
- **Online policies must not look at `stream` beyond step t.** Only `belady` (`offline = True`) does.

Built-in policies: `lru`, `lru-hisparse` (within a step, hits rank above new misses), `fifo`, `random`, `lfu` (counts kept after eviction, recency tie-break) and `belady`. They're all in [hisim/policies.py](hisim/policies.py). Teammate policies in `my_policies/`: `lru-2`, `lru-2-crp`, `lru-3-crp` (LRU-K) and `arc` (ARC, Megiddo & Modha 2003). ARC variants and three-list policies are on the `arc-all` branch.

**CASHS** combines seven policies (attention-recency, LeCaR, LRU, LFU, LRU-2, S3-FIFO and ARC) by a weighted vote, with each policy's weight learned from its misses in its own shadow cache. See [docs/CASHS.md](docs/CASHS.md).

Ideas to try: frequency/recency mixes (LRFU, ARC, 2Q), decayed attention-score sums, and learned reuse prediction from recency, frequency, score and position.

## Additional experiments

The code for the paper's additional experiments (beyond the main policy comparison) is in [experiments/](experiments/README.md):

- `experiments/cashs/`: CASHS and the individual policies per trace, CASHS expert weights over decode steps, and the effect of context length (one prompt truncated to 16K-128K tokens).
- `experiments/decode_steps/`: miss rate and working set size over decode steps, and miss rate grouped by working set size.
- `experiments/long_decode/`: 5,000-step traces, showing why we use 1,000 decode steps.

Each folder has a README with the commands and the paper figures it makes.

## Layout

TODO: edit to filetree format for clarity?

```
scripts/bench.py      one-command benchmark          my_policies/      your policies (auto-loaded)
hisim/policies.py     built-in policies              hisim/simulator.py cache replay + metrics
hisim/trace.py        Trace load/save                hisim/collect.py   attention hook for collection
scripts/collect_batch.py, collect_traces.sbatch, run_sim.py, summarize.py, pack_traces.sh
docs/ENGAGING.md      cluster guide                  tests/            pytest (15 tests, ~5 s)
```

## Profile policy performance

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

[Per-step CSV](results/cashs_components_performance.csv) ·
[Performance plot](results/cashs_components_performance.png)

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
