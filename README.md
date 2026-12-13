# CASHS Hits Different

Which tokens should stay on the GPU when an LLM uses Top-K sparse attention? This repo is a trace-driven
simulator for **GPU KV-cache replacement policies in Top-K sparse attention**, following HiSparse
([paper](https://arxiv.org/abs/2608.07009), §4.3). It compares classic policies (LRU, LFU, ARC, LeCaR,
S3-FIFO, …), an attention-aware policy (Attention-Recency), and **CASHS**, which combines them
by letting each policy vote on which tokens to evict ([how CASHS works](docs/CASHS.md)), against the
offline optimum (Bélády).

## Quickstart

1. Install:

   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Download a sample of traces from our [Google Drive folder](https://drive.google.com/drive/folders/1RWFgzGDhtxbVeqRs3-iZX8UfXK0cJxJ5)
   (3 traces at 100k tokens, plus one prompt at 16k–128k tokens; 3 GB):

   ```bash
   bash scripts/download_traces.sh
   ```

   Larger sets: `paper` (all 120 traces, 52 GB) and `k-sweep` (K = 512 / 1024 / 4096, ~108 GB),
   e.g. `bash scripts/download_traces.sh paper`.

3. Run everything on them (CPU only, no GPU needed):

   ```bash
   bash scripts/run_all.sh --idx-only --skip-collection
   ```

   This benchmarks CASHS and the other policies, profiles their CPU time and memory, and writes the
   figures of the additional experiments to `results/figures/`.

## More experiments

| To … | Run | Details |
|---|---|---|
| Reproduce the main results on all 120 traces | `bash scripts/download_traces.sh paper` then `bash scripts/run_all.sh --skip-collection` | [docs/RUN_ALL.md](docs/RUN_ALL.md) |
| Reproduce CASHS miss rates and performance tradeoff evaluations | `python scripts/bench.py --add CASHS CASHS-rank` for miss rates, `bash scripts/CASHS_performance_tradeoff.sh` for the figure | [CASHS reproduction guide](docs/CASHS.md#reproduce-the-cashs-results) |
| Compare policies across cache sizes, K and τ | `bash scripts/download_traces.sh paper k-sweep` then `bash scripts/run_all.sh --experiment capacity --trace-root traces --out results/capacity_run` (or `k-sweep`, `tau`) | [docs/PAPER_EVALUATION.md](docs/PAPER_EVALUATION.md) |
| Context length, performance over decode steps, CASHS expert weights | part of `run_all.sh` | [experiments/README.md](experiments/README.md) |
| Collect new traces (needs a GPU) | `python scripts/collect_batch.py …`, or `bash scripts/run_all.sh` without `--skip-collection` | [docs/TRACE_COLLECTION.md](docs/TRACE_COLLECTION.md), [docs/ENGAGING.md](docs/ENGAGING.md) |
| Benchmark a policy, or write your own | `python scripts/bench.py --add <policy>` | [docs/BENCHMARK.md](docs/BENCHMARK.md), [my_policies/README.md](my_policies/README.md) |

Reference for the config-driven evaluation: [docs/EVALUATION.md](docs/EVALUATION.md),
[docs/EXPERIMENT_INTERFACE.md](docs/EXPERIMENT_INTERFACE.md), [docs/SLURM_EVALUATION.md](docs/SLURM_EVALUATION.md),
[docs/IMPORTED_POLICIES.md](docs/IMPORTED_POLICIES.md).

## Background: the setup in 30 seconds

- At every decode step, each layer selects the **K = 2048** most important past tokens and attends only to those.
- The full KV cache lives in CPU memory. Each layer has a small GPU cache, and every selected token must be in it. A selected token that isn't there is a **miss** and gets fetched over PCIe.
- Cache size is given as a multiple of K:
  - **1×K:** the cache holds only the current selection. Every policy behaves the same; hits come only from tokens that were also selected in the previous step. This is the baseline.
  - **2×K:** K spare slots. Your policy decides which dropped-out tokens to keep in them. This is the paper's main setting.
  - **4×K:** more spare slots.
- The **traces** record which tokens every layer selected at each of 1,000 decode steps. The simulator replays them, so testing a policy needs no model and no GPU.

## Layout

```
hisim/                 the simulator
  simulator.py           cache replay + metrics
  policies.py            built-in policies (lru, lru-hisparse, fifo, random, lfu, belady)
  trace.py               Trace load/save
  collect.py             attention hook for trace collection
my_policies/           the other policies (auto-loaded), including CASHS (cashs.py, see docs/CASHS.md)
scripts/
  run_all.sh             runs everything for the paper
  download_traces.sh     downloads the paper's traces from Google Drive
  bench.py               one-command benchmark
  collect_batch.py       trace collection (collect_traces.py: one trace; collect_traces.sbatch: Slurm)
  evaluate.py            config-driven capacity / K / τ evaluation
  run_sim.py, summarize.py, pack_traces.sh, ...
experiments/           additional experiments: context length, decode steps, CASHS expert weights
configs/               configs for the capacity, K and τ evaluations
docs/                  guides
results/               reference results (baseline/ is checked by scripts/check_baseline.py)
tests/                 pytest (`pytest -q`)
longbench_100k_order.tsv   the LongBench-v2 prompts used for the traces
```
