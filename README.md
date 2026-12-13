# CASHS Hits Different

A trace-driven simulator for **GPU KV-cache replacement policies in Top-K sparse attention**, following HiSparse ([paper](https://arxiv.org/abs/2608.07009), §4.3).

## The setup in 30 seconds

- At every decode step, each layer selects the **K = 2048** most important past tokens and attends only to those.
- The full KV cache lives in CPU memory. Each layer has a small GPU cache, and every selected token must be in it. A selected token that isn't there is a **miss** and gets fetched over PCIe.
- Cache size is given as a multiple of K:
  - **1×K:** the cache holds only the current selection. Every policy behaves the same; hits come only from tokens that were also selected in the previous step. This is the baseline.
  - **2×K:** K spare slots. Your policy decides which dropped-out tokens to keep in them. This is the paper's main setting.
  - **4×K:** more spare slots.
- The **traces** record which tokens every layer selected at each of 1,000 decode steps. The simulator replays them, so testing a policy needs no model and no GPU.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Traces are not in git (each is several hundred MB). Download the ones from the paper from our [Google Drive folder](https://drive.google.com/drive/folders/1RWFgzGDhtxbVeqRs3-iZX8UfXK0cJxJ5) instead of collecting them:

```bash
bash scripts/download_traces.sh             # 3 traces at 100k + idx0 at 16k-128k (3 GB): enough to try everything
bash scripts/download_traces.sh paper       # all 120 traces (52 GB)
bash scripts/download_traces.sh k-sweep     # K = 512 / 1024 / 4096 (~108 GB; K = 4096 alone is 80 GB)
bash scripts/download_traces.sh long        # the 5,000-step traces (6 GB)
```

Then run the experiments with `--skip-collection`. To collect new traces (needs a GPU), see the [trace collection guide](docs/TRACE_COLLECTION.md).

## Reproduce the paper

| What | Command | Details |
|---|---|---|
| Everything for CASHS: collect traces, benchmark CASHS and its experts, the CASHS performance plot, and the additional-experiment figures | `bash scripts/run_all.sh` (`--engaging`, `--idx-only`, `--skip-collection`) | [docs/RUN_ALL.md](docs/RUN_ALL.md) |
| Policy comparison across cache capacities, K and τ | `bash scripts/run_all.sh --experiment capacity` (or `k-sweep`, `tau`) | [docs/RUN_ALL.md](docs/RUN_ALL.md), [docs/PAPER_EVALUATION.md](docs/PAPER_EVALUATION.md) |
| Additional experiments: context length, decode steps, CASHS expert weights | part of `run_all.sh` | [experiments/README.md](experiments/README.md) |

Only trace collection needs a GPU; everything else replays traces on the CPU.

## Documentation

| Topic | Where |
|---|---|
| Collect traces (locally or on MIT Engaging) | [docs/TRACE_COLLECTION.md](docs/TRACE_COLLECTION.md), [docs/ENGAGING.md](docs/ENGAGING.md) |
| Benchmark policies on traces (`scripts/bench.py`) | [docs/BENCHMARK.md](docs/BENCHMARK.md) |
| Write your own policy | [my_policies/README.md](my_policies/README.md) |
| CPU time and memory of the policies | [docs/PERFORMANCE.md](docs/PERFORMANCE.md) |
| Config-driven evaluation (capacity, K, τ) | [docs/PAPER_EVALUATION.md](docs/PAPER_EVALUATION.md), [docs/EVALUATION.md](docs/EVALUATION.md), [docs/EXPERIMENT_INTERFACE.md](docs/EXPERIMENT_INTERFACE.md), [docs/SLURM_EVALUATION.md](docs/SLURM_EVALUATION.md) |
| Imported cache policies | [docs/IMPORTED_POLICIES.md](docs/IMPORTED_POLICIES.md) |
| Additional experiments | [experiments/README.md](experiments/README.md) |

## Layout

```
hisim/                 the simulator
  simulator.py           cache replay + metrics
  policies.py            built-in policies (lru, lru-hisparse, fifo, random, lfu, belady)
  trace.py               Trace load/save
  collect.py             attention hook for trace collection
my_policies/           the other policies (auto-loaded), including CASHS (lecar_shadow.py)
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
