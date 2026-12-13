# CASHS Hits Different

TODOs:
1. update readme -- make sure has clearly
    - how to collect traces
    - how to run experiments on traces
    - how to run cashs stuff (if differs from general experiemnts)
    - put extra documentation in docs/
    - clear layout of repo description
2. Clean repo:
    - remove stale results, files, draft code. etc; Also check code for extra stuff tht was never used / ran on
3. Add paper and potentially a link to traces (google drive?)

A trace-driven simulator for **GPU KV-cache replacement policies in Top-K sparse attention**, following HiSparse ([paper](https://arxiv.org/abs/2608.07009), §4.3).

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
