# hisparse-sim

A trace-driven simulator for **GPU KV-cache replacement policies in Top-K sparse attention**, following HiSparse ([paper](https://arxiv.org/abs/2608.07009), §4.3).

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

## Current results

Our results are averaged over the three 100k traces. The LRU and Bélády results come from `python scripts/bench.py --suite all --all-policies`, and the LeCaR result comes from `python scripts/bench.py --add LeCar`.

| | 1×K | LRU 2×K | LeCaR 2×K | Bélády 2×K | LRU 4×K | LRU removes | Bélády removes |
|---|---|---|---|---|---|---|---|
| **Ours** (Qwen3-4B, oracle Top-K) | 33.0% | 19.1% | 18.67% | 12.5% | 11.4% | 42% | 62% |
| **Paper** (GLM-5.1, DSA) | ~30% | 13.4% | — | 8.2% | 6.7% | 55% | 73% |

At 2×K, LeCaR beat `lru-hisparse` on all three 100k traces, lowering the average miss rate by 0.47 percentage points and closing 7.1% of the gap to Bélády.

- The ordering matches the paper on every trace: Bélády < LRU < Random < FIFO.
- Qwen's selections are less reusable than GLM-5.1's, so absolute rates are higher.
- Across the 7 traces, `lru-hisparse` is only slightly better than plain `lru`, and `lfu` is worse than LRU (gap closed −12%).
- Best online policy so far (three 100k traces, 2×K): `arc` 18.62% vs. `lru-hisparse` 19.14% (gap closed +7.9%). ARC variants, three-list policies and a write-up of what we learned are on the `arc-all` branch (`results/POLICY_SUMMARY.md`).
- The miss rate rises with context length: LRU 2×K goes from 10.9% at 16k to 22.6% at 128k.

## Traces

There are 7 traces, all Qwen3-4B-Thinking-2507 with native 256k RoPE (no YaRN):
- oracle Top-K (exact attention, one selection shared by all heads in a layer, like DSA)
- K = 2048, 1,000 decode steps, scores included
- about 430 MB each; the file prefix is `qwen3-4b-thinking-2507_oracle_k2048_`

| File suffix | Prompt (LongBench-v2) |
|---|---|
| `100k_idx0` | #0, translation (in-context learning) |
| `100k_idx2` | #2, government multi-document QA |
| `100k_idx7` | #7, code-repository QA |
| `16k_idx0` `32k_idx0` `64k_idx0` `128k_idx0` | #0 truncated to other lengths |

Traces are not in git. Share them with `bash scripts/pack_traces.sh`, which writes `hisparse_traces.zip` (pass e.g. `100k` to include only matching traces). File names contain `_yarn` only if YaRN was used. `traces_old/` is local and holds earlier Qwen3-1.7B traces; its 64k and 100k traces used YaRN, which inflated their miss rates.

Each `.npz` file contains:
- `selected`: int32 `[T, L, 1, K]`
- `scores`: float32, same shape
- `meta`: JSON with `prompt_len`, model, args, etc.

Step t is the token at position `prompt_len + t`. Load one with `hisim.Trace.load(path)`.

## Collecting new traces (GPU needed)

Only needed for new models, prompts or selectors. Follow [docs/ENGAGING.md](docs/ENGAGING.md) on the MIT Engaging cluster: copy-paste commands, about 15 min per trace on an L40S. The core command:

```bash
python scripts/collect_traces.py --model Qwen/Qwen3-4B-Thinking-2507 --longbench-v2 --index 0 \
    --target-len 100000 --steps 1000 --method oracle --k 2048 --record-scores --out traces/NAME.npz
```

### LongBench-v2 trace collections

The batch runner uses the [frozen prompt order](docs/longbench_100k_order.tsv).
Both collections targeted 100,000 input tokens and ran 1,000 decode steps.
Count and offset are applied per domain.

| Collection | Arguments to `scripts/collect_batch.py` |
|---|---|
| K=2048 archives | `--domains icl code multidoc --count 40 --offset 0 --k 2048 --steps 1000` |
| K sweep | `--domains icl code --count 30 --offset 0 --k 512 1024 4096 --steps 1000` |

The local K=2048 archives match the manifest. The K sweep row records the
reported collection settings with the default offset. Its original files
still need to be checked against the manifest.

Append `--dry-run` to preview the trace plan without a GPU. The
[batch collection guide](docs/ENGAGING.md#collect-the-longbench-100k-cohorts)
includes Slurm and direct Python commands.

Other options:
- `--method quest --page-size 16`: page-level Quest instead of oracle (then use `--layers 2-35`, since Quest keeps layers 0–1 dense).
- `--per-kv-head`: one cache per KV head.
- `--apply-sparse`: generate with sparse attention (default: dense, only logging the selection).
- `--yarn 4`: needed only for models with a native 32k context, such as Qwen3-1.7B.

## Layout

```
scripts/bench.py      one-command benchmark          my_policies/      your policies (auto-loaded)
hisim/policies.py     built-in policies              hisim/simulator.py cache replay + metrics
hisim/trace.py        Trace load/save                hisim/collect.py   attention hook for collection
scripts/collect_traces.py, run_sim.py (single-trace CLI), summarize.py, pack_traces.sh, engaging_*.sh
docs/ENGAGING.md      cluster guide                  tests/            pytest (15 tests, ~5 s)
```
