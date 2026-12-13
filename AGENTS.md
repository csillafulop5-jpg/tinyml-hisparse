# Agent guide: hisparse-sim

MIT 6.5940 project. Goal: find GPU KV-cache replacement policies for Top-K sparse attention that beat LRU (HiSparse paper, §4.3). Read README.md for the user-facing view; this file covers what an agent needs to work safely.

## Model of the problem
- Trace = per decode step t, per layer l: the K=2048 token ids the selector attends to (`selected[t, l, 0, :]`, sorted by score, -1 padded) and their scores.
- Each layer has an independent GPU cache of `capacity` slots (ratio × K). All of step t's selections must be resident; non-resident ones are misses. Only non-selected residents can be evicted. A policy is a `Cache` (hisim/cache.py) that manages its own contents; the simulator only measures hits (from the contents before the step) and checks the rules after it. Most policies subclass `PriorityCache` (evict the lowest `prio`).
- The token generated at step t (`new_unit`) is produced on the GPU: selecting it at its own step is not a miss. `PriorityCache` writes it into the cache (protected that step).
- At capacity = K the policy is irrelevant (all policies give identical numbers). Policy quality shows at 2×K, the headline setting.
- Metric: mean per-step miss rate (`SimResult.mean_step_miss_rate`). Headline comparison: "gap closed" = (LRU − policy)/(LRU − Bélády) at 2×K, with LRU = `lru-hisparse`.

## Where things are
- `scripts/bench.py`: main entry point. `--suite small` (default: `traces/*_100k_*.npz`, 3 traces), `all` (7 traces) or `long` (the 5,000-step `_s5000_` traces, which `small`/`all` skip); `--add NAME...`, `--all-policies`, `--steps N`, `--traces FILES`, `--policy-file F.py`, `--jobs`, `--topk N` (truncate to the top N per step, exact for oracle traces), `--out PATH`. Always runs `lru-hisparse` and `belady`, ratios 1, 2, 4. Writes `results/bench_*.csv`.
- New policies go in `my_policies/<name>.py` (auto-imported, `_*.py` skipped). Template: `my_policies/_template.py`. Don't edit `hisim/` to add a policy.
- `hisim/cache.py` holds `Cache` and `PriorityCache`. `hisim/policies.py` holds `@register` and the built-ins. `hisim/simulator.py` holds `simulate(trace, policy, capacity)`. `hisim/trace.py` holds `Trace.load(path, with_scores=...)`.
- `scripts/run_sim.py` is the older single-trace CLI. `scripts/summarize.py` reads `run_sim` CSVs.
- `scripts/collect_batch.py` collects traces (GPU). See `docs/TRACE_COLLECTION.md` for the Slurm workflow.

## Rules
- Online policies must use only information up to step t (`sel`, `hit`, `scores`, `new_unit` passed to `access`/`update`, plus their own state). Reading `stream[t+1:]` in `reset` is cheating; only `belady` (`offline = True`) may.
- Score-using policies set `needs_scores = True`. Scores exist only for selected tokens. They are head-averaged attention probabilities (float32) that shrink with context length, so normalize them before mixing across layers or traces.
- Policies must be vectorized numpy. A full run calls `update` 1,000 × 36 times per (trace, ratio); per-element Python loops over 2,048 ids make a full suite take hours. Current speed: ~5 s per policy, ratio and trace.
- Don't commit traces (`*.npz`, ~430 MB each, gitignored). They are shared via a Drive zip (`scripts/pack_traces.sh`).
- Before reporting numbers, use the full 1,000 steps (no `--steps`). Short runs inflate miss rates because of cold start.
- Run `pytest -q` after touching `hisim/` (~80 tests, ~5 s). `tests/test_golden.py` pins exact miss counts of every policy; `python scripts/check_baseline.py` compares full-trace miss rates with `results/baseline/`. Any difference after a refactor is a behaviour change.

## Reference numbers (2×K unless noted; three 100k traces averaged)
- Ours (Qwen3-4B-Thinking-2507, oracle): 1×K 33.0%, LRU 19.1%, Bélády 12.5%, LRU 4×K 11.4%.
- Across 7 traces: `lru` is 2% worse than `lru-hisparse` (gap closed −2%), `lfu` −12%, `random` −38%, `fifo` −55%.
- Paper (GLM-5.1, DSA, 100k): 1×K ~30%, LRU 13.4%, Bélády 8.2%, LRU 4×K 6.7%, Random 16.1%, FIFO 17.2%.
- If a new policy beats Bélády, it's leaking the future (a bug).

## Known context
- The `traces_old/` Qwen3-1.7B 64k/100k traces used YaRN (that model's native context is 32k), which made attention much less reusable (~29% LRU 2×K). Don't use them for policy comparison.
- Trace file names: `_yarn` marks YaRN; no suffix means native RoPE. Older copies on the cluster may still say `_noyarn`, which also means native RoPE.
