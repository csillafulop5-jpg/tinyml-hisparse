# Replacement policies tried so far

**Setup.** All numbers are from Qwen3-4B-Thinking-2507 with oracle Top-K (K = 2048). We use three 100k-token LongBench-v2 prompts (#0 translation, #2 government multi-doc QA, #7 code repo QA), 1,000 decode steps each, all 36 layers. The metric is the mean per-step miss rate, the paper's metric.

**Gap closed** = (`lru-hisparse` − policy) / (`lru-hisparse` − `belady`) at a 2×K cache:
- **0%** means as good as HiSparse's LRU.
- **100%** means as good as the offline optimum.
- **Negative** means worse than LRU.

Per-trace values are listed as #0 / #2 / #7.

At **1×K** every policy gets 33.0%. The cache then holds only the current selection, so a policy has nothing to choose.

## All policies (sorted by gap closed at 2×K)

| Policy | What it does | 2×K | 4×K | Gap closed | Per trace |
|---|---|---|---|---|---|
| `belady` | Offline optimum: evicts the token used furthest in the future | 12.49% | 6.76% | +100% | |
| `arc-damped-2` | ARC; T1 target moves 2% of the cache per step | **18.60%** | **11.25%** | **+8.2%** | 9.6 / 6.4 / 8.4 |
| `arc-damped` | ARC; T1 target moves 1% of the cache per step | 18.61% | 11.27% | +8.0% | 9.4 / 6.1 / 8.2 |
| `arc` | ARC (Megiddo & Modha 2003) as a full `Cache`, batched per step | 18.62% | 11.34% | +7.9% | 9.3 / 6.0 / 8.1 |
| `tier3-bonus` | Recency + self-tuning bonus for streak/recurring tokens | 18.63% | 11.49% | +7.7% | 9.7 / 4.5 / 8.7 |
| `arc-damped-0.5` | ARC; T1 target moves 0.5% of the cache per step | 18.63% | 11.30% | +7.7% | 9.1 / 5.7 / 7.9 |
| `tier3-streaks` | Strict tiers: single-step < first streak < recurring streaks; LRU within a tier | 18.64% | 11.67% | +7.5% | 9.3 / 4.2 / 8.7 |
| `arc` v1 | First ARC, built on `PriorityCache` (one-step lag); replaced by `arc` | 18.69% | 11.31% | +6.8% | 8.1 / 5.1 / 6.9 |
| `lru-2` | LRU-K, K = 2 (Amy) | 18.71% | 11.60% | +6.5% | 7.7 / 3.7 / 7.9 |
| `arc-crp-damped` | `arc-crp` + damped target | 18.89% | 11.46% | +3.8% | 5.8 / 1.5 / 3.8 |
| `arc-crp` | ARC; back-to-back re-selection doesn't promote to T2 | 18.90% | 11.55% | +3.6% | 5.6 / 1.0 / 3.8 |
| `tier3-streaks-aging` | Strict tiers, but stale higher-tier tokens drop a tier | 18.96% | 11.37% | +2.8% | 3.2 / 2.4 / 2.9 |
| `tier3-any` | Strict tiers; "recurring" = any comeback | 19.09% | 11.37% | +0.7% | 0.4 / 1.0 / 0.9 |
| **`lru-hisparse`** | **HiSparse's LRU (within a step, hits rank above new misses)** | **19.14%** | **11.45%** | **0%** | |
| `tier3-any-aging` | `tier3-any` + aging | 19.16% | 11.40% | −0.3% | −0.4 / −0.2 / −0.3 |
| `arc3-any` | 3 lists sharing space by ghost-hit counts; "recurring" = any comeback | 19.28% | 11.50% | −2.0% | −2.1 / −2.3 / −1.5 |
| `arc3r-streaks` | 3 lists sharing space by ghost-hit rate per ghost | 19.28% | 11.55% | −2.1% | −1.2 / −3.0 / −2.2 |
| `lru` | Plain LRU | 19.29% | 11.48% | −2.3% | −2.3 / −2.1 / −2.3 |
| `arc3r-any` | `arc3r`; "recurring" = any comeback | 19.38% | 11.65% | −3.6% | −3.4 / −3.4 / −3.8 |
| `arc3-streaks` | 3 lists sharing space by ghost-hit counts | 19.39% | 11.73% | −3.8% | −2.5 / −5.1 / −4.0 |
| `lru-2-crp` | LRU-2; back-to-back selections count once (Amy) | 19.71% | 11.92% | −8.5% | −5.2 / −13.1 / −7.9 |
| `lru-3-crp` | LRU-3 with CRP (Amy) | 19.88% | 12.25% | −11.0% | −6.7 / −17.3 / −10.0 |
| `lfu` | Least frequently used (counts kept after eviction) | 20.16% | 12.71% | −15.4% | −7.2 / −27.7 / −12.7 |
| `random` | Random eviction | 21.60% | 13.77% | −37.0% | −33.0 / −39.7 / −38.9 |
| `fifo` | First in, first out | 22.69% | 14.27% | −53.3% | −47.6 / −55.2 / −57.8 |

The ranking of the paper's baselines is the same as in the paper: Bélády < LRU < Random < FIFO. The absolute rates are higher because Qwen reuses less than GLM-5.1: the paper has LRU at 13.4% and Bélády at 8.2%.

## What we learned

1. **Recency is by far the strongest signal.** The best online policies close only about 8% of the LRU–Bélády gap, about 0.5 points of miss rate at 2×K. Frequency-only policies (`lfu`, LRU-K with CRP) are clearly worse than LRU.
2. **ARC helps, but mostly as "LRU that evicts brand-new tokens first".**
   - About 82% of hits are tokens also selected at the previous step, so nearly everything reaches T2 ("seen twice") within two steps. T2 holds ~90% of the cache.
   - The T1 target sits near 0 with the textbook update, so ARC evicts T1 (tokens seen once) first.
   - Damping how fast the target moves gives a little more (+8.2%).
3. **Streaks predict reuse.** We measured how often a token comes back within 20 steps after dropping out of the selection:

   | Token was selected for… | Back within 20 steps |
   |---|---|
   | a single step | 21% |
   | its first streak (≥2 consecutive steps) | 47% |
   | streaks before (it has come back) | 66% |

   That's why `arc-crp` (which evicts streaky tokens first) loses, and why the three tiers (`tier3-streaks`) work well at 2×K.
4. **Tiers have to be an adjustment to recency, not a replacement for it.**
   - Strict tiers protect stale tokens forever, so at 4×K they're worse than LRU.
   - Aging fixes 4×K but loses the 2×K gain.
   - Sharing cache space between the lists by ghost hits (`arc3*`) ignores recency across lists and is worse than LRU.
   - The self-tuning bonus (`tier3-bonus`) runs away to strict tiers: per ghost, evicted higher-tier tokens are always the more likely to be needed again.
5. **Gains grow at smaller K.** With `--topk`, ARC closes +10.0% at K = 1024 and +14.3% at K = 512 (vs. +7.9% at K = 2048). See `results/baseline/README.md`.

## Reproduce

```bash
python scripts/bench.py --add arc arc-damped-2 tier3-bonus tier3-streaks lru-2   # ~5 min
```

Raw results: `results/baseline/*.csv` (built-ins, LRU-K, `arc`) and `results/bench_small_20261120_*.csv` (ARC and three-list variants). The `arc` v1 numbers are in the first baseline commit, `babb8c7`.
