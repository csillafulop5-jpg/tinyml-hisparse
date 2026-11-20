# ARC and three-list policies

**Setup.** All numbers are from Qwen3-4B-Thinking-2507 with oracle Top-K (K = 2048). We use three 100k-token LongBench-v2 prompts (#0 translation, #2 government multi-doc QA, #7 code repo QA), 1,000 decode steps each, all 36 layers. The metric is the mean per-step miss rate, the paper's metric.

**Gap closed** = (`lru-hisparse` − policy) / (`lru-hisparse` − `belady`) at a 2×K cache:
- **0%** means as good as HiSparse's LRU.
- **100%** means as good as the offline optimum.
- **Negative** means worse than LRU.

Per-trace values are listed as #0 / #2 / #7.

## Results (sorted by gap closed at 2×K)

| Policy | What it does | 2×K | 4×K | Gap closed | Per trace |
|---|---|---|---|---|---|
| *`belady`* | *Reference: offline optimum* | *12.49%* | *6.76%* | *+100%* | |
| `arc-damped` | ARC; the T1 target moves by 1% of the cache per step instead of jumping with every ghost hit | **18.61%** | **11.27%** | **+8.0%** | 9.4 / 6.1 / 8.2 |
| `arc` | Textbook ARC (Megiddo & Modha 2003): seen-once (T1) vs. seen-twice (T2) lists, with ghost lists adapting T1's share | 18.62% | 11.34% | +7.9% | 9.3 / 6.0 / 8.1 |
| `tier3-bonus` | LRU order plus a self-tuning recency bonus for streak/recurring tokens (formula below) | 18.63% | 11.49% | +7.7% | 9.7 / 4.5 / 8.7 |
| `tier3-streaks` | Strict order: evict single-step tokens, then first-streak tokens, then recurring ones; LRU within a group | 18.64% | 11.67% | +7.5% | 9.3 / 4.2 / 8.7 |
| `arc-crp-damped` | `arc-crp` + the damped target | 18.89% | 11.46% | +3.8% | 5.8 / 1.5 / 3.8 |
| `arc-crp` | ARC where being selected again at the very next step doesn't count as "seen twice"; only coming back after a gap does | 18.90% | 11.55% | +3.6% | 5.6 / 1.0 / 3.8 |
| `tier3-streaks-aging` | Strict order, but a token older than the oldest token of the group below drops to that group | 18.96% | 11.37% | +2.8% | 3.2 / 2.4 / 2.9 |
| *`lru-hisparse`* | *Reference: HiSparse's LRU* | *19.14%* | *11.45%* | *0%* | |
| `arc3r-streaks` | The three groups as lists sharing the cache by ghost-hit rate per ghost | 19.28% | 11.55% | −2.1% | −1.2 / −3.0 / −2.2 |
| `arc3-streaks` | The three groups as lists sharing the cache by ghost-hit counts | 19.39% | 11.73% | −3.8% | −2.5 / −5.1 / −4.0 |

The three groups (`tier3-*`, `arc3*`) classify each token by its selection history:

| Group | Meaning |
|---|---|
| **T1** (single) | Never had a streak (selected in ≥2 consecutive steps) |
| **S** (streak) | Exactly one streak |
| **T3** (recurring) | Two or more streaks |

### `tier3-bonus` formula

Evict the tokens with the lowest

```
priority(u) = last_use(u) + bonus × tier(u)          tier: T1 = 0, S = 1, T3 = 2
```

So an S token ranks as if it had been used `bonus` steps more recently than it was, and a T3 token `2 × bonus` steps. `bonus = 0` is plain LRU, and a very large bonus gives the strict tiers (`tier3-streaks`).

`bonus` starts at 0 and is updated after every step from ghosts (each evicted token is remembered with its group at eviction; the last c evictions are kept, c = cache size):

```
h_lo, h_hi = this step's ghost hits from T1 / from S + T3
n_lo, n_hi = number of T1 / S + T3 ghosts
r_lo = h_lo / n_lo,  r_hi = h_hi / n_hi                 (ghost-hit rate per ghost)
if r_hi > r_lo:  bonus ← bonus + h_hi                  (higher groups were evicted too early)
if r_lo > r_hi:  bonus ← max(0, bonus − h_lo)          (T1 tokens were evicted too early)
```

In practice the bonus grows to ~62,000 steps at 2×K and ~24,000 at 4×K, far longer than the trace, so it behaves almost like strict tiers. Per ghost, evicted higher-group tokens are always the more likely to be needed again, so the update never lowers it.

## What we learned

1. **Recency is by far the strongest signal.** The best policies close only about 8% of the LRU–Bélády gap (about 0.5 points of miss rate at 2×K).
2. **ARC helps mostly as "LRU that evicts brand-new tokens first".**
   - About 82% of hits are tokens also selected at the previous step, so nearly everything reaches T2 within two steps. T2 holds ~90% of the cache.
   - With the textbook update, the T1 target sits near 0, so T1 is evicted first.
   - Damping the target gives a little more.
3. **Streaks predict reuse.** We measured how often a token comes back within 20 steps after dropping out of the selection:

   | Token was selected for… | Back within 20 steps |
   |---|---|
   | a single step | 21% |
   | its first streak | 47% |
   | streaks before (it has come back) | 66% |

   That's why `arc-crp`, which evicts streaky tokens first, loses, and why the group order (`tier3-streaks`) works at 2×K.
4. **The groups only help as an adjustment to recency.**
   - Strict tiers protect stale tokens forever and lose to LRU at 4×K.
   - Aging fixes 4×K but loses the 2×K gain.
   - Sharing the cache between the lists by ghost hits (`arc3*`) ignores recency across lists and is worse than LRU.
   - `tier3-bonus` runs away to strict tiers (see above).
5. **ARC's gains grow at smaller K.** With `--topk`, ARC closes +10.0% at K = 1024 and +14.3% at K = 512 (vs. +7.9% at K = 2048). See `results/baseline/README.md`.

## Reproduce

```bash
python scripts/bench.py --add arc arc-damped arc-crp arc-crp-damped tier3-streaks \
    tier3-streaks-aging arc3-streaks arc3r-streaks tier3-bonus          # ~10 min
```

Raw results: `results/bench_small_20261120_*.csv`.
