# CASHS: weighted voting over shadow caches

## Reproduce the CASHS results

Run the commands below from the repository root. Follow the
[Quickstart](../README.md#quickstart) to install dependencies and download the
sample traces. Both commands run on the CPU.

### Quick miss-rate benchmark on three traces

To download the paper set and run all 120 traces, follow the
[main README](../README.md#more-experiments).
For a quick sample, this command selects idx0, idx2, and idx7:

```bash
python scripts/bench.py \
    --traces traces/qwen3-4b-thinking-2507_oracle_k2048_100k_idx{0,2,7}.npz \
    --add CASHS CASHS-rank attention-recency LeCar lfu lru-2 s3-fifo arc-prio \
    --out results/cashs_idx0_idx2_idx7.csv
```

Have all three trace files in `traces/` for the three-trace comparison. The
benchmark includes `lru-hisparse` and Bélády automatically and reports miss
rates at 1×, 2×, and 4× K.

### Plot access time and retained metadata

```bash
bash scripts/CASHS_performance_tradeoff.sh
```

The wrapper requires Matplotlib and can run independently of the miss-rate
benchmark. It plots directly from `results/cashs_components_performance.csv`
if the CSV contains complete idx0 measurements at K = 2,048 and 2× K. If the
measurements are missing, or you pass `--rerun`, it calls `run_sim.py` using
the idx0 trace and then generates `results/cashs_components_performance.png`.
See [Performance profiling](PERFORMANCE.md) for the figure and metric details.

## Policy overview

CASHS lets several replacement policies vote on which tokens to evict from the GPU KV cache. Each policy's vote is weighted by how few misses it has had recently. Two variants are registered:

| Policy | Vote | Code |
|---|---|---|
| `CASHS` | approval: each policy votes for the tokens it would evict | [my_policies/cashs.py](../my_policies/cashs.py) |
| `CASHS-rank` | rank-sum: each policy ranks every candidate token | same file |

## The experts

The experts are one default version of each policy family in this repo:

| Expert | Family | Ranking of a token its own copy doesn't hold |
|---|---|---|
| `attention-recency` (α = 0.5, decay 0.99, τ = 50) | decayed attention + recency | exact |
| `LeCar` | learned LRU/LFU mix | per-token data exact; LRU/LFU weights learned in its own copy |
| `lru-hisparse` | LRU, with hits above misses within a step | nearly exact |
| `lfu` | frequency (counts kept after eviction) | exact |
| `lru-2` | LRU-K, K = 2 | exact |
| `s3-fifo` | S3-FIFO | approximate: keeps its old queue position and credit |
| `arc-prio` | ARC | approximate: ranked as if in T2, by last selection |

Bélády is left out. It reads the future, so as an expert it would leak future information into an online policy.

`arc-prio` ([my_policies/arc_prio.py](../my_policies/arc_prio.py)) is the `PriorityCache` version of ARC. CASHS needs every expert to have a side-effect-free `victim_priority`, and the textbook `arc` no longer has one.

## How a step works

![CASHS overview](figures/cashs.png)

At decode step t, for each layer:

1. **The real cache evicts.** Only the real cache holds K/V data. If it lacks room for this step's misses, it must evict n of its *stale* tokens (resident but not selected at step t). Each expert ranks those stale tokens using its own per-token state. Weights from steps before t combine the rankings (see [Voting](#voting)), and the real cache evicts the n winners.
2. **Every shadow copy runs the step.** Each expert keeps a full copy of the cache (2×K slots), used only for bookkeeping and holding no K/V data. It sees the same selections and scores as the real cache, but evicts with its own policy. Its miss rate for the step is m_j(t) = misses / |sel|.
3. **Losses and weights update.** L_j ← 0.99 · L_j + m_j(t), and the weights for step t+1 are

   w_j ∝ exp(−20 · (L_j − min_k L_k)).

   With γ = 0.99, about the last 100 steps count. With η = 20, the leader gets most of the weight, but an expert stays in play if its recent miss rate is close.

Step t's decision uses only losses from steps before t, so CASHS is online.

## Voting

Each expert j sorts the real cache's stale tokens into its eviction order. The normalized rank r_{j,i} ∈ [0, 1) is token i's position in that order divided by the number of candidates; 0 means evict first.

- **CASHS (approval).** Each expert gives its weight w_j to each of its bottom n tokens. The n tokens with the most votes are evicted, and ties are broken by the rank sum below.
- **CASHS-rank (rank-sum).** Evict the n tokens with the lowest Σ_j w_j · r_{j,i}. A token that most experts rank early can be evicted even if no single expert ranks it first. This can produce eviction orders that no single expert would.

![Eviction example](figures/eviction.png)

In this toy example the leader, attention-recency (weight 0.55), would evict a and b. The approval vote follows the leader. The rank-sum evicts c, which five experts put first, and keeps b, which the leader ranks second.

The weights apply to all n evictions of the step. Experts don't evict different tokens: the vote decides one set of n tokens for the real cache.

## Why the shadow copies may differ from the real cache

The copies drift apart: each one evicts its own choices, so after a while its contents differ from the real cache's. This is intended.

- **The weights measure each policy, not the vote.** A copy's misses are what that policy would have scored if it had run alone, so the loss compares the policies fairly. Nothing depends on what CASHS happened to evict.
- **The real cache only needs rankings.** An expert ranks the real cache's candidates from per-token state that comes from the selection stream: last use, counts, attention. For attention-recency, LFU and LRU-2, that state doesn't depend on what the copy holds, so the ranking is exact. LRU is nearly exact.
- **Where rankings are approximate:**
  - ARC and S3-FIFO rank a token their copy has evicted from a default state (see the table above).
  - LeCaR's per-token data is exact. Its choice between LRU and LFU, however, follows weights learned from its own copy's evictions.

## Related variants

All of these are in the same file and use the same machinery with different expert pools:

- `lecar-vote` / `lecar-vote-rank`: four attention-recency settings plus LeCaR, ARC and LRU-2.
- `lecar-vote-1ar` / `lecar-vote-rank-1ar`: the best attention-recency setting plus LeCaR, ARC, LRU-2 and S3-FIFO. Their attention-recency is the tuned `ar-a50-d99-t100` setting, not the default.
- `lecar-all-v3`, `lecar-all-v3-vote`: earlier follow-the-leader and rank-vote pools over attention-recency settings.
