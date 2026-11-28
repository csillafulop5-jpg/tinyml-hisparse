# Domain evaluation report

Miss rates are percentages; lower is better. Each simulation includes 1,000 decode steps and 36 layers. Tables and plots weight prompts equally. Belady is an offline reference.

## Completion audit

Expected prompts are inferred from the union of the three downloaded runs in each domain; this cannot detect traces absent from all three runs. A running manifest describes the downloaded snapshot, not current Slurm state.

| Domain | Experiment | Manifest status | Saved / expected simulations |
|---|---|---|---:|
| code | capacity | complete | 800 / 800 |
| code | k512 | complete | 480 / 480 |
| code | k1024 | complete | 480 / 480 |
| icl | capacity | running | 772 / 800 |
| icl | k512 | complete | 480 / 480 |
| icl | k1024 | complete | 480 / 480 |
| multidoc | capacity | running | 732 / 800 |
| multidoc | k512 | complete | 480 / 480 |
| multidoc | k1024 | complete | 480 / 480 |

Missing combinations: [CSV](missing_simulations.csv).

## Matched comparisons

Within each domain, every table and plot uses only prompts complete for ALL K values, ratios, and policies. This avoids changing the prompt mix between points. Partial-run tables can therefore differ from averages over all available rows.

K=512 and K=1024 truncate the ranked selections of the recorded K=2048 trace. They do not regenerate model outputs. All runs target 100k context. Fixed ratios change absolute cache capacity with K.

### code: 40 matched prompts

| K | Cache ratio | Capacity (tokens/layer) | LRU-HiSparse | Belady | LRU-2 | Attention-recency |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 512 | 25.08% | 25.08% | 25.08% | 25.08% |
| 512 | 2 | 1024 | 11.56% | 7.59% | 11.01% | 10.73% |
| 512 | 4 | 2048 | 6.87% | 4.38% | 6.88% | 6.73% |
| 1024 | 1 | 1024 | 27.18% | 27.18% | 27.18% | 27.18% |
| 1024 | 2 | 2048 | 14.31% | 9.36% | 13.88% | 13.52% |
| 1024 | 4 | 4096 | 8.57% | 5.19% | 8.62% | 8.42% |
| 2048 | 1 | 2048 | 30.85% | 30.85% | 30.85% | 30.85% |
| 2048 | 1.5 | 3072 | 21.22% | 14.69% | 20.49% | 19.86% |
| 2048 | 2 | 4096 | 16.52% | 10.43% | 16.07% | 15.57% |
| 2048 | 3 | 6144 | 11.61% | 6.79% | 11.50% | 11.21% |
| 2048 | 4 | 8192 | 8.95% | 5.10% | 8.99% | 8.76% |

![code average miss rates](code_bars.png)

### icl: 38 matched prompts

| K | Cache ratio | Capacity (tokens/layer) | LRU-HiSparse | Belady | LRU-2 | Attention-recency |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 512 | 25.35% | 25.35% | 25.35% | 25.35% |
| 512 | 2 | 1024 | 12.51% | 8.47% | 11.91% | 11.63% |
| 512 | 4 | 2048 | 7.99% | 5.25% | 7.98% | 7.83% |
| 1024 | 1 | 1024 | 28.71% | 28.71% | 28.71% | 28.71% |
| 1024 | 2 | 2048 | 16.34% | 11.01% | 15.88% | 15.49% |
| 1024 | 4 | 4096 | 10.56% | 6.58% | 10.62% | 10.37% |
| 2048 | 1 | 2048 | 32.94% | 32.94% | 32.94% | 32.94% |
| 2048 | 1.5 | 3072 | 23.81% | 16.89% | 22.99% | 22.30% |
| 2048 | 2 | 4096 | 19.12% | 12.48% | 18.69% | 18.09% |
| 2048 | 3 | 6144 | 14.17% | 8.57% | 14.04% | 13.69% |
| 2048 | 4 | 8192 | 11.37% | 6.63% | 11.39% | 11.11% |

![icl average miss rates](icl_bars.png)

### multidoc: 36 matched prompts

| K | Cache ratio | Capacity (tokens/layer) | LRU-HiSparse | Belady | LRU-2 | Attention-recency |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 512 | 27.20% | 27.20% | 27.20% | 27.20% |
| 512 | 2 | 1024 | 13.78% | 9.33% | 13.24% | 12.81% |
| 512 | 4 | 2048 | 8.75% | 5.75% | 8.76% | 8.54% |
| 1024 | 1 | 1024 | 28.71% | 28.71% | 28.71% | 28.71% |
| 1024 | 2 | 2048 | 15.99% | 10.81% | 15.60% | 15.15% |
| 1024 | 4 | 4096 | 10.35% | 6.49% | 10.44% | 10.16% |
| 2048 | 1 | 2048 | 32.13% | 32.13% | 32.13% | 32.13% |
| 2048 | 1.5 | 3072 | 22.77% | 16.19% | 22.13% | 21.51% |
| 2048 | 2 | 4096 | 18.29% | 11.98% | 17.96% | 17.37% |
| 2048 | 3 | 6144 | 13.60% | 8.26% | 13.55% | 13.18% |
| 2048 | 4 | 8192 | 10.95% | 6.44% | 11.04% | 10.73% |

![multidoc average miss rates](multidoc_bars.png)

## Gap closed relative to LRU-HiSparse

Gap closed = 100 × (LRU-HiSparse mean miss rate − policy mean miss rate) / (LRU-HiSparse mean miss rate − Belady mean miss rate). These are ratios of prompt-averaged miss rates, not averages of per-prompt gap percentages. 0% matches LRU-HiSparse; 100% matches Belady; negative values are worse than LRU-HiSparse. At 1×K the gap is zero, so gap closed is undefined (shown as —).

### Capacity = 1.5×K, K=2048 (3,072 tokens per layer)

| Domain | Prompts | Policy | Mean miss rate | Improvement over LRU-HiSparse (pp) | Gap closed |
|---|---:|---|---:|---:|---:|
| code | 40 | LRU-HiSparse | 21.22% | 0.00 | 0.00% |
| code | 40 | Belady (offline) | 14.69% | 6.53 | 100.00% |
| code | 40 | LRU-2 | 20.49% | 0.74 | 11.26% |
| code | 40 | Attention-recency | 19.86% | 1.36 | 20.87% |
| icl | 38 | LRU-HiSparse | 23.81% | 0.00 | 0.00% |
| icl | 38 | Belady (offline) | 16.89% | 6.92 | 100.00% |
| icl | 38 | LRU-2 | 22.99% | 0.82 | 11.87% |
| icl | 38 | Attention-recency | 22.30% | 1.51 | 21.83% |
| multidoc | 36 | LRU-HiSparse | 22.77% | 0.00 | 0.00% |
| multidoc | 36 | Belady (offline) | 16.19% | 6.58 | 100.00% |
| multidoc | 36 | LRU-2 | 22.13% | 0.63 | 9.62% |
| multidoc | 36 | Attention-recency | 21.51% | 1.26 | 19.17% |

### Gap closed across K and cache ratios

| Domain | K | Cache ratio | LRU-2 gap closed | Attention-recency gap closed |
|---|---:|---:|---:|---:|
| code | 512 | 1 | — | — |
| code | 512 | 2 | 13.82% | 20.88% |
| code | 512 | 4 | -0.28% | 5.48% |
| code | 1024 | 1 | — | — |
| code | 1024 | 2 | 8.80% | 15.91% |
| code | 1024 | 4 | -1.50% | 4.55% |
| code | 2048 | 1 | — | — |
| code | 2048 | 1.5 | 11.26% | 20.87% |
| code | 2048 | 2 | 7.32% | 15.53% |
| code | 2048 | 3 | 2.22% | 8.18% |
| code | 2048 | 4 | -0.99% | 4.97% |
| icl | 512 | 1 | — | — |
| icl | 512 | 2 | 14.75% | 21.66% |
| icl | 512 | 4 | 0.48% | 5.78% |
| icl | 1024 | 1 | — | — |
| icl | 1024 | 2 | 8.62% | 15.86% |
| icl | 1024 | 4 | -1.53% | 4.82% |
| icl | 2048 | 1 | — | — |
| icl | 2048 | 1.5 | 11.87% | 21.83% |
| icl | 2048 | 2 | 6.53% | 15.49% |
| icl | 2048 | 3 | 2.35% | 8.66% |
| icl | 2048 | 4 | -0.31% | 5.52% |
| multidoc | 512 | 1 | — | — |
| multidoc | 512 | 2 | 12.04% | 21.83% |
| multidoc | 512 | 4 | -0.49% | 6.71% |
| multidoc | 1024 | 1 | — | — |
| multidoc | 1024 | 2 | 7.50% | 16.23% |
| multidoc | 1024 | 4 | -2.42% | 4.88% |
| multidoc | 2048 | 1 | — | — |
| multidoc | 2048 | 1.5 | 9.62% | 19.17% |
| multidoc | 2048 | 2 | 5.34% | 14.60% |
| multidoc | 2048 | 3 | 0.94% | 7.92% |
| multidoc | 2048 | 4 | -1.80% | 4.90% |

## Policy benefit versus capacity

Positive values mean fewer misses than LRU-HiSparse. K is fixed at 2048.

![Policy gains](policy_gain.png)

## Change K with absolute cache capacity held fixed

All three K values have a shared capacity of 2048 tokens per layer (ratios 4, 2, and 1). This isolates selection size from cache size in trace replay. At K=2048, capacity equals K and all policies tie. Miss rates use different selection counts as their denominators; this does not measure model quality or end-to-end latency.

![Fixed cache capacity](fixed_capacity.png)

Machine-readable averages: [CSV](averages.csv).
