# Return after leaving the selected set: K=2048 pilot

All 15 traces completed, with five prompts per domain, 1000 steps and 36 layers. All 21,600 layer/horizon/decile cells pass coverage and horizon-monotonicity checks.

An event is a token selected at step t but absent at t+1. Return within h steps means selection at least once from t+2 through t+1+h. Origins t=0..948 give all horizons a complete future window. Rank is measured among the full selected set at t, before filtering to departing tokens. Repeated departures by a token count as separate events.

Layer probabilities are averaged equally within each prompt (excluding layers with zero events for that bucket), then five prompt means are averaged equally per domain. Shading shows the range of prompt means, not a confidence interval. Event counts and contributing layers are saved in the CSVs.

![Return after departure](departure_reuse.png)

## Highest versus lowest last-access attention decile

| Domain | Horizon after departure | Highest decile return % | Lowest decile return % | Difference (pp) |
|---|---:|---:|---:|---:|
| code | 1 | 28.02 | 17.44 | 10.59 |
| code | 5 | 52.13 | 43.38 | 8.76 |
| code | 10 | 61.96 | 55.48 | 6.48 |
| code | 50 | 82.66 | 78.87 | 3.79 |
| icl | 1 | 21.84 | 15.92 | 5.92 |
| icl | 5 | 45.29 | 40.90 | 4.39 |
| icl | 10 | 54.97 | 52.76 | 2.20 |
| icl | 50 | 77.06 | 76.90 | 0.15 |
| multidoc | 1 | 28.59 | 17.20 | 11.39 |
| multidoc | 5 | 51.66 | 42.43 | 9.23 |
| multidoc | 10 | 61.21 | 54.16 | 7.05 |
| multidoc | 50 | 81.18 | 77.36 | 3.82 |

## Findings

The highest versus lowest decile has a 10.59 pp next-step return advantage in code, 5.92 pp in ICL, and 11.39 pp in multi-doc. However, the relationship is not strictly monotonic: middle deciles often exceed the highest decile at longer horizons. At 50 steps, the top-versus-bottom advantage is 3.79 pp, 0.15 pp, and 3.82 pp respectively. This supports a short-term association beyond equal last-access recency, not a universal ordering of eviction value by last attention rank.

All 36 layers contribute for every prompt and bucket. The highest decile contains 519,668 code, 780,221 ICL, and 795,460 multi-doc departure events; the smallest individual prompt-layer count is 69. These repeated events do not replace the five prompts per domain as the replication unit.

## Event counts

| Domain | Decile | Departure events across five prompts | Minimum events in a prompt-layer |
|---|---:|---:|---:|
| code | 1 | 519668 | 123 |
| code | 2 | 1643140 | 1292 |
| code | 3 | 3324033 | 3845 |
| code | 4 | 5597710 | 9463 |
| code | 5 | 8312059 | 19445 |
| code | 6 | 11408369 | 34800 |
| code | 7 | 14537535 | 50809 |
| code | 8 | 17550499 | 71161 |
| code | 9 | 20273126 | 92023 |
| code | 10 | 22511643 | 109711 |
| icl | 1 | 780221 | 95 |
| icl | 2 | 2660188 | 2301 |
| icl | 3 | 5065485 | 7596 |
| icl | 4 | 7836987 | 13932 |
| icl | 5 | 10730727 | 21849 |
| icl | 6 | 13737047 | 33297 |
| icl | 7 | 16525986 | 48571 |
| icl | 8 | 19074357 | 67273 |
| icl | 9 | 21346762 | 87709 |
| icl | 10 | 23187708 | 108023 |
| multidoc | 1 | 795460 | 69 |
| multidoc | 2 | 2265409 | 325 |
| multidoc | 3 | 4129462 | 1513 |
| multidoc | 4 | 6423633 | 5612 |
| multidoc | 5 | 9046235 | 13597 |
| multidoc | 6 | 12015705 | 27144 |
| multidoc | 7 | 15027147 | 44939 |
| multidoc | 8 | 17935639 | 66556 |
| multidoc | 9 | 20577795 | 87591 |
| multidoc | 10 | 22747162 | 108005 |

## Interpretation limits

This is a retrospective pilot of five filename-selected prompts per domain, not a random sample. All departing tokens have the same last-access recency at departure. Rank?return associations can support a signal beyond last-access recency, but do not control for historical frequency, token age, or other attributes. Conditioning on departure selects a different population from the first pilot; the two probability curves should not be compared as if their denominators matched.

Departing tokens are candidates for future eviction only if resident; this analysis does not simulate residency. It does not establish the optimality of the decay formula or cover candidates absent for longer. Event counts are correlated repeated observations, not independent sample sizes. No significance claim is made.

[Per-prompt values and counts](per_prompt.csv) ? [Domain averages and counts](averages.csv) ? [Provenance](provenance.json) ? [Vector figure](departure_reuse.pdf)

Reproduce: `python scripts/summarize_departure_reuse.py`. No simulations are rerun.
