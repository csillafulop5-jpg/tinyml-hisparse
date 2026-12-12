# Full K=2048 departure-return analysis

## Audit and method

All 120 runs completed, 40 prompts per domain. All 172,800 layer/horizon/decile cells passed checks for completeness, count/probability consistency and monotonic return counts across horizons. Trace filenames match the original policy-evaluation cohort; analysis source hashes match locally. All 15 pilot prompts reproduce their prior probabilities and event counts.

A departure is selection at t followed by absence at t+1. Return within h steps means selection during t+2 through t+1+h. All horizons use origins t=0..948, providing complete follow-up. Attention decile is measured within the full selection at t, before filtering departures. Repeated departures count as separate events.

Average probabilities equally across contributing layers within each prompt, then equally across 40 prompts per domain. Zero-event layers are omitted; contributing-layer counts are included in the CSV. Bands are pointwise 95% percentile bootstrap intervals from 10,000 whole-prompt resamples, seed 20261211. The same prompt resample is used across buckets and horizons, including for paired differences. They are not simultaneous intervals or adjusted for multiple comparisons.

![Full departure analysis](departure_reuse.png)

## Highest minus lowest attention decile

| Domain | Horizon | Top return % | Bottom return % | Difference pp (95% CI) | Positive prompts | Pilot difference pp |
|---|---:|---:|---:|---|---:|---:|
| code | 1 | 29.77 | 17.71 | 12.06 [10.96, 13.26] | 40/40 | 10.59 |
| code | 5 | 55.81 | 44.39 | 11.41 [10.27, 12.58] | 40/40 | 8.76 |
| code | 10 | 65.88 | 56.63 | 9.25 [8.06, 10.45] | 39/40 | 6.48 |
| code | 50 | 84.25 | 79.57 | 4.69 [3.87, 5.47] | 39/40 | 3.79 |
| icl | 1 | 24.90 | 16.46 | 8.45 [7.57, 9.47] | 40/40 | 5.92 |
| icl | 5 | 50.20 | 42.07 | 8.12 [6.90, 9.44] | 39/40 | 4.39 |
| icl | 10 | 59.72 | 53.86 | 5.86 [4.62, 7.18] | 38/40 | 2.20 |
| icl | 50 | 79.85 | 77.54 | 2.31 [1.37, 3.25] | 34/40 | 0.15 |
| multidoc | 1 | 27.44 | 17.17 | 10.26 [9.45, 11.15] | 40/40 | 11.39 |
| multidoc | 5 | 50.36 | 42.47 | 7.89 [7.03, 8.77] | 40/40 | 9.23 |
| multidoc | 10 | 59.75 | 54.14 | 5.61 [4.75, 6.48] | 40/40 | 7.05 |
| multidoc | 50 | 79.71 | 77.41 | 2.29 [1.61, 2.98] | 32/40 | 3.82 |

## Limits

These are retrospective associations at equal last-access recency, not causal effects or validation of the precise decay formula. Departure conditioning changes the population relative to unconditional reuse analysis. Residency is not simulated, and candidates absent for longer are not studied. Historical frequency and token age are not controlled. The 15 pilot prompts are included in the full 120, so this is an expansion rather than an independent replication. Bootstrap intervals quantify between-prompt variability under resampling of this cohort; they do not establish representativeness of other models or datasets.

[Per-prompt values](per_prompt.csv) | [Domain averages, intervals and event counts](averages.csv) | [Paired contrasts](paired_comparisons.csv) | [Provenance](provenance.json) | [Vector figure](departure_reuse.pdf)

Reproduce: `python scripts/summarize_departure_full.py`. No simulations are rerun.
