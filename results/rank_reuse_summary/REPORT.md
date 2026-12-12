# Attention rank and future reuse: K=2048 pilot

All 15 traces completed: five prompts each for code, ICL, and multi-document workloads; 1000 steps and 36 layers per trace. All 21,600 layer/horizon/decile cells pass completeness, probability, and horizon-monotonicity checks. Analysis source hashes match the local script.

Origins are steps 0–949 for every horizon, with future accesses observed through step 999. Reuse excludes the current step. Tokens are sorted by descending current attention score with stable ties, then split into ten approximately equal rank buckets. Each layer probability is averaged equally within a prompt; five prompt means are averaged equally within a domain. Shading shows the minimum–maximum across the five prompt means, not a confidence interval.

![Rank versus reuse](rank_reuse.png)

## Highest versus lowest attention decile

| Domain | Horizon | Highest decile reuse % | Lowest decile reuse % | Difference (pp) |
|---|---:|---:|---:|---:|
| code | 1 | 98.52 | 35.40 | 63.11 |
| code | 5 | 99.15 | 60.56 | 38.59 |
| code | 10 | 99.33 | 69.90 | 29.43 |
| code | 50 | 99.69 | 86.12 | 13.57 |
| icl | 1 | 97.77 | 33.46 | 64.31 |
| icl | 5 | 98.58 | 57.88 | 40.71 |
| icl | 10 | 98.82 | 67.10 | 31.72 |
| icl | 50 | 99.40 | 84.31 | 15.09 |
| multidoc | 1 | 97.73 | 34.73 | 63.00 |
| multidoc | 5 | 98.73 | 59.69 | 39.05 |
| multidoc | 10 | 98.99 | 68.73 | 30.26 |
| multidoc | 50 | 99.52 | 84.93 | 14.60 |

## Interpretation and limits

This is a retrospective, descriptive pilot. The five prompts were selected by filename order before viewing reuse outcomes, not sampled randomly. All compared tokens are selected at the origin step, so their last-access time is equal. An association between rank and future reuse supports rank as an additional predictive signal, but does not establish a causal effect or the optimality of the Attention-Recency decay formula.

Currently selected tokens are protected from eviction. This analysis does not measure reuse after a token leaves the selected set, nor does it directly test replacement decisions among eligible residents. Token age, historical frequency, and other attributes are not controlled. Temporal-overlap curves were not part of this pilot.

[Per-prompt values](per_prompt.csv) · [Domain averages and ranges](averages.csv) · [Provenance](provenance.json) · [Vector figure](rank_reuse.pdf)

Reproduce: `python scripts/summarize_rank_reuse.py`. No trace processing or simulations are rerun.
