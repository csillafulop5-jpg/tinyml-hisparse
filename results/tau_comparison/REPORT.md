# Attention-Recency: tau50 versus tau100

All 390 trace runs are complete: 40 prompts per domain at K=2048, 30 per domain at each other K. Each uses all 1000 steps, 36 layers, both tau settings, and five capacity ratios (3900 policy/ratio simulations).

Alpha=0.5 and attention decay=0.99 are fixed. Named policy implementations fix tau explicitly, overriding the shared RECENCY_TAU environment value. Policy source hashes match the local implementation.

Each prompt is averaged across layers; domain means average prompts equally. Cross-domain means weight domains equally (equal prompt counts). Positive reduction means tau100 is better. Tau50 reruns are compared with earlier results below; the paired tau comparison uses only the new runs. Tau100 never beats the offline baseline; both configurations tie at 1xK.

These are descriptive paired comparisons, not significance tests. K=2048 uses the original full 40-prompt cohort, not the 30-prompt subset used in the matched-K report. Existing reports remain labeled tau50.

![Tau benefit](tau_benefit.png)

## Original K=2048 domain sweep

| Domain | Capacity/K | tau50 miss % | tau100 miss % | Reduction (pp) | tau100 wins / prompts |
|---|---:|---:|---:|---:|---:|
| code | 1 | 30.8465 | 30.8465 | 0.0000 | 0/40 |
| code | 1.5 | 19.8601 | 19.9809 | -0.1208 | 3/40 |
| code | 2 | 15.5713 | 15.3595 | 0.2118 | 40/40 |
| code | 3 | 11.2133 | 11.0486 | 0.1647 | 40/40 |
| code | 4 | 8.7592 | 8.6777 | 0.0816 | 40/40 |
| icl | 1 | 32.8689 | 32.8689 | 0.0000 | 0/40 |
| icl | 1.5 | 22.2290 | 22.3271 | -0.0981 | 4/40 |
| icl | 2 | 18.0364 | 17.7966 | 0.2397 | 40/40 |
| icl | 3 | 13.6454 | 13.4371 | 0.2083 | 40/40 |
| icl | 4 | 11.0689 | 10.9500 | 0.1189 | 40/40 |
| multidoc | 1 | 32.3178 | 32.3178 | 0.0000 | 0/40 |
| multidoc | 1.5 | 21.6869 | 21.8493 | -0.1624 | 3/40 |
| multidoc | 2 | 17.5166 | 17.3530 | 0.1635 | 40/40 |
| multidoc | 3 | 13.2891 | 13.1136 | 0.1755 | 40/40 |
| multidoc | 4 | 10.8289 | 10.7308 | 0.0980 | 40/40 |
| all | 1 | 32.0111 | 32.0111 | 0.0000 | 0/120 |
| all | 1.5 | 21.2586 | 21.3858 | -0.1271 | 10/120 |
| all | 2 | 17.0414 | 16.8364 | 0.2050 | 120/120 |
| all | 3 | 12.7159 | 12.5331 | 0.1829 | 120/120 |
| all | 4 | 10.2190 | 10.1195 | 0.0995 | 120/120 |

Maximum absolute tau50 difference from prior results: 0.0000054253 pp. The cause of any nonzero discrepancy has not been established.

## Cross-domain comparison at every K

| K | Capacity/K | tau50 miss % | tau100 miss % | Reduction (pp) |
|---:|---:|---:|---:|---:|
| 512 | 1 | 25.9523 | 25.9523 | 0.0000 |
| 512 | 1.5 | 15.0213 | 15.0433 | -0.0220 |
| 512 | 2 | 11.7170 | 11.5440 | 0.1729 |
| 512 | 3 | 9.0352 | 8.9227 | 0.1125 |
| 512 | 4 | 7.7058 | 7.6473 | 0.0584 |
| 1024 | 1 | 28.1734 | 28.1734 | 0.0000 |
| 1024 | 1.5 | 17.9745 | 17.9604 | 0.0141 |
| 1024 | 2 | 14.7335 | 14.5488 | 0.1847 |
| 1024 | 3 | 11.5227 | 11.3913 | 0.1314 |
| 1024 | 4 | 9.6956 | 9.6225 | 0.0731 |
| 2048 | 1 | 32.0111 | 32.0111 | 0.0000 |
| 2048 | 1.5 | 21.2586 | 21.3858 | -0.1271 |
| 2048 | 2 | 17.0414 | 16.8364 | 0.2050 |
| 2048 | 3 | 12.7159 | 12.5331 | 0.1829 |
| 2048 | 4 | 10.2190 | 10.1195 | 0.0995 |
| 4096 | 1 | 32.9248 | 32.9248 | 0.0000 |
| 4096 | 1.5 | 21.1976 | 21.4347 | -0.2372 |
| 4096 | 2 | 16.1388 | 15.9944 | 0.1443 |
| 4096 | 3 | 11.1067 | 10.9173 | 0.1895 |
| 4096 | 4 | 8.2809 | 8.1881 | 0.0928 |

[All domain averages](averages.csv) · [Paired prompt results](per_trace.csv) · [Coverage](coverage.csv) · [Source provenance](provenance.json) · [Vector figure](tau_benefit.pdf)

Reproduce: `python scripts/summarize_tau.py`. No simulations are rerun.
