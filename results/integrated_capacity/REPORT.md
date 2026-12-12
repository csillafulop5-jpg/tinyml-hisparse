# Integrated policy capacity comparison

K=2048; target context 100k; 1,000 decode steps; 36 layers; seed 0. Each domain uses all 40 prompts across all eight policies and five cache ratios. Means weight prompts equally.

The two reruns and all 120 array tasks are complete. Earlier partial results are retained only where consistent: repeated per-trace results agree within 1e-10 percentage points. No policies beat Belady, and all policies tie at 1×K.

Gap closed = 100 × (LRU-HiSparse mean − policy mean) / (LRU-HiSparse mean − Belady mean). These are ratios of averaged miss rates, not averages of per-prompt ratios. At 1×K the denominator is zero, so gap closed is undefined. Negative values mean worse than LRU-HiSparse.

These are batched trace-replay implementations, not model-quality or latency measurements. LeCaR uses one random seed; no claim about variability across seeds is made.

## Cross-domain summary

This table averages the three domain means, so each domain has equal weight.

| Cache ratio | Best online policy | Mean improvement over LRU-HiSparse (pp) | Mean gap closed |
|---:|---|---:|---:|
| 1.5 | Attention-recency | 1.38 | 20.58% |
| 2 | Attention-recency | 0.97 | 15.19% |
| 3 | Attention-recency | 0.44 | 8.26% |
| 4 | S3-FIFO | 0.43 | 9.73% |

### Cross-domain mean miss rates

| Cache ratio | LRU-HiSparse | Belady (offline) | LFU | LRU-2 | ARC | S3-FIFO | LeCaR | Attention-recency |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.01% | 32.01% | 32.01% | 32.01% | 32.01% | 32.01% | 32.01% | 32.01% |
| 1.5 | 22.64% | 15.95% | 23.09% | 21.91% | 21.97% | 21.71% | 22.25% | 21.26% |
| 2 | 18.01% | 11.65% | 19.22% | 17.61% | 17.54% | 17.40% | 17.60% | 17.04% |
| 3 | 13.15% | 7.89% | 14.62% | 13.06% | 12.90% | 12.72% | 12.77% | 12.72% |
| 4 | 10.45% | 6.06% | 11.75% | 10.49% | 10.28% | 10.02% | 10.10% | 10.22% |

### Cross-domain policy benefit and gap closed

| Cache ratio | Policy | Mean miss rate | Improvement over LRU-HiSparse (pp) | Mean gap closed |
|---:|---|---:|---:|---:|
| 1 | LRU-HiSparse | 32.01% | 0.00 | — |
| 1 | Belady (offline) | 32.01% | 0.00 | — |
| 1 | LFU | 32.01% | 0.00 | — |
| 1 | LRU-2 | 32.01% | 0.00 | — |
| 1 | ARC | 32.01% | 0.00 | — |
| 1 | S3-FIFO | 32.01% | 0.00 | — |
| 1 | LeCaR | 32.01% | 0.00 | — |
| 1 | Attention-recency | 32.01% | 0.00 | — |
| 1.5 | LRU-HiSparse | 22.64% | 0.00 | 0.00% |
| 1.5 | Belady (offline) | 15.95% | 6.69 | 100.00% |
| 1.5 | LFU | 23.09% | -0.45 | -6.78% |
| 1.5 | LRU-2 | 21.91% | 0.73 | 10.87% |
| 1.5 | ARC | 21.97% | 0.66 | 9.89% |
| 1.5 | S3-FIFO | 21.71% | 0.93 | 13.88% |
| 1.5 | LeCaR | 22.25% | 0.38 | 5.71% |
| 1.5 | Attention-recency | 21.26% | 1.38 | 20.58% |
| 2 | LRU-HiSparse | 18.01% | 0.00 | 0.00% |
| 2 | Belady (offline) | 11.65% | 6.36 | 100.00% |
| 2 | LFU | 19.22% | -1.22 | -19.20% |
| 2 | LRU-2 | 17.61% | 0.40 | 6.28% |
| 2 | ARC | 17.54% | 0.47 | 7.36% |
| 2 | S3-FIFO | 17.40% | 0.61 | 9.61% |
| 2 | LeCaR | 17.60% | 0.41 | 6.38% |
| 2 | Attention-recency | 17.04% | 0.97 | 15.19% |
| 3 | LRU-HiSparse | 13.15% | 0.00 | 0.00% |
| 3 | Belady (offline) | 7.89% | 5.26 | 100.00% |
| 3 | LFU | 14.62% | -1.47 | -27.95% |
| 3 | LRU-2 | 13.06% | 0.09 | 1.80% |
| 3 | ARC | 12.90% | 0.25 | 4.80% |
| 3 | S3-FIFO | 12.72% | 0.43 | 8.12% |
| 3 | LeCaR | 12.77% | 0.39 | 7.34% |
| 3 | Attention-recency | 12.72% | 0.44 | 8.26% |
| 4 | LRU-HiSparse | 10.45% | 0.00 | 0.00% |
| 4 | Belady (offline) | 6.06% | 4.38 | 100.00% |
| 4 | LFU | 11.75% | -1.30 | -29.82% |
| 4 | LRU-2 | 10.49% | -0.04 | -0.93% |
| 4 | ARC | 10.28% | 0.16 | 3.70% |
| 4 | S3-FIFO | 10.02% | 0.43 | 9.73% |
| 4 | LeCaR | 10.10% | 0.34 | 7.81% |
| 4 | Attention-recency | 10.22% | 0.23 | 5.15% |

## Policy benefit versus cache capacity

![Policy benefit versus cache capacity](improvement_pp.png)

## Gap closed versus cache capacity

![Gap closed versus cache capacity](gap_closed_pct.png)

## Average miss rate versus cache capacity

![Average miss rate versus cache capacity](miss_rate_pct.png)

## code: mean miss rates (%)

| Cache ratio | LRU-HiSparse | Belady (offline) | LFU | LRU-2 | ARC | S3-FIFO | LeCaR | Attention-recency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30.85 | 30.85 | 30.85 | 30.85 | 30.85 | 30.85 | 30.85 | 30.85 |
| 1.5 | 21.22 | 14.69 | 21.68 | 20.49 | 20.59 | 20.29 | 20.85 | 19.86 |
| 2 | 16.52 | 10.43 | 17.68 | 16.07 | 16.06 | 15.88 | 16.10 | 15.57 |
| 3 | 11.61 | 6.79 | 12.98 | 11.50 | 11.39 | 11.19 | 11.23 | 11.21 |
| 4 | 8.95 | 5.10 | 10.12 | 8.99 | 8.84 | 8.56 | 8.64 | 8.76 |

### code: policy benefit and gap closed

| Ratio | Policy | Improvement (pp) | Gap closed | Wins vs LRU-HiSparse |
|---:|---|---:|---:|---:|
| 1 | LFU | 0.00 | — | 0/40 |
| 1 | LRU-2 | 0.00 | — | 0/40 |
| 1 | ARC | 0.00 | — | 0/40 |
| 1 | S3-FIFO | 0.00 | — | 0/40 |
| 1 | LeCaR | 0.00 | — | 0/40 |
| 1 | Attention-recency | 0.00 | — | 0/40 |
| 1.5 | LFU | -0.45 | -6.96% | 0/40 |
| 1.5 | LRU-2 | 0.74 | 11.26% | 40/40 |
| 1.5 | ARC | 0.63 | 9.67% | 40/40 |
| 1.5 | S3-FIFO | 0.93 | 14.30% | 40/40 |
| 1.5 | LeCaR | 0.38 | 5.76% | 40/40 |
| 1.5 | Attention-recency | 1.36 | 20.87% | 40/40 |
| 2 | LFU | -1.16 | -19.10% | 0/40 |
| 2 | LRU-2 | 0.45 | 7.32% | 40/40 |
| 2 | ARC | 0.46 | 7.58% | 40/40 |
| 2 | S3-FIFO | 0.63 | 10.39% | 40/40 |
| 2 | LeCaR | 0.42 | 6.87% | 40/40 |
| 2 | Attention-recency | 0.95 | 15.53% | 40/40 |
| 3 | LFU | -1.37 | -28.54% | 0/40 |
| 3 | LRU-2 | 0.11 | 2.22% | 28/40 |
| 3 | ARC | 0.22 | 4.56% | 40/40 |
| 3 | S3-FIFO | 0.42 | 8.63% | 40/40 |
| 3 | LeCaR | 0.37 | 7.75% | 40/40 |
| 3 | Attention-recency | 0.39 | 8.18% | 40/40 |
| 4 | LFU | -1.17 | -30.45% | 1/40 |
| 4 | LRU-2 | -0.04 | -0.99% | 19/40 |
| 4 | ARC | 0.12 | 2.99% | 36/40 |
| 4 | S3-FIFO | 0.39 | 10.06% | 39/40 |
| 4 | LeCaR | 0.31 | 8.15% | 40/40 |
| 4 | Attention-recency | 0.19 | 4.97% | 40/40 |

## icl: mean miss rates (%)

| Cache ratio | LRU-HiSparse | Belady (offline) | LFU | LRU-2 | ARC | S3-FIFO | LeCaR | Attention-recency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.87 | 32.87 | 32.87 | 32.87 | 32.87 | 32.87 | 32.87 | 32.87 |
| 1.5 | 23.74 | 16.83 | 23.99 | 22.92 | 23.01 | 22.69 | 23.27 | 22.23 |
| 2 | 19.06 | 12.44 | 20.10 | 18.64 | 18.56 | 18.38 | 18.60 | 18.04 |
| 3 | 14.13 | 8.54 | 15.42 | 13.99 | 13.84 | 13.67 | 13.70 | 13.65 |
| 4 | 11.33 | 6.60 | 12.48 | 11.33 | 11.12 | 10.86 | 10.94 | 11.07 |

### icl: policy benefit and gap closed

| Ratio | Policy | Improvement (pp) | Gap closed | Wins vs LRU-HiSparse |
|---:|---|---:|---:|---:|
| 1 | LFU | 0.00 | — | 0/40 |
| 1 | LRU-2 | 0.00 | — | 0/40 |
| 1 | ARC | 0.00 | — | 0/40 |
| 1 | S3-FIFO | 0.00 | — | 0/40 |
| 1 | LeCaR | 0.00 | — | 0/40 |
| 1 | Attention-recency | 0.00 | — | 0/40 |
| 1.5 | LFU | -0.24 | -3.54% | 12/40 |
| 1.5 | LRU-2 | 0.82 | 11.84% | 40/40 |
| 1.5 | ARC | 0.73 | 10.60% | 40/40 |
| 1.5 | S3-FIFO | 1.05 | 15.19% | 40/40 |
| 1.5 | LeCaR | 0.47 | 6.81% | 40/40 |
| 1.5 | Attention-recency | 1.51 | 21.90% | 40/40 |
| 2 | LFU | -1.04 | -15.66% | 1/40 |
| 2 | LRU-2 | 0.43 | 6.43% | 40/40 |
| 2 | ARC | 0.51 | 7.65% | 40/40 |
| 2 | S3-FIFO | 0.68 | 10.30% | 40/40 |
| 2 | LeCaR | 0.46 | 6.99% | 40/40 |
| 2 | Attention-recency | 1.03 | 15.50% | 40/40 |
| 3 | LFU | -1.29 | -23.07% | 1/40 |
| 3 | LRU-2 | 0.14 | 2.56% | 25/40 |
| 3 | ARC | 0.30 | 5.28% | 40/40 |
| 3 | S3-FIFO | 0.47 | 8.31% | 40/40 |
| 3 | LeCaR | 0.43 | 7.75% | 40/40 |
| 3 | Attention-recency | 0.49 | 8.67% | 40/40 |
| 4 | LFU | -1.15 | -24.22% | 0/40 |
| 4 | LRU-2 | -0.00 | -0.03% | 18/40 |
| 4 | ARC | 0.21 | 4.46% | 39/40 |
| 4 | S3-FIFO | 0.47 | 9.84% | 39/40 |
| 4 | LeCaR | 0.39 | 8.31% | 40/40 |
| 4 | Attention-recency | 0.26 | 5.53% | 40/40 |

## multidoc: mean miss rates (%)

| Cache ratio | LRU-HiSparse | Belady (offline) | LFU | LRU-2 | ARC | S3-FIFO | LeCaR | Attention-recency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.32 | 32.32 | 32.32 | 32.32 | 32.32 | 32.32 | 32.32 | 32.32 |
| 1.5 | 22.94 | 16.32 | 23.59 | 22.31 | 22.32 | 22.14 | 22.64 | 21.69 |
| 2 | 18.44 | 12.08 | 19.89 | 18.12 | 18.00 | 17.92 | 18.10 | 17.52 |
| 3 | 13.72 | 8.33 | 15.45 | 13.68 | 13.47 | 13.32 | 13.37 | 13.29 |
| 4 | 11.05 | 6.49 | 12.64 | 11.13 | 10.89 | 10.63 | 10.74 | 10.83 |

### multidoc: policy benefit and gap closed

| Ratio | Policy | Improvement (pp) | Gap closed | Wins vs LRU-HiSparse |
|---:|---|---:|---:|---:|
| 1 | LFU | 0.00 | — | 0/40 |
| 1 | LRU-2 | 0.00 | — | 0/40 |
| 1 | ARC | 0.00 | — | 0/40 |
| 1 | S3-FIFO | 0.00 | — | 0/40 |
| 1 | LeCaR | 0.00 | — | 0/40 |
| 1 | Attention-recency | 0.00 | — | 0/40 |
| 1.5 | LFU | -0.65 | -9.84% | 2/40 |
| 1.5 | LRU-2 | 0.63 | 9.49% | 40/40 |
| 1.5 | ARC | 0.62 | 9.39% | 40/40 |
| 1.5 | S3-FIFO | 0.80 | 12.15% | 40/40 |
| 1.5 | LeCaR | 0.30 | 4.57% | 40/40 |
| 1.5 | Attention-recency | 1.25 | 18.95% | 40/40 |
| 2 | LFU | -1.45 | -22.86% | 1/40 |
| 2 | LRU-2 | 0.32 | 5.09% | 40/40 |
| 2 | ARC | 0.44 | 6.86% | 40/40 |
| 2 | S3-FIFO | 0.52 | 8.15% | 40/40 |
| 2 | LeCaR | 0.34 | 5.29% | 40/40 |
| 2 | Attention-recency | 0.92 | 14.53% | 40/40 |
| 3 | LFU | -1.73 | -32.24% | 1/40 |
| 3 | LRU-2 | 0.03 | 0.63% | 22/40 |
| 3 | ARC | 0.25 | 4.55% | 40/40 |
| 3 | S3-FIFO | 0.40 | 7.43% | 40/40 |
| 3 | LeCaR | 0.35 | 6.52% | 40/40 |
| 3 | Attention-recency | 0.43 | 7.94% | 40/40 |
| 4 | LFU | -1.59 | -34.80% | 1/40 |
| 4 | LRU-2 | -0.08 | -1.76% | 11/40 |
| 4 | ARC | 0.17 | 3.66% | 40/40 |
| 4 | S3-FIFO | 0.42 | 9.29% | 40/40 |
| 4 | LeCaR | 0.32 | 6.96% | 40/40 |
| 4 | Attention-recency | 0.23 | 4.94% | 40/40 |

## Reproducibility

[Averages](averages.csv), [per-trace results](per_trace.csv), and [source manifests and code hashes](provenance.json). Original array results were read from Downloads; these derived CSVs are self-contained. No simulation was rerun.
