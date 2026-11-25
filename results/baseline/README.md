# Baseline miss rates (before the cache-interface refactor)

Recorded at commit `e752393` (Nov 20, 2026) with the policy interface that existed then. Every
later simulator change must reproduce these numbers **exactly** (the simulator is
deterministic), or explain why not:

```bash
python scripts/check_baseline.py            # reruns everything (~15 min) and compares
python scripts/check_baseline.py --quick    # K=2048, 100k traces, 2xK only (~2 min)
python -m pytest tests/test_golden.py       # exact counts on synthetic traces (seconds)
```

| File | Settings |
|---|---|
| `k2048_all_traces.csv` | all 7 traces, all 10 policies, 1/2/3/4×K (`bench.py --suite all --all-policies --ratios 1 2 3 4`) |
| `k1024_100k_traces.csv` | three 100k traces, all policies, 1/2/4×K, `--topk 1024` |
| `k512_100k_traces.csv` | three 100k traces, all policies, 1/2/4×K, `--topk 512` |

**Update (Nov 20):** the `arc` rows were re-recorded after ARC was rewritten as a full `Cache`
(no one-step lag; 2×K improves, the other policies are unchanged). Everything else is from `e752393`.

Amy's Nov 16 runs (`results/bench_small_20261116_102738.csv`, `..._k1024_...`, `..._k512_...`)
and the Nov 14 full run match these files exactly.

Traces: Qwen3-4B-Thinking-2507, oracle Top-K, 1,000 steps (see the README). Miss rate = mean
per-step miss rate. Gap closed = (lru-hisparse − policy) / (lru-hisparse − belady) at 2×K.

### K = 2048, average of the three 100k traces

| Policy | 1×K | 2×K | 3×K | 4×K | gap closed (2×K) |
|---|---|---|---|---|---|
| `lru-hisparse` | 33.00% | 19.14% | 14.16% | 11.45% | +0.0% |
| `lru` | 33.00% | 19.29% | 14.22% | 11.48% | -2.3% |
| `fifo` | 33.00% | 22.69% | 17.44% | 14.27% | -53.3% |
| `random` | 33.00% | 21.60% | 16.71% | 13.77% | -37.0% |
| `lfu` | 33.00% | 20.16% | 15.58% | 12.71% | -15.4% |
| `lru-2` | 33.00% | 18.71% | 14.22% | 11.60% | +6.5% |
| `lru-2-crp` | 33.00% | 19.71% | 14.72% | 11.92% | -8.5% |
| `lru-3-crp` | 33.00% | 19.88% | 14.99% | 12.25% | -11.0% |
| `arc` | 33.00% | 18.62% | 13.98% | 11.34% | +7.9% |
| `belady` | 33.00% | 12.49% | 8.68% | 6.76% | +100.0% |

### K = 2048, 2×K, every trace

| Policy | 100k_idx0 | 100k_idx2 | 100k_idx7 | 16k_idx0 | 32k_idx0 | 64k_idx0 | 128k_idx0 |
|---|---|---|---|---|---|---|---|
| `lru-hisparse` | 21.23% | 18.73% | 17.47% | 10.91% | 16.74% | 18.97% | 22.58% |
| `lru` | 21.40% | 18.86% | 17.62% | 10.99% | 16.86% | 19.12% | 22.77% |
| `fifo` | 24.69% | 22.16% | 21.21% | 14.28% | 20.33% | 22.68% | 26.18% |
| `random` | 23.62% | 21.20% | 19.98% | 13.12% | 19.23% | 21.58% | 25.08% |
| `lfu` | 21.75% | 20.45% | 18.29% | 11.18% | 17.02% | 19.88% | 23.36% |
| `lru-2` | 20.66% | 18.50% | 16.96% | 10.54% | 16.37% | 18.45% | 21.93% |
| `lru-2-crp` | 21.60% | 19.55% | 17.98% | 11.45% | 17.27% | 19.45% | 22.85% |
| `lru-3-crp` | 21.71% | 19.80% | 18.12% | 11.58% | 17.24% | 19.48% | 22.89% |
| `arc` | 20.55% | 18.36% | 16.95% | 10.68% | 16.41% | 18.46% | 21.84% |
| `belady` | 13.95% | 12.51% | 11.02% | 6.12% | 10.34% | 12.07% | 15.03% |

### Smaller Top-K (`--topk`), average of the three 100k traces, 2×K

| Policy | K=512 | K=1024 | K=2048 |
|---|---|---|---|
| `lru-hisparse` | 13.80% | 16.85% | 19.14% |
| `lru` | 13.91% | 16.97% | 19.29% |
| `fifo` | 17.21% | 20.21% | 22.69% |
| `random` | 16.01% | 19.11% | 21.60% |
| `lfu` | 14.00% | 17.23% | 20.16% |
| `lru-2` | 13.27% | 16.43% | 18.71% |
| `lru-2-crp` | 14.00% | 17.30% | 19.71% |
| `lru-3-crp` | 14.04% | 17.41% | 19.88% |
| `arc` | 13.17% | 16.30% | 18.62% |
| `belady` | 9.42% | 11.40% | 12.49% |
