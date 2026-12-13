#!/usr/bin/env python
"""Replay a trace under several policies and cache sizes and print miss rates.

Example (the paper's setting: B = 2 x K, first 1000 steps):
    python scripts/run_sim.py traces/qwen3-1.7b_oracle_k2048.npz \
        --policies lru-hisparse lru fifo random lfu belady --ratios 1 2 4 --max-steps 1000
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hisim import POLICIES, Trace, simulate  # noqa: E402
from hisim.performance import performance_rows, write_performance  # noqa: E402
from scripts.bench import load_policy_files  # noqa: E402


def parse_layers(s, L):
    if not s:
        return None
    out = set()
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(x for x in out if x < L)


def main():
    load_policy_files()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--policies", nargs="+", default=["lru-hisparse", "lru", "fifo", "random", "belady"],
                    choices=sorted(POLICIES))
    ap.add_argument("--ratios", nargs="+", type=float, default=[2.0],
                    help="cache capacity as a multiple of K (ignored if --capacities given)")
    ap.add_argument("--capacities", nargs="+", type=int, help="absolute capacities in units")
    ap.add_argument("--max-steps", type=int, default=None, help="only replay the first N decode steps")
    ap.add_argument("--warmup", type=int, default=0, help="exclude the first N steps from the metric")
    ap.add_argument("--layers", default="", help="e.g. '2-27' to skip Quest's dense layers 0,1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", help="append results to this CSV file")
    ap.add_argument("--per-layer", action="store_true", help="also print per-layer miss rates")
    ap.add_argument("--perf-out", help="save per-step policy timing and metadata bytes to this CSV")
    args = ap.parse_args()

    tr = Trace.load(args.trace)
    if args.max_steps:
        tr = tr.slice_steps(0, args.max_steps)
    print(tr.summary())
    layers = parse_layers(args.layers, tr.num_layers)
    caps = args.capacities or [int(round(r * tr.k)) for r in args.ratios]

    rows, perf_rows = [], []
    print(f"\n{'policy':<14}{'capacity':>9}{'x K':>6}{'step-miss':>11}{'overall':>9}{'time':>7}")
    for cap in caps:
        for p in args.policies:
            t0 = time.time()
            r = simulate(tr, p, cap, layers=layers, seed=args.seed, profile=bool(args.perf_out))
            if args.perf_out:
                perf_rows.extend(performance_rows(r, args.trace, tr.k))
            ms, ov = r.mean_step_miss_rate(args.warmup, layers), r.overall_miss_rate(args.warmup, layers)
            dt = time.time() - t0
            print(f"{p:<14}{cap:>9}{cap / tr.k:>6.2f}{ms * 100:>10.2f}%{ov * 100:>8.2f}%{dt:>6.1f}s")
            if args.per_layer:
                pl = r.per_layer_miss_rate(args.warmup)
                print("    per-layer:", " ".join(f"{x * 100:.1f}" for x in pl if not np.isnan(x)))
            rows.append(dict(trace=Path(args.trace).name, policy=p, capacity=cap, ratio=cap / tr.k,
                             mean_step_miss=ms, overall_miss=ov, steps=tr.num_steps,
                             layers=args.layers or "all"))
        print()

    if args.perf_out:
        write_performance(args.perf_out, perf_rows)
        print(f"saved performance metrics to {args.perf_out}")

    if args.csv:
        new = not Path(args.csv).exists()
        with open(args.csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
