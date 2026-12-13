#!/usr/bin/env python
"""Recompute one policy for every finished result file and overwrite its entry.

    python rerun_policy.py RESULTS_DIR TRACE_ROOT [--policy s3-fifo] [--ratio 2] [--jobs 8]

Used to fix S3-FIFO after hisim/cache.py gained the select_victims hook (S3-FIFO evicts through it).
"""
import argparse, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import per_trace


def one(args):
    res, trace, policy, ratio = args
    t0 = time.time()
    per_trace._init(str(trace))
    key, rate = per_trace._sim(policy, ratio)
    d = dict(np.load(res))
    old = float(d[key].mean()) if key in d else float("nan")
    d[key] = rate
    tmp = res.with_suffix(".tmp.npz")
    np.savez(tmp, **d)
    tmp.rename(res)
    return f"{res.parent.name}/{res.name}: {old:.2%} -> {rate.mean():.2%} ({time.time() - t0:.0f} s)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results"); ap.add_argument("trace_root")
    ap.add_argument("--policy", default="s3-fifo"); ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    tasks = [(f, Path(a.trace_root) / f.parent.name / f.name, a.policy, a.ratio)
             for f in sorted(Path(a.results).glob("*/*.npz"))]
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, line in enumerate(ex.map(one, tasks), 1):
            print(f"[{i}/{len(tasks)}] {line}", flush=True)


if __name__ == "__main__":
    main()
