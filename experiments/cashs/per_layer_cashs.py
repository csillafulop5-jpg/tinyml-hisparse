#!/usr/bin/env python
"""Per-(step, layer) miss rates of CASHS policies, written into existing result files.

    python per_layer_cashs.py RESULTS_DIR TRACE_ROOT [--policies CASHS CASHS-rank] [--ratio 2] [--jobs 10]

RESULTS_DIR holds <domain>/<trace>.npz (e.g. experiments/decode_steps/results); each gets a
"<policy>@<ratio>" entry of shape [T, L], like the other policies there, and the expert weights
"w/<policy>@<ratio>" (mean over layers, [T, N]). TRACE_ROOT may hold domain folders or be flat.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import per_trace  # noqa: E402
from domains import find_trace  # noqa: E402


def one(task):
    res, trace, policy, ratio = task
    from hisim import make_policy, simulate
    t0 = time.time()
    per_trace._init(str(trace))
    tr = per_trace._TRACE
    p = make_policy(policy, seed=0)
    r = simulate(tr, p, int(round(ratio * tr.k)))
    rate = (r.misses[:, :, 0] / np.maximum(r.counts[:, :, 0], 1)).astype(np.float32)
    d = dict(np.load(res))
    d[f"{policy}@{ratio:g}"] = rate
    if getattr(p, "log", None):             # expert weights per step, mean over layers [T, N]
        d[f"w/{policy}@{ratio:g}"] = np.stack([lg["weights"] for lg in p.log]).mean(0).astype(np.float32)
        d["experts"] = np.array(p.log[0]["experts"])
    tmp = res.with_suffix(".tmp.npz")
    np.savez(tmp, **d)
    tmp.rename(res)
    return f"{policy} {res.parent.name}/{res.name}: {rate.mean():.2%} ({time.time() - t0:.0f} s)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("trace_root")
    ap.add_argument("--policies", nargs="+", default=["CASHS", "CASHS-rank"])
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    files = sorted(Path(a.results).glob("*/*.npz"))
    for policy in a.policies:   # one policy at a time: two workers never write the same file
        tasks = [(f, find_trace(a.trace_root, f.parent.name, f.name), policy, a.ratio) for f in files
                 if f"{policy}@{a.ratio:g}" not in np.load(f).files]
        with ProcessPoolExecutor(a.jobs) as ex:
            for i, line in enumerate(ex.map(one, tasks), 1):
                print(f"[{i}/{len(tasks)}] {line}", flush=True)


if __name__ == "__main__":
    main()
