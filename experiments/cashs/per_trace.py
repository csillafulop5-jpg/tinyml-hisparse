#!/usr/bin/env python
"""CASHS and friends on one trace: per-step miss rates and CASHS's expert weights.

    python per_trace.py TRACE.npz --out-dir results [--ratios 2 4] [--jobs 8]

Uses the repo's hisim/ and my_policies/, so the numbers match `scripts/bench.py`. Writes <out-dir>/<domain>/<trace name>.npz with
  "<policy>@<ratio>"   : miss rate per decode step, mean over layers [T]
  "w/<policy>@<ratio>" : CASHS / CASHS-rank expert weights per step, mean over layers [T, N]
  "experts"            : the expert names (columns of the weights)
The domain (code / icl / multidoc) is the trace's parent folder, or looked up in the prompt manifest.
"""

import argparse
import importlib.util
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]   # repo root: hisim/ and my_policies/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from domains import domain_of  # noqa: E402

POLICIES = ["CASHS", "CASHS-rank", "attention-recency", "s3-fifo", "lru-hisparse", "belady", "random"]
# The context-length runs used the PriorityCache ARC, which main registers as "arc-prio" (main's
# "arc" is the full-Cache ARC). Running "arc" here uses arc-prio and stores it under "arc".
ALIASES = {"arc": "arc-prio"}
WEIGHTED = {"CASHS", "CASHS-rank"}       # log their expert weights
_TRACE = None


def _init(path):
    global _TRACE
    from hisim.trace import Trace
    for f in sorted((ROOT / "my_policies").glob("[!_]*.py")):
        spec = importlib.util.spec_from_file_location(f"my_policies.{f.stem}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    _TRACE = Trace.load(path, with_scores=True)


def _run(task):
    from hisim import make_policy, simulate
    policy, ratio = task
    t0 = time.time()
    p = make_policy(ALIASES.get(policy, policy), seed=0)
    r = simulate(_TRACE, p, int(round(ratio * _TRACE.k)))
    out = {f"{policy}@{ratio:g}": (r.misses[:, :, 0] / np.maximum(r.counts[:, :, 0], 1)).mean(1).astype(np.float32)}
    if policy in WEIGHTED:
        out[f"w/{policy}@{ratio:g}"] = np.stack([lg["weights"] for lg in p.log]).mean(0).astype(np.float32)
        out["experts"] = np.array(p.log[0]["experts"])
    print(f"  {policy:18s} {ratio:g}xK  mean {r.mean_step_miss_rate():.2%}  ({time.time() - t0:.0f} s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--ratios", type=float, nargs="+", default=[2.0, 4.0])
    ap.add_argument("--policies", nargs="+", default=POLICIES)
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = ap.parse_args()

    path = Path(args.trace)
    domain = domain_of(path)
    out = Path(args.out_dir) / domain / path.name
    if out.exists():
        print("already done:", out)
        return
    t0 = time.time()
    tasks = [(p, r) for p in args.policies for r in args.ratios]   # CASHS first: the slow ones
    res = {}
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(str(path),)) as ex:
        for part in ex.map(_run, tasks):
            res.update(part)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **res, domain=domain)
    tmp.rename(out)                          # only complete files get the final name
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
