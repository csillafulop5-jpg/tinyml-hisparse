#!/usr/bin/env python
"""Regression check: do the policies still give exactly the same miss rates?

results/baseline/ holds miss rates recorded before a simulator change (see its README.md).
This script reruns the same benchmarks and compares every number. The simulator is
deterministic, so any difference means the change altered behaviour.

    python scripts/check_baseline.py              # rerun everything (~15 min) and compare
    python scripts/check_baseline.py --quick      # K=2048, 100k traces, 2xK only (~2 min)
    python scripts/check_baseline.py --compare results/some_run.csv   # just compare a CSV

Policies that aren't in the baseline (new ones) are ignored; baseline policies that are
missing from the new run are reported.
"""

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "baseline"
RUNS = {  # baseline file -> bench.py arguments that produced it
    "k2048_all_traces.csv": ["--suite", "all", "--all-policies", "--ratios", "1", "2", "3", "4"],
    "k1024_100k_traces.csv": ["--all-policies", "--topk", "1024"],
    "k512_100k_traces.csv": ["--all-policies", "--topk", "512"],
}
QUICK = {"k2048_all_traces.csv": ["--all-policies", "--ratios", "2"]}
TOL = 1e-12


def load(path):
    """(trace, policy, ratio, topk) -> (mean_step_miss, overall_miss)."""
    out = {}
    for r in csv.DictReader(open(path)):
        topk = int(r.get("topk") or 2048)  # files written before --topk existed are K=2048
        key = (r["trace"], r["policy"], round(float(r["ratio"]), 3), topk)
        out[key] = (float(r["mean_step_miss"]), float(r["overall_miss"]))
    return out


def compare(new, base, label):
    common = [k for k in base if k in new]
    new_policies = {k[1] for k in new}
    settings = {(k[0], k[2], k[3]) for k in new}  # (trace, ratio, K) combinations that were run
    in_scope = [k for k in base if (k[0], k[2], k[3]) in settings]
    missing = [k for k in in_scope if k not in new and k[1] in new_policies]
    lost = sorted({k[1] for k in in_scope} - new_policies)
    diffs = [(k, base[k], new[k]) for k in common
             if abs(base[k][0] - new[k][0]) > TOL or abs(base[k][1] - new[k][1]) > TOL]
    print(f"{label}: {len(common)} results compared, {len(diffs)} differ"
          + (f", {len(missing)} expected rows missing" if missing else "")
          + (f", policies not run: {lost}" if lost else ""))
    for (tr, p, r, k), (b, _), (n, _) in diffs[:20]:
        print(f"   {p:<14} {r:g}xK K={k:<5} {tr[:60]}  baseline {b * 100:.4f}%  now {n * 100:.4f}%")
    if len(diffs) > 20:
        print(f"   ... and {len(diffs) - 20} more")
    return not diffs and not missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="only K=2048 100k traces at 2xK")
    ap.add_argument("--compare", nargs="+", help="compare existing CSV(s) instead of rerunning")
    args = ap.parse_args()

    base = {}
    for f in RUNS:
        base.update(load(BASE / f))

    ok = True
    if args.compare:
        for f in args.compare:
            ok &= compare(load(f), base, Path(f).name)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            for name, bench_args in (QUICK if args.quick else RUNS).items():
                out = Path(tmp) / name
                print(f"running bench.py {' '.join(bench_args)} ...", flush=True)
                subprocess.run([sys.executable, str(ROOT / "scripts" / "bench.py"), *bench_args,
                                "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
                ok &= compare(load(out), base, name)
    print("\nOK: identical to the baseline" if ok else "\nFAIL: results changed (see above)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
