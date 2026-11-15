#!/usr/bin/env python
"""Summarize a results CSV (written by run_sim.py --csv) next to the paper's numbers.

    python scripts/summarize.py results/engaging.csv

"removed" = fraction of the cache-less (1 x K) misses that a policy eliminates at 2 x K.
This normalization makes traces from different models comparable even when their
absolute miss rates differ.
"""

import csv
import sys
from collections import OrderedDict

PAPER = {"name": "PAPER: GLM-5.1 DSA, 100k", "r1": 0.30, "lru2": 0.134, "bel2": 0.082, "lru4": 0.067}


def main(path):
    rows = list(csv.DictReader(open(path)))
    res = OrderedDict()  # trace -> {(policy, ratio): miss}; later rows overwrite reruns
    for r in rows:
        res.setdefault(r["trace"], {})[(r["policy"], round(float(r["ratio"]), 2))] = float(r["mean_step_miss"])

    def fmt(x):
        return f"{x * 100:6.1f}%" if x is not None else "     - "

    hdr = (f"{'trace':<52}{'1xK':>8}{'LRU 2x':>8}{'Bel 2x':>8}{'LRU 4x':>8}"
           f"{'LRU removes':>13}{'Bel removes':>13}{'gap 2x':>8}")
    print(hdr)
    print("-" * len(hdr))
    table = [dict(PAPER)]
    for name, d in res.items():
        lru = "lru-hisparse" if ("lru-hisparse", 2.0) in d else "lru"
        table.append({"name": name.replace(".npz", ""), "r1": d.get((lru, 1.0)), "lru2": d.get((lru, 2.0)),
                      "bel2": d.get(("belady", 2.0)), "lru4": d.get((lru, 4.0))})
    for t in table:
        rem_l = 1 - t["lru2"] / t["r1"] if t["r1"] and t["lru2"] is not None else None
        rem_b = 1 - t["bel2"] / t["r1"] if t["r1"] and t["bel2"] is not None else None
        gap = t["lru2"] - t["bel2"] if t["lru2"] is not None and t["bel2"] is not None else None
        print(f"{t['name'][:51]:<52}{fmt(t['r1']):>8}{fmt(t['lru2']):>8}{fmt(t['bel2']):>8}{fmt(t['lru4']):>8}"
              f"{fmt(rem_l):>13}{fmt(rem_b):>13}{fmt(gap):>8}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/engaging.csv")
