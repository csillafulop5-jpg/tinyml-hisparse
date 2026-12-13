#!/usr/bin/env python
"""Do the online policies make the same mistakes? Token-level overlap of their misses.

    python scripts/shared_misses.py TRACES... [--ratio 2] [--jobs 4] [--out results/shared_misses.csv]

Every policy replays the same selections, so at each (step, layer) each selected token is either
a hit or a miss for each policy. For each trace this splits the misses of the baseline (LRU) into:
  * unavoidable   : Belady misses it too (even the offline optimum can't keep it);
  * shared mistake: Belady hits it, but every expert (the online policies in --experts) misses it;
  * recoverable   : at least one expert hits it.
"recoverable" is the most a combination of the experts could ever save at the token level: a
combiner can only keep a token if some expert would have kept it. (It's an optimistic bound:
a real combiner changes the cache contents, so the experts' hits aren't all reachable at once.)
It also reports, per step, the best expert in hindsight ("per-step oracle"), i.e. the miss rate
of a combiner that always follows the right expert at every step.

Output: one CSV row per trace (miss rates and the split above, as shares of all selections)
and one .npz per trace with the per-step series, for plots.
"""

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE, OFFLINE = "lru-hisparse", "belady"
EXPERTS = ["lru-hisparse", "lfu", "lru-2", "arc", "s3-fifo", "LeCar", "ar-a50-d99-t100"]  # every online policy


def load_policies():
    import importlib.util
    for f in sorted((ROOT / "my_policies").glob("*.py")):
        if f.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(f"my_policies.{f.stem}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)


def hit_masks(cache, stream, new_units, n_units, capacity, scores):
    """Same replay as hisim.simulator.simulate_cache, but keeps each step's hit mask."""
    cache.setup(n_units, capacity, stream, new_units, scores)
    cached = np.zeros(n_units, dtype=bool)
    out = []
    for t, sel in enumerate(stream):
        new = int(new_units[t])
        hit = cached[sel]
        if new >= 0 and not cached[new]:
            hit[sel == new] = True              # generated on the GPU this step, not a miss
        out.append(hit.copy())
        cache.access(t, sel, hit, new, None if scores is None else scores[t])
        cached = np.zeros(n_units, dtype=bool)
        cached[np.asarray(cache.contents(), dtype=np.int64)] = True
    return out


def analyse(path, ratio, experts):
    load_policies()
    from hisim import make_policy
    from hisim.simulator import _selections
    from hisim.trace import Trace

    t0 = time.time()
    tr = Trace.load(path, with_scores=True)
    T, L, cap = tr.num_steps, tr.num_layers, int(ratio * tr.k)
    new_units = np.array([tr.new_unit(t) for t in range(T)], dtype=np.int64)
    names = list(dict.fromkeys([BASE, OFFLINE] + experts))
    miss = {n: np.zeros((T, L)) for n in names}               # per step and layer: misses
    split = {k: np.zeros((T, L)) for k in ("unavoidable", "shared", "recoverable")}
    oracle = np.zeros((T, L))
    count = np.zeros((T, L))
    for l in range(L):
        stream, sc = _selections(tr, l, 0)
        hits = {n: hit_masks(make_policy(n), stream, new_units, tr.num_units, cap, sc) for n in names}
        for t in range(T):
            h = {n: hits[n][t] for n in names}
            count[t, l] = len(stream[t])
            for n in names:
                miss[n][t, l] = (~h[n]).sum()
            base_miss = ~h[BASE]
            any_expert = np.logical_or.reduce([h[e] for e in experts])
            split["unavoidable"][t, l] = (base_miss & ~h[OFFLINE]).sum()
            split["shared"][t, l] = (base_miss & h[OFFLINE] & ~any_expert).sum()
            split["recoverable"][t, l] = (base_miss & h[OFFLINE] & any_expert).sum()
            oracle[t, l] = min(miss[e][t, l] for e in experts)
    n = count.sum()
    row = {"trace": Path(path).name, "ratio": ratio, "steps": T}
    for k in names:
        row[k] = miss[k].sum() / n
    row["per_step_oracle"] = oracle.sum() / n
    for k, v in split.items():
        row[f"lru_{k}"] = v.sum() / n
    # the same split, for the misses of the best expert instead of LRU, is not tracked here;
    # the best expert's misses are a subset of what all experts miss only where it is worst.
    series = {f"miss/{k}": (v / count).mean(1) for k, v in miss.items()}
    series.update({f"split/{k}": (v / count).mean(1) for k, v in split.items()})
    series["miss/per_step_oracle"] = (oracle / count).mean(1)
    print(f"{Path(path).name}: {time.time() - t0:.0f} s", flush=True)
    return row, series


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--experts", nargs="+", default=EXPERTS)
    ap.add_argument("--jobs", type=int, default=4, help="traces in parallel (~1.5 GB RAM each)")
    ap.add_argument("--out", default="results/shared_misses.csv")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    series_dir = out.with_suffix("")
    series_dir.mkdir(exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.jobs) as ex:
        futs = {ex.submit(analyse, p, args.ratio, args.experts): p for p in args.traces}
        for f in futs:
            row, series = f.result()
            rows.append(row)
            np.savez(series_dir / f"{Path(row['trace']).stem}_{args.ratio:g}xK.npz", **series)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def mean(k):
        return np.mean([r[k] for r in rows])
    lru, bel = mean(BASE), mean(OFFLINE)
    print(f"\n{len(rows)} traces, {args.ratio:g}xK, mean miss rate (gap closed vs LRU -> Belady):")
    for k in list(dict.fromkeys([BASE, OFFLINE] + args.experts)) + ["per_step_oracle"]:
        print(f"  {k:20s} {mean(k):7.2%}   {(lru - mean(k)) / (lru - bel):+6.0%}")
    print(f"\nLRU's misses ({lru:.2%} of selections) split into:")
    for k, label in [("unavoidable", "Belady misses them too"),
                     ("shared", "every expert misses them too"),
                     ("recoverable", "at least one expert hits them")]:
        v = mean(f"lru_{k}")
        print(f"  {label:32s} {v:7.2%}  ({v / lru:5.1%} of LRU's misses)")
    print("wrote", out, "and", series_dir)


if __name__ == "__main__":
    main()
