#!/usr/bin/env python
"""Per decode step and layer: miss rate of every policy, plus the layer's working set.

    python per_trace.py TRACE.npz --out-dir results [--ratios 2] [--windows 10 25 50 75 100 150] [--jobs 8]

Writes <out-dir>/<domain>/<trace name>.npz with
  "<policy>@<ratio>": miss rate per (step, layer), float32 [T, L]
  "ws<W>"           : distinct tokens the layer selected in the last W steps, [T, L] (NaN for t < W-1)
  plus domain, index, prompt_len. The domain (code / icl / multidoc) is the trace's parent folder, or looked up in the prompt manifest.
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

POLICIES = ["lru-hisparse", "belady", "lfu", "lru-2", "arc", "s3-fifo", "LeCar", "attention-recency", "ar-a50-d99-t100"]
_TRACE = None


def _load_policies():
    for f in sorted((ROOT / "my_policies").glob("[!_]*.py")):
        spec = importlib.util.spec_from_file_location(f"my_policies.{f.stem}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)


def _init(path):
    global _TRACE
    from hisim.trace import Trace
    _load_policies()
    _TRACE = Trace.load(path, with_scores=True)


def _sim(policy, ratio):
    from hisim import simulate
    t0 = time.time()
    r = simulate(_TRACE, policy, int(ratio * _TRACE.k))
    rate = r.misses[:, :, 0] / np.maximum(r.counts[:, :, 0], 1)
    print(f"  {policy:18s} {ratio:g}xK  mean {rate.mean():.2%}  ({time.time() - t0:.0f} s)", flush=True)
    return f"{policy}@{ratio:g}", rate.astype(np.float32)


def _working_set(w):
    s = _TRACE.selected[:, :, 0, :]
    T, L, _ = s.shape
    out = np.full((T, L), np.nan, np.float32)
    for l in range(L):
        cnt = np.zeros(_TRACE.prompt_len + T + 1, np.int32)
        d = 0
        for t in range(T):
            a = s[t, l][s[t, l] >= 0]
            cnt[a] += 1                      # ids are unique within a step
            d += int((cnt[a] == 1).sum())
            if t >= w:
                o = s[t - w, l][s[t - w, l] >= 0]
                cnt[o] -= 1
                d -= int((cnt[o] == 0).sum())
            if t >= w - 1:
                out[t, l] = d
    return f"ws{w}", out


def _run(task):
    return _sim(*task[1:]) if task[0] == "sim" else _working_set(task[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--ratios", type=float, nargs="+", default=[2.0])
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 25, 50, 75, 100, 150])
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = ap.parse_args()

    path = Path(args.trace)
    domain = domain_of(path)
    out = Path(args.out_dir) / domain / path.name
    if out.exists():
        print("already done:", out)
        return
    t0 = time.time()
    tasks = [("sim", p, r) for r in args.ratios for p in POLICIES] + [("ws", w) for w in args.windows]
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(str(path),)) as ex:
        res = dict(ex.map(_run, tasks))
    from hisim.trace import Trace
    tr = Trace.load(str(path), with_scores=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **res, domain=domain, index=int(tr.meta.get("index", -1)),
             prompt_len=tr.prompt_len, k=tr.k)
    tmp.rename(out)                          # only complete files get the final name
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
