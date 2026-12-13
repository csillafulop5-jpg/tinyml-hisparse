#!/usr/bin/env python
"""Log the expert weights of a CASHS-style policy (my_policies/cashs.py) over time, and plot them.

    python scripts/log_weights.py                                   # CASHS, idx0 trace, 2xK, all layers
    python scripts/log_weights.py --policy CASHS-rank --ratio 4 --layers 0-5
    python scripts/log_weights.py --trace traces/X.npz --out results/weights_X

Writes <out>.csv (one row per layer and step: the chosen expert, -1 = no eviction, and every
expert's weight after the step) and <out>.png (one panel per expert: weight over decode
steps, mean over layers with the 10th-90th percentile band across layers; the dashed line
is the uniform weight 1/N).
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bench import load_policy_files, parse_layers  # noqa: E402
from hisim import Trace, make_policy, simulate  # noqa: E402
from hisim.performance import performance_rows, write_performance  # noqa: E402

DEFAULT_TRACE = ROOT / "traces" / "qwen3-4b-thinking-2507_oracle_k2048_100k_idx0.npz"


def main(plot_weights=None, *, default_policy="CASHS", output_prefix="weights", description=__doc__):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default=default_policy)
    ap.add_argument("--trace", default=str(DEFAULT_TRACE))
    ap.add_argument("--ratio", type=float, default=2.0, help="capacity = ratio x K")
    ap.add_argument("--layers", default="", help="e.g. 0-5,18 (default: all)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gamma", type=float, help="override the policy's loss discount")
    ap.add_argument("--eta", type=float, help="override the policy's inverse temperature")
    ap.add_argument("--out", default=None, help="output path without extension")
    ap.add_argument("--perf-out", help="save per-step policy timing and metadata bytes to this CSV")
    args = ap.parse_args()

    load_policy_files()
    tr = Trace.load(args.trace)
    if args.steps:
        tr = tr.slice_steps(0, args.steps)
    layers = parse_layers(args.layers, tr.num_layers) or list(range(tr.num_layers))
    cap = int(round(args.ratio * tr.k))

    p = make_policy(args.policy, seed=args.seed)
    if not hasattr(p, "weights"):
        sys.exit(f"{args.policy!r} doesn't log weights (only the policies in my_policies/cashs.py do)")
    for name in ("gamma", "eta"):
        value = getattr(args, name)
        if value is not None:
            if not hasattr(p, name):
                ap.error(f"{args.policy!r} does not support --{name}")
            setattr(p, name, value)
    res = simulate(tr, p, cap, layers=layers, profile=bool(args.perf_out))
    if args.perf_out:
        write_performance(args.perf_out, performance_rows(res, args.trace, tr.k))
        print(f"saved performance metrics to {args.perf_out}")
    names = p.log[0]["experts"]
    W = np.stack([lg["weights"] for lg in p.log])   # [layers, T, N]
    C = np.stack([lg["choices"] for lg in p.log])   # [layers, T]
    T, N = W.shape[1], W.shape[2]

    out = Path(args.out) if args.out else ROOT / "results" / f"{output_prefix}_{args.policy}_{Path(args.trace).stem}_{args.ratio:g}xK"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "step", "chosen"] + names)
        for li, l in enumerate(layers):
            for t in range(T):
                c = int(C[li, t])
                w.writerow([l, t, names[c] if c >= 0 else ""] + [f"{x:.5f}" for x in W[li, t]])

    picks = np.array([(C == j).sum() for j in range(N)]) / max((C >= 0).sum(), 1)
    order = np.argsort(-W.mean((0, 1)))
    print(f"{args.policy} on {Path(args.trace).name} at {args.ratio:g}xK, {len(layers)} layers: "
          f"miss {res.mean_step_miss_rate():.4f}")
    print(f"  {'expert':14s} {'mean w':>7s} {'w @ last step':>14s} {'picked':>7s}")
    for j in order:
        print(f"  {names[j]:14s} {W[:, :, j].mean():7.3f} {W[:, -1, j].mean():14.3f} {picks[j]:7.1%}")

    render = plot if plot_weights is None else plot_weights
    display_policy = "CASHS-vote" if args.policy == "CASHS" else args.policy
    render(W, names, order, picks, out.with_suffix(".png"),
           f"{display_policy} expert weights · {Path(args.trace).stem} · {args.ratio:g}×K · {len(layers)} layers")
    print(f"wrote {out.with_suffix('.csv')} and {out.with_suffix('.png')}")


def plot(W, names, order, picks, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surface, line = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb", "#2a78d6"
    N, T = len(names), W.shape[1]
    cols = 5
    rows = int(np.ceil(N / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.4 * rows), sharex=True, sharey=True,
                             facecolor=surface, squeeze=False)
    steps = np.arange(T)
    mean = W.mean(0)
    lo, hi = np.percentile(W, 10, axis=0), np.percentile(W, 90, axis=0)
    ymax = min(1.0, float(hi.max()) * 1.1)
    for ax, j in zip(axes.flat, order):
        ax.set_facecolor(surface)
        ax.fill_between(steps, lo[:, j], hi[:, j], color=line, alpha=0.18, linewidth=0)
        ax.plot(steps, mean[:, j], color=line, linewidth=1.5)
        ax.axhline(1.0 / N, color=muted, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_title(f"{names[j]}  ·  picked {picks[j]:.0%}", fontsize=10, color=ink, loc="left")
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(grid)
        ax.tick_params(colors=muted, labelsize=8)
    for ax in list(axes.flat)[N:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("decode step", fontsize=9, color=muted)
    for ax in axes[:, 0]:
        ax.set_ylabel("weight", fontsize=9, color=muted)
    fig.suptitle(title + "\nline = mean over layers, band = 10th–90th percentile of layers, dashed = uniform 1/N",
                 fontsize=10, color=ink, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)


if __name__ == "__main__":
    main()
