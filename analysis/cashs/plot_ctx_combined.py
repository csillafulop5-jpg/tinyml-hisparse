#!/usr/bin/env python
"""Miss rate and gap closed vs context length at one cache size, side by side in one figure.

    python plot_ctx_combined.py results_ctx/traces [--ratio 2] [--out plots_ctx]
"""
import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_ctx import STYLE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--out", default="plots_ctx")
    a = ap.parse_args()
    files = sorted(Path(a.results).glob("*.npz"), key=lambda f: int(re.search(r"_(\d+)k_", f.name)[1]))
    ctx = np.array([int(re.search(r"_(\d+)k_", f.name)[1]) for f in files])
    data = [np.load(f) for f in files]
    miss = {p: np.array([d[f"{p}@{a.ratio:g}"].mean() for d in data]) for p, *_ in STYLE}
    lru, bel = miss["lru-hisparse"], miss["belady"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    for p, lab, c, ls, lw in STYLE:
        if p == "random":
            continue
        a1.plot(ctx, miss[p], color=c, ls=ls, lw=lw, marker="o", ms=4, label=lab)
        if p not in ("belady", "random"):
            a2.plot(ctx, (lru - miss[p]) / (lru - bel), color=c, ls=ls, lw=lw, marker="o", ms=4)
    a1.set_ylim(bottom=0)
    a1.set_ylabel("mean miss rate")
    a1.set_title("Miss rate", loc="left", fontsize=11)
    a2.set_ylabel("gap closed (LRU → Bélády)")
    a2.set_title("Gap closed", loc="left", fontsize=11)
    for ax in (a1, a2):
        ax.set_xticks(ctx, [f"{c}k" for c in ctx])
        ax.set_xlabel("context length")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.legend(*a1.get_legend_handles_labels(), loc="outside lower center", ncol=10, frameon=False, fontsize=9,
               handlelength=2.8, columnspacing=1.2)
    path = Path(a.out) / f"context_{a.ratio:g}xK.png"
    fig.savefig(path, dpi=160)
    print("wrote", path)


if __name__ == "__main__":
    main()
