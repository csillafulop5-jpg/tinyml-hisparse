#!/usr/bin/env python
"""Miss rate and gap closed vs context length, one panel per cache size.

    python plot_ctx.py results_ctx/traces [--out plots_ctx]
"""
import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLE = [  # (policy, label, color, linestyle, width) - same colors as the policy-comparison plots
    ("CASHS-rank", "CASHS-rank", "#5B2C83", "-", 2.0),
    ("CASHS", "CASHS-vote", "#5B2C83", "--", 1.8),
    ("attention-recency", "Attention-Recency", "#D55E00", "-", 2.0),
    ("s3-fifo", "S3-FIFO", "#E69F00", "-", 1.6),
    ("LeCar", "LeCaR", "#0072B2", "-", 1.6),
    ("arc", "ARC", "#009E73", "-", 1.6),
    ("lru-2", "LRU-2", "#CC79A7", "-", 1.6),
    ("lfu", "LFU", "#56B4E9", "-", 1.6),
    ("lru-hisparse", "LRU", "#8a8a8a", "--", 1.6),
    ("belady", "Bélády", "#111111", "-", 2.0),
    ("random", "Random", "#bbbbbb", ":", 1.6),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default="plots_ctx")
    ap.add_argument("--ratios", type=float, nargs="+", help="only these cache sizes (default: all)")
    args = ap.parse_args()
    files = sorted(Path(args.results).glob("*.npz"), key=lambda f: int(re.search(r"_(\d+)k_", f.name)[1]))
    ctx = np.array([int(re.search(r"_(\d+)k_", f.name)[1]) for f in files])
    data = [np.load(f) for f in files]
    ratios = sorted({float(k.split("@")[1]) for k in data[0].files if "@" in k and "/" not in k})
    if args.ratios:
        ratios = [r for r in ratios if r in args.ratios]
    miss = {(p, r): np.array([d[f"{p}@{r:g}"].mean() for d in data]) for p, *_ in STYLE for r in ratios}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for kind in ("gap", "miss"):
        one = len(ratios) == 1
        fig, axes = plt.subplots(1, len(ratios), figsize=(9, 4.0) if one else (13, 4.4), layout="constrained",
                                 sharey=kind == "gap", squeeze=False)
        axes = axes[0]
        for ax, r in zip(axes, ratios):
            lru, bel = miss["lru-hisparse", r], miss["belady", r]
            for p, lab, c, ls, lw in STYLE:
                if kind == "gap":
                    if p in ("belady", "random"):
                        continue
                    y = (lru - miss[p, r]) / (lru - bel)
                else:
                    y = miss[p, r]
                ax.plot(ctx, y, color=c, ls=ls, lw=lw, marker="o", ms=4, label=lab)
            if not one:
                ax.set_title(f"Cache = {r:g}K", loc="left", fontsize=11)
            ax.set_xticks(ctx, [f"{c}k" for c in ctx])
            ax.set_xlabel("context length")
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            ax.grid(alpha=0.25, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if kind == "miss":
                ax.set_ylim(bottom=0)
        axes[0].set_ylabel("gap closed\n(LRU → Bélády)" if kind == "gap" else "mean miss rate")
        what = ("Gap closed" if kind == "gap" else "Miss rate") + " vs context length (K = 2,048"
        if one:
            axes[0].set_title(what + f", cache = {ratios[0]:g}K)", loc="left", fontsize=11)
        else:
            fig.suptitle(what + ")", x=0.01, ha="left", fontsize=12)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=6 if one else 11, frameon=False,
                   fontsize=9, handlelength=2.8, columnspacing=1.2)
        path = out / (f"{kind}_vs_context_{ratios[0]:g}xK.png" if one else f"{kind}_vs_context.png")
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
