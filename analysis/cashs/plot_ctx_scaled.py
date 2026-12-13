#!/usr/bin/env python
"""Context length with the cache scaled to it (100k <-> 2K): table and plots.

    python plot_ctx_scaled.py [--out plots_ctx]
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_ctx import STYLE  # noqa: E402

NAME = "qwen3-4b-thinking-2507_oracle_k2048_{}_idx0.npz"
RUNS = [(64, 1.28, "results_ctx_scaled"), (100, 2.0, "results_ctx"), (128, 2.56, "results_ctx_scaled")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="plots_ctx")
    out = Path(ap.parse_args().out)
    ctx = np.array([c for c, _, _ in RUNS])
    data = [np.load(Path(d) / "traces" / NAME.format(f"{c}k")) for c, r, d in RUNS]
    miss = {p: np.array([d[f"{p}@{r:g}"].mean() for d, (_, r, _) in zip(data, RUNS)]) for p, *_ in STYLE}
    gap = {p: (miss["lru-hisparse"] - m) / (miss["lru-hisparse"] - miss["belady"]) for p, m in miss.items()}

    cols = [f"{c}k (B={r:g}K)" for c, r, _ in RUNS]
    order = sorted(miss, key=lambda p: miss[p].mean())
    lab = {p: l for p, l, *_ in STYLE}
    md = ["| Policy | " + " | ".join(f"Miss {c}" for c in cols) + " | " + " | ".join(f"Gap {c}" for c in cols) + " |",
          "|---" * (1 + 2 * len(cols)) + "|"]
    md += [f"| {lab[p]} | " + " | ".join(f"{v:.2%}" for v in miss[p]) + " | "
           + " | ".join(f"{v:.2%}" for v in gap[p]) + " |" for p in order]
    (out / "table_scaled.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    ticks = [f"{c}k\n(cache {r:g}K)" for c, r, _ in RUNS]
    for kind in ("miss", "gap"):
        fig, ax = plt.subplots(figsize=(9, 4.0), layout="constrained")
        for p, l, c, ls, lw in STYLE:
            if kind == "gap" and p in ("belady", "random"):
                continue
            ax.plot(ctx, (miss if kind == "miss" else gap)[p], color=c, ls=ls, lw=lw, marker="o", ms=4, label=l)
        ax.set_xticks(ctx, ticks)
        ax.set_xlabel("context length (cache scaled to context: 100k ↔ 2K)")
        ax.set_ylabel("mean miss rate" if kind == "miss" else "gap closed\n(LRU → Bélády)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        if kind == "miss":
            ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(("Miss rate" if kind == "miss" else "Gap closed")
                     + " vs context length, cache scaled to context (K = 2,048)", loc="left", fontsize=11)
        fig.legend(loc="outside lower center", ncol=6, frameon=False, fontsize=9, handlelength=2.8, columnspacing=1.2)
        path = out / f"{kind}_vs_context_scaled.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
