#!/usr/bin/env python
"""CASHS expert weights over decode steps, mean over layers and traces (paper figure).

    python plot_weights.py RESULTS [--policy CASHS-rank] [--ratio 2] [--out weights_CASHS-rank_2xK.png]

RESULTS holds <domain>/<trace>.npz with "w/<policy>@<ratio>" (written by per_trace.py or
per_layer_cashs.py). Same colors as the other paper figures.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_ctx import STYLE  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--policy", default="CASHS-rank")
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--title", default="CASHS expert weights")
    ap.add_argument("--out")
    a = ap.parse_args()
    key = f"w/{a.policy}@{a.ratio:g}"
    data = [d for d in (np.load(f) for f in sorted(Path(a.results).glob("*/*.npz"))) if key in d.files]
    if not data:
        sys.exit(f"no {key} in {a.results}")
    names = [str(x) for x in data[0]["experts"]]
    W = np.mean([d[key] for d in data], axis=0)

    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    for p, label, color, ls, lw in STYLE:          # same order and styles as the other figures
        if p in names:
            ax.plot(W[:, names.index(p)], label=label, color=color, ls=ls, lw=lw)
    ax.axhline(1 / len(names), color="0.3", ls=":", lw=1.2, label="Equal weight")
    ax.set_xlabel("Decode step")
    ax.set_ylabel("Mean weight across layers and traces")
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(a.title, fontweight="bold", fontsize=12)
    fig.legend(loc="outside lower center", ncol=8, frameon=False, fontsize=9.5, handlelength=1.8,
               columnspacing=1.2)
    out = Path(a.out or f"weights_{a.policy}_{a.ratio:g}xK.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out} ({len(data)} traces)")


if __name__ == "__main__":
    main()
