#!/usr/bin/env python
"""Replay a policy and plot its component weights on shared axes.

    python scripts/log_weights_condensed.py --policy CASHS
    python scripts/log_weights_condensed.py --policy CASHS-rank

Writes a per-layer, per-step CSV and an overlaid PNG.
"""

import numpy as np

from log_weights import main


def plot_condensed(weights, names, order, _picks, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    steps = np.arange(weights.shape[1])
    means = weights.mean(axis=0)
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    for expert in order:
        ax.plot(steps, means[:, expert], label=names[expert], linewidth=1.6)
    ax.axhline(1 / len(names), color="0.4", linestyle="--", linewidth=1,
               label="Equal weight")
    ax.set(xlabel="Decode step", ylabel="Mean weight across layers", ylim=(0, None))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(plot_condensed, default_policy="CASHS", output_prefix="weights_condensed", description=__doc__)
