#!/usr/bin/env python
"""Table and expert-weight plots from the per-trace results (run locally).

    python summarize.py results [--out plots]

Writes
  table.csv / table.md        : mean miss rate at 2xK and 4xK and gap closed (LRU -> Belady), per policy,
                                for all traces and per domain (each trace counts equally)
  weights_<policy>_<r>xK_<group>.png : CASHS / CASHS-rank expert weights over decode steps,
                                mean over layers and traces
Needs numpy and matplotlib.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {"CASHS": "CASHS", "CASHS-rank": "CASHS-rank", "attention-recency": "AR", "s3-fifo": "S3-FIFO",
          "lru-hisparse": "LRU", "belady": "Bélády", "random": "Random"}
DOMAINS = {"code": "Code Repository", "icl": "In-Context Learning", "multidoc": "Multi-Document QA"}
EXPERT_LABELS = {"attention-recency": "Attention-Recency", "s3-fifo": "S3-FIFO", "lfu": "LFU",
                 "lru-2": "LRU-2", "LeCar": "LeCaR", "arc": "ARC", "lru-hisparse": "LRU"}
EXPERT_COLORS = {"attention-recency": "#D55E00", "s3-fifo": "#E69F00", "lfu": "#56B4E9", "lru-2": "#CC79A7",
                 "LeCar": "#0072B2", "arc": "#009E73", "lru-hisparse": "#8a8a8a"}


def table(groups, out):
    rows, md = [], []
    for name, files in groups.items():
        data = [np.load(f) for f in files]
        ratios = sorted({float(k.split("@")[1]) for k in data[0].files if "@" in k and "/" not in k})
        mean = {(p, r): np.mean([d[f"{p}@{r:g}"].mean() for d in data]) for p in LABELS for r in ratios}
        gap = {(p, r): (mean["lru-hisparse", r] - mean[p, r]) / (mean["lru-hisparse", r] - mean["belady", r])
               for p in LABELS for r in ratios}
        order = sorted(LABELS, key=lambda p: mean[p, ratios[0]])
        title = "all domains" if name == "all" else DOMAINS.get(name, name)
        md += [f"\n### {title} ({len(files)} traces, K=2048)\n",
               "| Policy | " + " | ".join(f"B={r:g}" for r in ratios) + " | "
               + " | ".join(f"Gap closed B={r:g}" for r in ratios) + " |",
               "|---" * (1 + 2 * len(ratios)) + "|"]
        for p in order:
            md.append(f"| {LABELS[p]} | " + " | ".join(f"{mean[p, r]:.2%}" for r in ratios) + " | "
                      + " | ".join(f"{gap[p, r]:.2%}" for r in ratios) + " |")
            rows.append({"group": name, "traces": len(files), "policy": LABELS[p],
                         **{f"miss_B{r:g}": round(mean[p, r], 5) for r in ratios},
                         **{f"gap_closed_B{r:g}": round(gap[p, r], 4) for r in ratios}})
    with open(out / "table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("wrote", out / "table.csv", "and", out / "table.md")


def plot_weights(W, names, title, ylabel, path):
    """W [T, N]: expert weights per decode step."""
    order = np.argsort(-W.mean(0))
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    for j in order:
        ax.plot(W[:, j], label=EXPERT_LABELS.get(names[j], names[j]), lw=1.8 if j == order[0] else 1.5,
                color=EXPERT_COLORS.get(names[j]))
    ax.axhline(1 / len(names), color="0.4", ls="--", lw=1, label="Equal weight")
    ax.set(xlabel="decode step", ylabel=ylabel, ylim=(0, None))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.legend(loc="outside lower center", ncol=8, frameon=False, fontsize=9, handlelength=1.8, columnspacing=1.2)
    ax.set_title(title, loc="left", fontsize=11)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("wrote", path)


def weights(groups, out):
    for name, files in groups.items():
        data = [np.load(f) for f in files]
        names = [str(x) for x in data[0]["experts"]]
        for key in sorted(k for k in data[0].files if k.startswith("w/")):
            policy, ratio = key[2:].split("@")
            plot_weights(np.mean([d[key] for d in data], axis=0), names,
                         f"{policy} expert weights over decode steps (K = 2,048, cache = {ratio}K, {len(files)} traces)",
                         "mean weight\n(over layers and traces)", out / f"weights_{policy}_{ratio}xK_{name}.png")


def sample(files, n, seed, out):
    """Weights averaged over n randomly chosen traces (fixed seed, so the choice is reproducible)."""
    rng = np.random.default_rng(seed)
    picked = sorted(rng.choice(files, size=n, replace=False), key=str)
    print("traces:", ", ".join(f"{f.parent.name} #{f.stem.rsplit('_idx', 1)[-1]}" for f in picked))
    data = [np.load(f) for f in picked]
    names = [str(x) for x in data[0]["experts"]]
    for key in sorted(k for k in data[0].files if k.startswith("w/")):
        policy, ratio = key[2:].split("@")
        f = picked[0]
        which = (f"{DOMAINS.get(f.parent.name, f.parent.name)} #{f.stem.rsplit('_idx', 1)[-1]}" if n == 1
                 else f"{n} traces")
        plot_weights(np.mean([d[key] for d in data], axis=0), names,
                     f"{policy} expert weights over decode steps (K = 2,048, cache = {ratio}K, {which})",
                     "mean weight\n(over layers)" if n == 1 else "mean weight\n(over layers and traces)",
                     out / f"weights_{policy}_{ratio}xK_{n}random.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--out", default="plots")
    ap.add_argument("--sample", type=int, default=0,
                    help="only plot the weights of this many randomly chosen single traces")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = {d.name: sorted(d.glob("*.npz")) for d in sorted(root.iterdir()) if d.is_dir()}
    groups = {k: v for k, v in groups.items() if v}
    if len(groups) > 1:
        groups["all"] = sorted(f for v in groups.values() for f in v)
    if args.sample:
        sample(sorted(f for k, v in groups.items() if k != "all" for f in v), args.sample, args.seed,
               out / "sampled")
        return
    table(groups, out)
    weights(groups, out)


if __name__ == "__main__":
    main()
