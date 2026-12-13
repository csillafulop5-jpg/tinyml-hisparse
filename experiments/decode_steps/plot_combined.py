#!/usr/bin/env python
"""Average the per-trace results over traces and plot miss rate per step above the working set.

    python plot_combined.py results [--window 50] [--ratio 2] [--out plots]

Makes one plot for all traces together and one per domain (the subfolders of results/), and
writes summary.csv (mean miss rate and gap closed per policy and domain).
Each trace counts equally: per step, its miss rate and working set are averaged over layers,
then over traces. The band in the bottom panel is the 25th-75th percentile across traces.
Needs numpy and matplotlib (runs locally, not on Engaging).
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLE = [  # (policy, label, color, linestyle, width)
    ("lru-hisparse", "LRU (baseline)", "#8a8a8a", "--", 1.6),
    ("belady", "Bélády (offline)", "#111111", "-", 2.0),
    ("attention-recency", "Attention-Recency", "#D55E00", "-", 2.0),
    ("LeCar", "LeCaR", "#0072B2", "-", 1.6),
    ("arc", "ARC", "#009E73", "-", 1.6),
    ("lru-2", "LRU-2", "#CC79A7", "-", 1.6),
    ("lfu", "LFU", "#56B4E9", "-", 1.6),
    ("s3-fifo", "S3-FIFO", "#E69F00", "-", 1.6),
]
DOMAIN_NAMES = {"code": "Code Repository", "icl": "In-Context Learning", "multidoc": "Multi-Document QA"}


def roll(x, w):
    """Rolling mean over the last w steps; NaN until w valid values are available."""
    v = ~np.isnan(x)
    c = np.cumsum(np.insert(np.where(v, x, 0), 0, 0))
    n = np.cumsum(np.insert(v, 0, 0))
    r = np.full(len(x), np.nan)
    s, k = c[w:] - c[:-w], n[w:] - n[:-w]
    r[w - 1:] = np.where(k == w, s / np.maximum(k, 1), np.nan)
    return r


def load(files, ratio, window):
    """Per trace: per-step miss rate of each policy and working set, averaged over layers."""
    miss = {p: [] for p, *_ in STYLE}
    ws = []
    for f in files:
        d = np.load(f)
        for p in miss:
            miss[p].append(d[f"{p}@{ratio:g}"].mean(1))
        ws.append(d[f"ws{window}"].mean(1))
    return {p: np.array(v) for p, v in miss.items()}, np.array(ws)


def plot(miss, ws, title, out, ratio, window, k=2048):
    n = len(ws)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2, 1.1], hspace=0.14))
    for p, lab, c, ls, lw in STYLE:
        a1.plot(roll(miss[p].mean(0), window), color=c, ls=ls, lw=lw, label=lab)
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a1.set_ylim(bottom=0)
    a1.set_ylabel(f"miss rate ({window}-step rolling mean)")
    a1.set_title(f"Miss rate per decode step, {ratio:g}×K cache — {title} ({n} traces)", loc="left", fontsize=12)

    m = ws.mean(0)
    lo, hi = np.nanpercentile(ws, [25, 75], axis=0) if n > 1 else (m, m)
    a2.fill_between(np.arange(len(m)), lo, hi, color="#3b3b3b", alpha=0.15, lw=0)
    a2.plot(m, color="#3b3b3b", lw=1.8)
    cap = ratio * k
    a2.axhline(cap, color="#8a8a8a", ls="--", lw=1.2)
    a2.text(len(m) * 0.995, cap, f"cache size {cap:,.0f} ({ratio:g}×K)", ha="right", va="bottom",
            fontsize=9, color="#555555")
    a2.set_ylim(0, np.nanmax(hi) * 1.12)
    a2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a2.set_ylabel(f"distinct tokens selected\nin the last {window} steps")
    a2.set_xlabel("decode step")
    band = ", band = 25th–75th percentile across traces" if n > 1 else ""
    a2.set_title(f"Working set over the last {window} steps (mean over layers and traces{band})",
                 loc="left", fontsize=10.5)
    for a in (a1, a2):
        a.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9.2)
    fig.subplots_adjust(top=0.95, bottom=0.12, left=0.1, right=0.98)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--out", default="plots")
    args = ap.parse_args()

    root, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = {d.name: sorted(d.glob("*.npz")) for d in sorted(root.iterdir()) if d.is_dir()}
    groups = {k: v for k, v in groups.items() if v}
    groups["all"] = sorted(f for v in groups.values() for f in v)
    rows = []
    for name, files in groups.items():
        miss, ws = load(files, args.ratio, args.window)
        title = "all domains" if name == "all" else DOMAIN_NAMES.get(name, name)
        plot(miss, ws, title, out / f"miss_and_ws{args.window}_{name}_{args.ratio:g}xK.png",
             args.ratio, args.window)
        lru, bel = miss["lru-hisparse"].mean(), miss["belady"].mean()
        for p, lab, *_ in STYLE:
            per_trace = miss[p].mean(1)
            rows.append({"group": name, "traces": len(files), "policy": lab,
                         "miss_rate": round(per_trace.mean(), 5),
                         "min_trace": round(per_trace.min(), 5), "max_trace": round(per_trace.max(), 5),
                         "gap_closed": round((lru - per_trace.mean()) / (lru - bel), 4)})
    with open(out / f"summary_{args.ratio:g}xK.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out / f"summary_{args.ratio:g}xK.csv")


if __name__ == "__main__":
    main()
