#!/usr/bin/env python
"""Plots that combine traces without averaging over decode steps (bumps happen at different steps
in different traces, so a step-by-step average washes them out).

    python plot_pooled.py results [--window 50] [--ratio 2] [--example icl/...idx0.npz] [--out plots]

1. miss_vs_ws<W>_<group>_<r>xK.png: one point per (trace, decode step, layer), binned by that layer's
   working set; mean miss rate per bin for every policy, and gap closed (LRU -> Belady) per bin.
   Made for all traces together and per domain.
2. correlation_ws<W>_<r>xK.csv: per trace, the correlation between the working set and LRU's miss
   rate over decode steps (both averaged over layers, miss rate smoothed over the same window), and
   example_ws<W>_<r>xK.png: one trace's miss rate per step above its working set, with the
   correlation across all traces in the title.
Needs numpy and matplotlib.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_combined import DOMAIN_NAMES, STYLE, roll  # noqa: E402


def style_axes(*axes):
    for a in axes:
        a.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)


EXTRA = [("CASHS-rank", "CASHS-rank", "#5B2C83", "-", 2.0), ("CASHS", "CASHS-vote", "#5B2C83", "--", 1.8)]


def pooled_side(files, ratio, window, out):
    """Miss rate and gap closed vs working set side by side, with CASHS if every file has it."""
    have = set.intersection(*(set(np.load(f).files) for f in files))
    style = [x for x in EXTRA if f"{x[0]}@{ratio:g}" in have] + list(STYLE)
    ws, miss = [], {p: [] for p, *_ in style}
    for f in files:
        d = np.load(f)
        w = d[f"ws{window}"]
        ok = ~np.isnan(w)
        ws.append(w[ok])
        for p in miss:
            miss[p].append(d[f"{p}@{ratio:g}"][ok])
    ws = np.concatenate(ws)
    miss = {p: np.concatenate(v) for p, v in miss.items()}
    lo, hi = np.percentile(ws, [0.5, 99.5])
    step = 1000 if window >= 25 else 250
    edges = np.arange(np.floor(lo / step) * step, hi + step, step)
    idx = np.digitize(ws, edges) - 1
    nb = len(edges) - 1
    valid = (idx >= 0) & (idx < nb)
    n = np.bincount(idx[valid], minlength=nb)
    keep = n >= 500
    x = ((edges[:-1] + edges[1:]) / 2)[keep]
    mean = {p: (np.bincount(idx[valid], weights=v[valid], minlength=nb) / np.maximum(n, 1))[keep]
            for p, v in miss.items()}
    lru, bel = mean["lru-hisparse"], mean["belady"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for p, lab, c, ls, lw in style:
        a1.plot(x, mean[p], color=c, ls=ls, lw=lw, marker="o", ms=3, label=lab.split(" (")[0])
        if p not in ("belady",):
            a2.plot(x, (lru - mean[p]) / (lru - bel), color=c, ls=ls, lw=lw, marker="o", ms=3)
    a1.set_ylim(bottom=0)
    a1.set_ylabel("mean miss rate")
    a1.set_title("Miss rate", loc="left", fontsize=11)
    a2.set_ylim(-0.15, None)
    a2.set_ylabel("gap closed (LRU → Bélády)")
    a2.set_title("Gap closed", loc="left", fontsize=11)
    for a in (a1, a2):
        a.set_xlabel(f"working set (distinct tokens selected in the last {window} steps)")
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    style_axes(a1, a2)
    fig.legend(*a1.get_legend_handles_labels(), loc="outside lower center", ncol=10, frameon=False,
               fontsize=9, handlelength=2.8, columnspacing=1.2)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("wrote", out)


def pooled(files, ratio, window, title, out, k=2048):
    ws, miss = [], {p: [] for p, *_ in STYLE}
    for f in files:
        d = np.load(f)
        w = d[f"ws{window}"]
        ok = ~np.isnan(w)
        ws.append(w[ok])
        for p in miss:
            miss[p].append(d[f"{p}@{ratio:g}"][ok])
    ws = np.concatenate(ws)
    miss = {p: np.concatenate(v) for p, v in miss.items()}
    lo, hi = np.percentile(ws, [0.5, 99.5])
    step = 1000 if window >= 25 else 250
    edges = np.arange(np.floor(lo / step) * step, hi + step, step)
    idx = np.digitize(ws, edges) - 1
    nb = len(edges) - 1
    valid = (idx >= 0) & (idx < nb)
    n = np.bincount(idx[valid], minlength=nb)
    keep = n >= 500
    x = ((edges[:-1] + edges[1:]) / 2)[keep]
    mean = {p: (np.bincount(idx[valid], weights=v[valid], minlength=nb) / np.maximum(n, 1))[keep]
            for p, v in miss.items()}

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 8.2), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.14))
    for p, lab, c, ls, lw in STYLE:
        a1.plot(x, mean[p], color=c, ls=ls, lw=lw, marker="o", ms=3.2, label=lab)
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a1.set_ylim(bottom=0)
    a1.set_ylabel("mean miss rate")
    a1.set_title(f"Miss rate vs working set, {ratio:g}×K cache ({ratio * k:,.0f} slots per layer) — "
                 f"{title} ({len(files)} traces)", loc="left", fontsize=11.5)
    lru, bel = mean["lru-hisparse"], mean["belady"]
    a2.axhline(0, color="#8a8a8a", ls="--", lw=1.2)
    for p, lab, c, ls, lw in STYLE:
        if p not in ("lru-hisparse", "belady"):
            a2.plot(x, (lru - mean[p]) / (lru - bel), color=c, lw=lw, marker="o", ms=3.2)
    a2.set_ylim(-0.4, 0.32)
    a2.text(x[-1], -0.385, "LFU goes below this range at small working sets", ha="right", va="bottom",
            fontsize=8, color="#555555")
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a2.set_ylabel("gap closed\n(LRU → Bélády)")
    a2.set_xlabel(f"working set: distinct tokens a layer selected in the last {window} steps")
    a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    style_axes(a1, a2)
    a1.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
    fig.text(0.01, 0.005, f"One point per (trace, decode step, layer): {valid.sum():,} in total, averaged in "
             f"{step:,}-token bins (bins with < 500 points dropped).", fontsize=7.5, color="#555555")
    fig.subplots_adjust(left=0.12, right=0.98, top=0.95, bottom=0.1)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("wrote", out)


def correlations(files, ratio, window):
    rows = []
    for f in files:
        d = np.load(f)
        ws = d[f"ws{window}"].mean(1)
        lru = roll(d[f"lru-hisparse@{ratio:g}"].mean(1), window)
        ok = ~np.isnan(ws) & ~np.isnan(lru)
        rows.append({"domain": f.parent.name, "trace": f.name,
                     "corr": float(np.corrcoef(ws[ok], lru[ok])[0, 1])})
    return rows


def example(f, ratio, window, corr, out, k=2048):
    d = np.load(f)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.22))
    for p, lab, c, ls, lw in STYLE:
        a1.plot(roll(d[f"{p}@{ratio:g}"].mean(1), window), color=c, ls=ls, lw=lw, label=lab)
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a1.set_ylim(bottom=0)
    a1.set_ylabel(f"miss rate\n({window}-step mean)")
    name = DOMAIN_NAMES.get(f.parent.name, f.parent.name)
    idx = f.stem.rsplit("_idx", 1)[-1]
    a1.set_title(f"Miss rate over decode steps (K = {k:,}, cache = {ratio:g}K)", loc="left", fontsize=11)
    ws = d[f"ws{window}"].mean(1)
    a2.plot(ws, color="#3b3b3b", lw=1.8)
    cap = ratio * k
    a2.axhline(cap, color="#8a8a8a", ls="--", lw=1.2)
    a2.text(len(ws) * 0.995, cap, f"cache size {cap:,.0f} ({ratio:g}×K)", ha="right", va="bottom",
            fontsize=9, color="#555555")
    a2.set_ylim(0, np.nanmax(ws) * 1.12)
    a2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a2.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    a2.set_ylabel(f"working set\n(last {window} steps)")
    a2.set_xlabel("decode step", labelpad=2)
    c = np.array([r["corr"] for r in corr])
    this = next(r["corr"] for r in corr if r["trace"] == f.name and r["domain"] == f.parent.name)
    a2.set_title("Working set size", loc="left", fontsize=11)
    print(f"correlation with LRU's miss rate: {this:.2f} here, median {np.median(c):.2f} over {len(c)} traces")
    style_axes(a1, a2)
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=8, frameon=False, fontsize=8.6,
               handlelength=1.8, columnspacing=1.2)
    fig.subplots_adjust(top=0.94, bottom=0.17, left=0.09, right=0.985)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--example", default="icl/qwen3-4b-thinking-2507_oracle_k2048_100k_idx0.npz",
                    help="trace for the example plot, relative to results/")
    ap.add_argument("--out", default="plots")
    ap.add_argument("--side", action="store_true", help="only the side-by-side pooled plot for all traces")
    ap.add_argument("--example-only", action="store_true",
                    help="only the example plot and the correlations (no per-domain pooled plots)")
    args = ap.parse_args()

    root, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = {d.name: sorted(d.glob("*.npz")) for d in sorted(root.iterdir()) if d.is_dir()}
    groups = {k: v for k, v in groups.items() if v}
    groups["all"] = sorted(f for v in groups.values() for f in v)
    sfx = f"ws{args.window}_{args.ratio:g}xK"
    if args.side:
        pooled_side(groups["all"], args.ratio, args.window, out / f"miss_vs_{sfx}_side.png")
        return
    for name, files in ({} if args.example_only else groups).items():
        title = "all domains" if name == "all" else DOMAIN_NAMES.get(name, name)
        pooled(files, args.ratio, args.window, title, out / f"miss_vs_{sfx}_{name}.png")

    corr = correlations(groups["all"], args.ratio, args.window)
    with open(out / f"correlation_{sfx}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(corr[0]))
        w.writeheader()
        w.writerows(corr)
    print(f"correlation of working set with LRU's miss rate ({args.window}-step window):")
    for name in list(groups):
        c = np.array([r["corr"] for r in corr if name == "all" or r["domain"] == name])
        print(f"  {name:9s} n={len(c):3d}  median {np.median(c):.2f}  25-75% {np.percentile(c, 25):.2f}-"
              f"{np.percentile(c, 75):.2f}  min {c.min():.2f}  share > 0.7: {(c > 0.7).mean():.0%}")
    example(root / args.example, args.ratio, args.window, corr, out / f"example_{sfx}.png")


if __name__ == "__main__":
    main()
