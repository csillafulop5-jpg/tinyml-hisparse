#!/usr/bin/env python
"""Plot per-step policy time and tabulate peak retained metadata from a --perf-out CSV."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hisim.performance import MEMORY_FIELDS  # noqa: E402
from my_policies.lecar_shadow import CASHS  # noqa: E402

POLICY_COLORS = {
    "attention-recency": "#d55e00",
    "s3-fifo": "#e69f00",
    "lru-2": "#cc79a7",
    "LeCar": "#0072b2",
    "lfu": "#56b4e9",
    "arc": "#009e73",
    "lru-hisparse": "#999999",
    "CASHS": "#6a3d9a",
    "CASHS-rank": "#222222",
}

CASHS_LEGEND_LABELS = {
    "CASHS rank": "CASHS-rank",
    "CASHS vote": "CASHS-vote",
    "attention-recency": "Attention-Recency",
    "s3-fifo": "S3-FIFO",
    "LeCar": "LeCaR",
    "arc": "ARC",
    "lru-2": "LRU-2",
    "lru-hisparse": "LRU",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, help="output image (default: CSV path with .png)")
    parser.add_argument("--trace", help="trace path or filename to plot")
    parser.add_argument("--capacity", type=int, help="cache capacity in trace units")
    parser.add_argument("--policies", nargs="+", help="only plot these policies")
    args = parser.parse_args()

    series = defaultdict(list)
    with args.csv.open(newline="") as file:
        for row in csv.DictReader(file):
            trace, policy, capacity, topk = row["trace"], row["policy"], int(row["capacity"]), row["topk"]
            if args.trace and args.trace not in (trace, Path(trace).name):
                continue
            if args.capacity is not None and args.capacity != capacity:
                continue
            series[trace, policy, capacity, topk].append(row)
    visible = [key for key in series if not args.policies or key[1] in args.policies]
    if not visible:
        parser.error("no performance rows match the filters")
    for rows in series.values():
        rows.sort(key=lambda row: int(row["step"]))

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        parser.exit(1, "Plotting requires matplotlib. Install it with python -m pip install matplotlib.\n")

    configurations = {(trace, capacity, topk) for trace, _, capacity, topk in visible}
    single_configuration = len(configurations) == 1
    table_height = 0.65 + 0.28 * (len(visible) + 1)
    legend_height = 0.3 if single_configuration else 0.2 * (len(visible) + len(configurations))
    fig, (ax, legend_ax, memory_ax) = plt.subplots(
        3, 1, figsize=(13, 5 + legend_height + table_height),
        height_ratios=(4, legend_height, table_height),
        layout="constrained",
    )
    fig.suptitle("Cache Access Times Per Decode Step")
    memory_rows = []
    for trace, policy, capacity, topk in visible:
        rows = series[trace, policy, capacity, topk]
        steps = [int(row["step"]) for row in rows]
        label = {"CASHS": "CASHS vote", "CASHS-rank": "CASHS rank"}.get(policy, policy)
        if not single_configuration:
            label += f" · {Path(trace).name} · {capacity} slots, K={topk}"
        ax.plot(steps, [int(row["access_ns"]) / 1e6 for row in rows], linewidth=0.65,
                color=POLICY_COLORS.get(policy), label=label)
        memory = [tuple(int(row[field]) for field in MEMORY_FIELDS) for row in rows]
        peak = max(memory, key=sum)
        memory_rows.append([label, *(f"{value / 2**20:,.3f}" for value in (sum(peak), *peak))])
    plotted_sums = set()
    for trace, policy, capacity, topk in visible:
        configuration = (trace, capacity, topk)
        if policy not in ("CASHS", "CASHS-rank") or configuration in plotted_sums:
            continue
        components = [series.get((trace, name, capacity, topk)) for name in CASHS]
        # Older CASHS measurements used ARC before the ensemble switched to ARC-prio.
        if "arc-prio" in CASHS and components[CASHS.index("arc-prio")] is None:
            components[CASHS.index("arc-prio")] = series.get((trace, "arc", capacity, topk))
        if any(rows is None for rows in components):
            continue
        steps = [row["step"] for row in series[trace, policy, capacity, topk]]
        if any([row["step"] for row in rows] != steps for rows in components):
            continue
        summed_ms = [sum(int(row["access_ns"]) for row in step_rows) / 1e6
                     for step_rows in zip(*components)]
        label = "CASHS component sum"
        if not single_configuration:
            label += f" · {Path(trace).name} · {capacity} slots, K={topk}"
        ax.plot([int(step) for step in steps], summed_ms, linestyle=(0, (1.5, 0.55)),
                color="#8c8c8c", linewidth=0.85, label=label)
        plotted_sums.add(configuration)
    ax.set_ylabel("Policy access time (ms)")
    ax.set_xlabel("Decode step (zero-based)")
    ax.grid(alpha=0.2)
    memory_ax.set_axis_off()
    memory_ax.set_title("Peak retained metadata (MiB)", loc="left")
    policy_width = 0.25 if single_configuration else 0.52
    table = memory_ax.table(
        cellText=memory_rows,
        colLabels=("Policy", "Total", "Residency", "Priority / queues", "Expert weights / losses", "Other"),
        colWidths=(policy_width, *((1 - policy_width) / 5,) * 5), bbox=(0, 0, 1, 1),
        cellLoc="right",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#e0e0e0")
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_facecolor("#eeeeee")
            cell.set_text_props(weight="bold")
        if column == 0:
            cell.set_text_props(ha="left")

    out = args.out or args.csv.with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    handles, labels = ax.get_legend_handles_labels()
    if single_configuration and set(CASHS_LEGEND_LABELS).issubset(labels):
        handles_by_label = dict(zip(labels, handles))
        ordered_labels = CASHS_LEGEND_LABELS.copy()
        if "CASHS component sum" in handles_by_label:
            ordered_labels["CASHS component sum"] = "CASHS component sum"
        handles = [handles_by_label[label] for label in ordered_labels]
        labels = list(ordered_labels.values())
    legend_ax.set_axis_off()
    legend_ax.legend(handles, labels, loc="center", fontsize=8, frameon=False,
                     ncols=len(labels) if single_configuration else 1)
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
