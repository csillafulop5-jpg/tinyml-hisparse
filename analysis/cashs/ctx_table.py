#!/usr/bin/env python
"""Miss rate and gap closed per context length (one trace each).

    python ctx_table.py results_ctx/traces [--out plots_ctx]
"""
import argparse
import re
from pathlib import Path

import numpy as np

LABELS = {"CASHS-rank": "CASHS-rank", "CASHS": "CASHS", "attention-recency": "Attention-Recency",
          "s3-fifo": "S3-FIFO", "arc": "ARC", "LeCar": "LeCaR", "lru-2": "LRU-2", "lfu": "LFU",
          "lru-hisparse": "LRU", "belady": "Bélády", "random": "Random"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default="plots_ctx")
    args = ap.parse_args()
    files = sorted(Path(args.results).glob("*.npz"), key=lambda f: int(re.search(r"_(\d+)k_", f.name)[1]))
    data = {re.search(r"_(\d+k)_", f.name)[1]: np.load(f) for f in files}
    ctx = list(data)
    ratios = sorted({float(k.split("@")[1]) for d in data.values() for k in d.files if "@" in k and "/" not in k})
    md = []
    for r in ratios:
        miss = {(p, c): float(data[c][f"{p}@{r:g}"].mean()) for p in LABELS for c in ctx}
        gap = {(p, c): (miss["lru-hisparse", c] - miss[p, c]) / (miss["lru-hisparse", c] - miss["belady", c])
               for p in LABELS for c in ctx}
        order = sorted(LABELS, key=lambda p: np.mean([miss[p, c] for c in ctx]))
        for what, val in (("Miss rate", miss), ("Gap closed (LRU → Bélády)", gap)):
            md += [f"\n### {what}, cache = {r:g}K (K = 2,048)\n",
                   "| Policy | " + " | ".join(ctx) + " |", "|---" * (1 + len(ctx)) + "|"]
            md += [f"| {LABELS[p]} | " + " | ".join(f"{val[p, c]:.2%}" for c in ctx) + " |" for p in order]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
