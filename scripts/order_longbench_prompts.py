#!/usr/bin/env python3
"""Freeze a seeded 100k prompt order while retaining completed traces first."""

import argparse
import csv
from pathlib import Path
from random import Random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("results/longbench_inventory.tsv"))
    parser.add_argument("--out", type=Path, default=Path("longbench_100k_order.tsv"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with args.inventory.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        fields = reader.fieldnames
        eligible = [row for row in reader if row["eligible_100k"] == "1"]
    if not eligible:
        parser.error("inventory contains no eligible 100k prompts")

    rng = Random(args.seed)
    with args.out.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[*fields, "domain_rank", "order_seed"],
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for domain in sorted({row["domain"] for row in eligible}):
            rows = sorted((row for row in eligible if row["domain"] == domain),
                          key=lambda row: int(row["index"]))
            completed = [row for row in rows if row["completed_100k_k2048"] == "1"]
            remaining = [row for row in rows if row["completed_100k_k2048"] == "0"]
            rng.shuffle(completed)
            rng.shuffle(remaining)
            for rank, row in enumerate(completed + remaining, 1):
                writer.writerow(dict(row, domain_rank=rank, order_seed=args.seed))
            print(f"{domain}: {len(completed)} completed + {len(remaining)} uncollected")
    print(f"Saved collection order to {args.out}")


if __name__ == "__main__":
    main()
