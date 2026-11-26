#!/usr/bin/env python3
"""List original LongBench-v2 row indices for the task types of rows 0, 2, and 7."""

import argparse
import csv
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors", type=int, nargs="+", default=[0, 2, 7])
    parser.add_argument("--match", choices=["domain", "sub_domain"], default="domain",
                        help="match broad domains or the anchors' exact subdomains")
    args = parser.parse_args()

    from datasets import load_dataset

    dataset = load_dataset("THUDM/LongBench-v2", split="train")
    for index in args.anchors:
        if not 0 <= index < len(dataset):
            parser.error(f"anchor {index} must be between 0 and {len(dataset) - 1}")

    # Drop the large context strings before iterating over the dataset.
    metadata = dataset.select_columns(["_id", "domain", "sub_domain", "length"])
    fields = ("domain",) if args.match == "domain" else ("domain", "sub_domain")
    anchor_groups = {tuple(metadata[index][field] for field in fields) for index in args.anchors}

    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["index", "_id", "domain", "sub_domain", "length"])
    for index, row in enumerate(metadata):
        if tuple(row[field] for field in fields) in anchor_groups:
            writer.writerow([index, row["_id"], row["domain"], row["sub_domain"], row["length"]])


if __name__ == "__main__":
    main()
