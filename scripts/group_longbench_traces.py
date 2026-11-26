#!/usr/bin/env python3
"""Write one list of finalized LongBench trace paths per domain."""

import argparse
import csv
import re
from pathlib import Path


DOMAINS = {
    "Long In-context Learning": "icl",
    "Code Repository Understanding": "code",
    "Multi-Document QA": "multidoc",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("longbench_indices.tsv"))
    parser.add_argument("--trace-dir", type=Path, default=Path("traces"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/longbench_lists"))
    parser.add_argument("--k", type=int, default=2048)
    parser.add_argument("--length", type=int, default=100000)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()

    with args.manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = {int(row["index"]): row["domain"] for row in csv.DictReader(file, delimiter="\t")}

    length = f"{args.length // 1000}k" if args.length % 1000 == 0 else str(args.length)
    step_tag = "" if args.steps == 1000 else f"_steps{args.steps}"
    pattern = re.compile(rf"qwen3-4b-thinking-2507_oracle_k{args.k}_{length}{step_tag}_idx(\d+)\.npz")
    groups = {alias: [] for alias in DOMAINS.values()}
    for path in sorted(args.trace_dir.iterdir()):
        match = pattern.fullmatch(path.name)
        if not match or not path.is_file() or path.stat().st_size == 0:
            continue
        index = int(match[1])
        if index not in rows:
            parser.error(f"row {index} in {path} is missing from {args.manifest}")
        domain = rows[index]
        if domain in DOMAINS:
            groups[DOMAINS[domain]].append((index, path))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for alias, traces in groups.items():
        output = args.out_dir / f"{alias}_k{args.k}_{length}{step_tag}.txt"
        output.write_text("".join(f"{path.resolve().as_posix()}\n" for _, path in sorted(traces)),
                          encoding="utf-8")
        print(f"{alias}: {len(traces)} traces -> {output}")


if __name__ == "__main__":
    main()
