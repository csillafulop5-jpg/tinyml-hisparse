#!/usr/bin/env python3
"""Count available LongBench prompts and measure collection eligibility on CPU."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import sys


MODEL = "Qwen/Qwen3-4B-Thinking-2507"
TARGETS = (32000, 64000, 100000)
FIELDS = ["index", "_id", "domain", "sub_domain", "length"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("longbench_indices.tsv"))
    parser.add_argument("--trace-dir", type=Path, default=Path("traces"))
    parser.add_argument("--out", type=Path, default=Path("results/longbench_inventory.tsv"))
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer
    from collect_traces import format_longbench_prompt, prepare_prompt

    with args.manifest.open(encoding="utf-8-sig", newline="") as file:
        manifest = list(csv.DictReader(file, delimiter="\t"))
    if not manifest:
        parser.error(f"{args.manifest} contains no prompts")
    dataset = load_dataset("THUDM/LongBench-v2", split="train")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, verbose=False)
    columns = FIELDS + ["raw_tokens"]
    for target in TARGETS:
        columns += [f"tokens_{target // 1000}k", f"eligible_{target // 1000}k"]
    columns += ["completed_100k_k2048"]
    totals = Counter()
    breakdown = Counter()
    seen = set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for number, row in enumerate(manifest, 1):
            index = int(row["index"])
            if index in seen or not 0 <= index < len(dataset):
                parser.error(f"invalid or duplicate manifest index: {index}")
            seen.add(index)
            example = dataset[index]
            if any(row[field] != example[field] for field in FIELDS[1:]):
                parser.error(f"manifest metadata disagrees with the dataset at index {index}")
            text = format_longbench_prompt(example)
            ids = tokenizer(text, add_special_tokens=False, verbose=False).input_ids
            result = {field: row[field] for field in FIELDS}
            result["raw_tokens"] = len(ids)
            flags = {"rows": 1}
            for target in TARGETS:
                label = f"{target // 1000}k"
                prompt = prepare_prompt(tokenizer, text, ids, target)
                tokens = len(tokenizer(prompt, add_special_tokens=False, verbose=False).input_ids)
                result[f"tokens_{label}"] = tokens
                result[f"eligible_{label}"] = flags[label] = int(tokens >= 0.9 * target)
            trace = args.trace_dir / f"qwen3-4b-thinking-2507_oracle_k2048_100k_idx{index}.npz"
            result["completed_100k_k2048"] = flags["completed"] = int(
                trace.is_file() and trace.stat().st_size > 0
            )
            writer.writerow(result)
            for metric, value in flags.items():
                totals[row["domain"], metric] += value
                breakdown[row["domain"], row["sub_domain"], row["length"], metric] += value
            if number % 25 == 0:
                print(f"Checked {number}/{len(manifest)} prompts", file=sys.stderr, flush=True)

    metrics = ("rows", "32k", "64k", "100k", "completed")
    labels = (*metrics[:-1], "completed_100k_k2048")
    print("domain", *labels, sep="\t")
    for domain in sorted({row["domain"] for row in manifest}):
        print(domain, *(totals[domain, name] for name in metrics), sep="\t")
    print()
    print("domain", "sub_domain", "length", *labels, sep="\t")
    for group in sorted({key[:-1] for key in breakdown}):
        print(*group, *(breakdown[*group, name] for name in metrics), sep="\t")
    print(f"Per-prompt inventory: {args.out}")


if __name__ == "__main__":
    main()
