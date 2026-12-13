"""Build a seeded LongBench-v2 100k prompt order for a new cohort."""
import argparse
import csv
from pathlib import Path
from random import Random

from collect_batch import DOMAINS, MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prior-order", type=Path, help="preserve the listed prompts first, in their original order")
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer
    from collect_traces import format_longbench_prompt, prepare_prompt

    prior = {}
    if args.prior_order:
        with args.prior_order.open(encoding="utf-8-sig", newline="") as manifest:
            prior = {row["_id"]: int(row["domain_rank"])
                     for row in csv.DictReader(manifest, delimiter="\t")}
    dataset = load_dataset("THUDM/LongBench-v2", split="train")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, verbose=False)
    groups = {domain: [] for domain in DOMAINS.values()}
    for index, domain in enumerate(dataset["domain"]):
        if domain not in groups:
            continue
        example = dataset[index]
        text = format_longbench_prompt(example)
        ids = tokenizer(text, add_special_tokens=False, verbose=False).input_ids
        prompt = prepare_prompt(tokenizer, text, ids, 100000)
        tokens = tokenizer(prompt, add_special_tokens=False, verbose=False).input_ids
        if len(tokens) >= 90000:
            groups[domain].append((index, example["_id"]))

    rng = Random(args.seed)
    with args.out.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(("index", "_id", "domain", "domain_rank"))
        for domain, rows in sorted(groups.items()):
            retained = sorted((row for row in rows if row[1] in prior), key=lambda row: prior[row[1]])
            remaining = [row for row in rows if row[1] not in prior]
            rng.shuffle(remaining)
            for rank, (index, prompt_id) in enumerate(retained + remaining, 1):
                writer.writerow((index, prompt_id, domain, rank))
            print(f"{domain}: {len(rows)} eligible prompts")


if __name__ == "__main__":
    main()
