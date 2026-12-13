"""Collect LongBench-v2 traces on one GPU."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-4B-Thinking-2507"
DOMAINS = {
    "icl": "Long In-context Learning",
    "code": "Code Repository Understanding",
    "multidoc": "Multi-Document QA",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=ROOT / "docs/longbench_100k_order.tsv",
                        help="ordered LongBench-v2 prompt manifest")
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS),
                        help="domains to collect")
    parser.add_argument("--count", type=int, default=1, help="number of prompts per domain")
    parser.add_argument("--offset", type=int, default=0, help="skip this many prompts per domain")
    parser.add_argument("--k", type=int, nargs="+", default=[2048], help="collection K values")
    parser.add_argument("--steps", type=int, default=1000, help="decode steps (override for pilots)")
    parser.add_argument("--target-len", type=int, default=100000, help="target input length in tokens")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "traces", help="output directory")
    parser.add_argument("--dry-run", action="store_true", help="print the collection plan without running it")
    args = parser.parse_args()

    count = args.count
    domains = tuple(dict.fromkeys(args.domains))
    budgets = tuple(dict.fromkeys(args.k))
    if count < 1 or args.offset < 0 or args.steps < 1:
        parser.error("count and steps must be positive and offset nonnegative")
    if args.target_len <= 64 or min(budgets) < 1:
        parser.error("target length must be greater than 64 and K must be positive")
    if not args.dry_run and args.steps != 1000 and args.out_dir.resolve() == ROOT / "traces":
        parser.error("use a separate --out-dir for shortened runs")

    with args.manifest.open(encoding="utf-8-sig", newline="") as manifest:
        rows = list(csv.DictReader(manifest, delimiter="\t"))
    prompts = []
    for domain in domains:
        group = sorted(
            (row for row in rows if row["domain"] == DOMAINS[domain]),
            key=lambda row: int(row["domain_rank"]),
        )
        selected = group[args.offset:args.offset + count]
        if len(selected) != count:
            parser.error(f"{domain}: requested {count} prompts after offset {args.offset}, found {len(selected)}")
        prompts.extend(selected)
    if len({row["index"] for row in prompts}) != len(prompts):
        parser.error("manifest contains duplicate row indices in the selected cohort")

    length = args.target_len
    length_tag = f"{length // 1000}k" if length % 1000 == 0 else str(length)
    step_tag = "" if args.steps == 1000 else f"_s{args.steps}"
    prefix = MODEL.split("/")[-1].lower()
    out_dir = args.out_dir.resolve()
    print(f"{len(prompts)} prompts, K={budgets}, steps={args.steps}, target_len={length}",
          flush=True)
    plan = []
    for k in budgets:
        for row in prompts:
            index = row["index"]
            out = out_dir / f"{prefix}_oracle_k{k}_{length_tag}{step_tag}_idx{index}.npz"
            print(f"K={k} index={index} id={row['_id']} -> {out}", flush=True)
            plan.append((k, row, out))
    if args.dry_run:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    for k, row, out in plan:
        if out.is_file() and out.stat().st_size > 0:
            print(f"Skipping existing trace {out}", flush=True)
            continue
        with TemporaryDirectory(prefix=".collect-", dir=out_dir) as stage:
            temporary = Path(stage) / out.name
            subprocess.run([
                sys.executable, str(ROOT / "scripts/collect_traces.py"), "--model", MODEL,
                "--longbench-v2", "--index", row["index"], "--expected-id", row["_id"],
                "--target-len", str(length), "--steps", str(args.steps), "--method", "oracle",
                "--k", str(k), "--record-scores", "--prefill-chunk", "4096", "--out", str(temporary),
            ], check=True)
            if temporary.stat().st_size == 0:
                raise RuntimeError(f"Collector wrote an empty trace: {temporary}")
            temporary.replace(out)
            print(f"Completed {out}", flush=True)


if __name__ == "__main__":
    main()
