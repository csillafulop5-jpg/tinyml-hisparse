
"""Sweep attention-recency hyperparameters and rank by 2xK miss rate.

Examples:
    python scripts/sweep_attention.py --steps 200
    python scripts/sweep_attention.py --steps 1000
    python scripts/sweep_attention.py --full
"""

import argparse
import csv
import itertools
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "scripts" / "bench.py"


def parse_average(output, policy):
    """Extract 1xK, 2xK, 4xK and gap closed from AVERAGE table."""
    match = re.search(
        r"AVERAGE over \d+ traces\s*\n(.*?)(?=\n\s*\n|\Z)",
        output,
        flags=re.DOTALL,
    )
    if not match:
        raise ValueError("Could not find AVERAGE table in benchmark output")

    for line in match.group(1).splitlines():
        fields = line.split()
        if fields and fields[0] == policy:
            percentages = re.findall(r"(-?\d+(?:\.\d+)?)%", line)
            if len(percentages) < 5:
                raise ValueError(f"Cannot parse policy row: {line}")
            # Fields: 1xK, 2xK, 4xK, removes, gap closed
            return {
                "miss_1x": float(percentages[0]),
                "miss_2x": float(percentages[1]),
                "miss_4x": float(percentages[2]),
                "gap_closed": float(percentages[4]),
            }

    raise ValueError(f"Policy {policy!r} not found in AVERAGE table")


def run_benchmark(alpha, decay, tau, steps, full, log_path):
    env = os.environ.copy()
    env["ATTENTION_ALPHA"] = str(alpha)
    env["ATTENTION_DECAY"] = str(decay)
    env["RECENCY_TAU"] = str(tau)

    cmd = [
        sys.executable,
        str(BENCH),
        "--add",
        "attention-recency",
    ]

    if full:
        cmd += ["--suite", "all"]

    if steps is not None:
        cmd += ["--steps", str(steps)]

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"alpha={alpha}, decay={decay}, tau={tau}\n")
        log.write("Command: " + " ".join(cmd) + "\n\n")
        log.flush()

        result = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )

    output = log_path.read_text(encoding="utf-8")

    if result.returncode != 0:
        raise RuntimeError(
            f"Benchmark exited with code {result.returncode}. "
            f"See {log_path}"
        )

    metrics = parse_average(output, "attention-recency")
    baseline = parse_average(output, "lru-hisparse")

    return metrics, baseline


def write_summary(rows, destination, steps, full):
    ranked = sorted(rows, key=lambda r: r["miss_2x"])

    with destination.open("w", encoding="utf-8") as f:
        f.write("ATTENTION + RECENCY HYPERPARAMETER SWEEP\n")
        f.write("=" * 86 + "\n")
        f.write(f"Steps: {steps if steps is not None else 'all'}\n")
        f.write(f"Suite: {'all' if full else 'small'}\n")
        f.write(f"Successful configurations: {len(ranked)}\n")
        f.write("Ranking: lowest average 2xK miss rate\n\n")

        f.write(
            f"{'Rank':<6} {'Alpha':<8} {'Decay':<9} {'Tau':<7}"
            f"{'1xK':>9} {'2xK':>9} {'4xK':>9} {'Gap':>10}\n"
        )
        f.write("-" * 86 + "\n")

        for rank, r in enumerate(ranked, start=1):
            f.write(
                f"{rank:<6} {r['alpha']:<8} {r['decay']:<9}"
                f" {r['tau']:<7}"
                f"{r['miss_1x']:>8.2f}%"
                f"{r['miss_2x']:>8.2f}%"
                f"{r['miss_4x']:>8.2f}%"
                f"{r['gap_closed']:>9.2f}%\n"
            )

        if ranked:
            best = ranked[0]
            f.write("\nBEST CONFIGURATION\n")
            f.write("-" * 40 + "\n")
            f.write(f"Alpha: {best['alpha']}\n")
            f.write(f"Decay: {best['decay']}\n")
            f.write(f"Tau: {best['tau']}\n")
            f.write(f"2xK miss rate: {best['miss_2x']:.2f}%\n")
            f.write(f"Gap closed: {best['gap_closed']:.2f}%\n")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use --suite all (all available traces)",
    )
    parser.add_argument(
        "--alphas", nargs="+", type=float,
        default=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    parser.add_argument(
        "--decays", nargs="+", type=float,
        default=[0.99],
    )
    parser.add_argument(
        "--taus", nargs="+", type=float,
        default=[20, 50, 100],
    )
    args = parser.parse_args()

    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "results" / f"attention_sweep_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = list(itertools.product(
        args.alphas, args.decays, args.taus
    ))

    print(f"Running {len(configs)} configurations")
    print(f"Results directory: {out_dir}", flush=True)

    rows = []
    failures = []

    for index, (alpha, decay, tau) in enumerate(configs, start=1):
        name = f"a{alpha}_d{decay}_tau{tau}"
        log_path = out_dir / f"{name}.txt"

        print(
            f"\n[{index}/{len(configs)}] "
            f"alpha={alpha}, decay={decay}, tau={tau}",
            flush=True,
        )

        try:
            metrics, baseline = run_benchmark(
                alpha, decay, tau,
                args.steps, args.full, log_path
            )

            row = {
                "alpha": alpha,
                "decay": decay,
                "tau": tau,
                **metrics,
                "lru_2x": baseline["miss_2x"],
                "log_file": log_path.name,
            }
            rows.append(row)

            print(
                f"  2xK miss rate: {metrics['miss_2x']:.2f}% "
                f"(LRU: {baseline['miss_2x']:.2f}%)",
                flush=True,
            )

        except Exception as exc:
            failures.append(f"{name}: {exc}")
            print(f"  FAILED: {exc}", flush=True)

        # Save partial results after every configuration.
        if rows:
            csv_path = out_dir / "results.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(rows[0].keys())
                )
                writer.writeheader()
                writer.writerows(rows)

            write_summary(
                rows, out_dir / "ranked_summary.txt",
                args.steps, args.full
            )

    if failures:
        (out_dir / "failures.txt").write_text(
            "\n".join(failures), encoding="utf-8"
        )

    print("\n" + "=" * 60)
    print(f"Completed: {len(rows)}/{len(configs)} configurations")

    if rows:
        best = min(rows, key=lambda r: r["miss_2x"])
        print(
            f"BEST: alpha={best['alpha']}, "
            f"decay={best['decay']}, tau={best['tau']}"
        )
        print(f"2xK miss rate: {best['miss_2x']:.2f}%")
        print(f"Gap closed: {best['gap_closed']:.2f}%")
        print(f"\nRanked results: {out_dir / 'ranked_summary.txt'}")
        print(f"CSV: {out_dir / 'results.csv'}")

    if failures:
        print(f"Failures: {out_dir / 'failures.txt'}")


if __name__ == "__main__":
    main()
