#!/usr/bin/env python
"""One-command benchmark: replay every trace in traces/ under a set of cache policies.

    python scripts/bench.py                          # small: the 100k traces (paper setting), LRU + Belady
    python scripts/bench.py --suite all              # every trace in traces/ (adds the 16k-128k sweep)
    python scripts/bench.py --suite long             # the long-decode traces (_steps<STEPS>, e.g. 5,000 steps)
    python scripts/bench.py --add lfu my-policy      # LRU + Belady + extra policies
    python scripts/bench.py --all-policies           # every registered policy
    python scripts/bench.py --steps 200              # replay only the first 200 decode steps (quicker)
    python scripts/bench.py --topk 512               # smaller Top-K: keep each step's 512 best-scored ids
    python scripts/bench.py --list                   # show available traces and policies

Your own policies: put a .py file in my_policies/ (see my_policies/_template.py). Every file
there not starting with "_" is imported automatically, so its @register("name") policies
can be used with --add name. You can also load a file from anywhere with --policy-file.

Metrics (per trace and averaged over traces):
  miss @ r x K   mean per-step miss rate with a cache of r x K slots (the paper's metric)
  removes        fraction of the 1 x K (no reuse) misses removed at 2 x K
  gap closed     how far a policy gets from LRU toward Belady at 2 x K:
                 (LRU - policy) / (LRU - Belady); 0% = as good as LRU, 100% = optimal
Every run is also saved to results/bench_<suite>_<time>.csv (summarize.py can read it).
"""

import argparse
import csv
import glob
import importlib.util
import multiprocessing as mp
import os
import queue
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hisim import POLICIES, Trace, simulate  # noqa: E402
from hisim.performance import performance_rows, write_performance  # noqa: E402

BASELINES = ["lru-hisparse", "belady"]
SUITES = {"small": "traces/*_k2048_100k_*.npz", "all": "traces/*_k2048_*.npz",   # K=2048 only: never average
          "long": "traces/*_k2048_*.npz"}                                  # use --traces for other K values
LONG = re.compile(r"_s(?:teps)?\d+_idx")  # long-decode traces: only in the "long" suite, never mixed into small / all


# ---------------------------------------------------------------- policy plugins
def load_policy_files(extra_files=()):
    files = sorted(p for p in (ROOT / "my_policies").glob("*.py") if not p.name.startswith("_"))
    files += [Path(f) for f in extra_files]
    for f in files:
        spec = importlib.util.spec_from_file_location(f"user_policy_{f.stem}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # its @register(...) calls add to POLICIES
    return files


# ---------------------------------------------------------------- one trace (runs in a worker)
def run_trace(path, policies, ratios, steps, layers, seed, policy_files, progress=None, topk=None, profile=False):
    load_policy_files(policy_files)  # workers start fresh, so register user policies again
    need_scores = any(POLICIES[p].needs_scores for p in policies)
    tr = Trace.load(path, with_scores=need_scores)
    if steps:
        tr = tr.slice_steps(0, steps)
    if topk:
        # selections are sorted by score (best first), so the first `topk` ids are exactly
        # the Top-`topk` selection; a larger K than the trace was collected with is impossible
        if topk > tr.k:
            raise ValueError(f"--topk {topk} > trace K {tr.k} ({path}); collect a new trace")
        tr.selected = tr.selected[..., :topk]
        if tr.scores is not None:
            tr.scores = tr.scores[..., :topk]
    lay = parse_layers(layers, tr.num_layers)
    rows, perf_rows, t0 = [], [], time.time()
    short = re.split(r"_k\d+_", Path(path).stem)[-1]  # e.g. 100k_idx0
    for r in ratios:
        cap = int(round(r * tr.k))
        for p in policies:
            res = simulate(tr, p, cap, layers=lay, seed=seed, profile=profile)
            if profile:
                perf_rows.extend(performance_rows(res, path, tr.k))
            rows.append(dict(trace=Path(path).name, policy=p, capacity=cap, ratio=r,
                             topk=tr.k, mean_step_miss=res.mean_step_miss_rate(0, lay),
                             overall_miss=res.overall_miss_rate(0, lay), steps=tr.num_steps,
                             layers=layers or "all"))
            if progress is not None:
                progress.put(f"{p} {r:g}xK {short}")
    return path, rows, time.time() - t0, tr.prompt_len, perf_rows


class Status:
    """Progress: one short line updated in place on a terminal (every second), plain lines
    every 5 s when redirected. Example:
        [####......] 45/112  1:30, ~5:32 left  arc 2xK 100k_idx0
    """

    EVERY = 1.0        # seconds between refreshes on a terminal
    EVERY_FILE = 5.0   # when output is redirected to a file, print a line every 5 s instead

    def __init__(self, total, t0):
        self.total, self.done, self.t0, self.last = total, 0, t0, "starting..."
        self.tty = sys.stdout.isatty()
        self.shown, self.shown_done = 0.0, -1
        self.draw(force=True)

    @staticmethod
    def _clock(sec):
        m, s = divmod(int(sec), 60)
        return f"{m}:{s:02d}"

    def line(self):
        el = time.time() - self.t0
        eta = self._clock(el / self.done * (self.total - self.done)) if self.done else "?"
        n = int(10 * self.done / self.total)
        text = f"[{'#' * n}{'.' * (10 - n)}] {self.done}/{self.total}  {self._clock(el)}, ~{eta} left  {self.last}"
        if self.tty:  # safety net for very narrow terminals: a wrapped line can't be redrawn in place
            text = text[: shutil.get_terminal_size().columns - 1]
        return text

    def draw(self, force=False):
        if not force and time.time() - self.shown < (self.EVERY if self.tty else self.EVERY_FILE):
            return
        self.shown, self.shown_done = time.time(), self.done
        if self.tty:
            print("\r\033[K" + self.line(), end="", flush=True)
        else:
            print(self.line(), flush=True)

    def tick(self, msg):
        self.done, self.last = self.done + 1, msg
        self.draw()

    def log(self, msg):  # a permanent line above the progress line
        print(("\r\033[K" if self.tty else "") + msg, flush=True)
        if self.tty:
            self.draw(force=True)

    def finish(self):
        if self.tty:
            print("\r\033[K" + self.line(), flush=True)
        elif self.shown_done != self.done:  # don't repeat a line that was just printed
            print(self.line(), flush=True)


def parse_layers(s, L):
    if not s:
        return None
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return sorted(x for x in out if x < L)


# ---------------------------------------------------------------- reporting
def pct(x):
    return f"{x * 100:5.1f}%" if x is not None else "    - "


def print_table(title, miss, policies, ratios):
    """miss[(policy, ratio)] -> miss rate."""
    lru, bel = miss.get(("lru-hisparse", 2.0)), miss.get(("belady", 2.0))
    r1 = miss.get(("lru-hisparse", 1.0))
    cols = [f"{r:g}xK" for r in ratios]
    hdr = f"  {'policy':<16}" + "".join(f"{c:>8}" for c in cols) + f"{'removes':>10}{'gap closed':>12}"
    print(f"\n{title}\n{hdr}\n  " + "-" * (len(hdr) - 2))
    for p in policies:
        m2 = miss.get((p, 2.0))
        rem = 1 - m2 / r1 if (m2 is not None and r1) else None
        gap = (lru - m2) / (lru - bel) if None not in (m2, lru, bel) and lru > bel else None
        tag = "  (offline bound)" if POLICIES[p].offline else ""
        print(f"  {p:<16}" + "".join(f"{pct(miss.get((p, r))):>8}" for r in ratios)
              + f"{pct(rem):>10}{pct(gap):>12}{tag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=SUITES, default="small",
                    help="small = the 100k-context traces (the paper's setting); all = every 1,000-step trace; "
                         "long = the long-decode (_steps<STEPS>) traces")
    ap.add_argument("--steps", type=int, help="only replay the first N decode steps (default: all)")
    ap.add_argument("--add", nargs="+", default=[], metavar="POLICY",
                    help="policies to run in addition to lru-hisparse and belady")
    ap.add_argument("--all-policies", action="store_true", help="run every registered policy")
    ap.add_argument("--policy-file", nargs="+", default=[], help="extra .py files that register policies")
    ap.add_argument("--traces", nargs="+", help="trace files or globs (overrides --suite)")
    ap.add_argument("--ratios", nargs="+", type=float, default=[1.0, 2.0, 4.0], help="cache size / K")
    ap.add_argument("--topk", type=int, help="truncate selections to the top N per step (N <= trace K)")
    ap.add_argument("--layers", default="", help="only these layers, e.g. '2-35'")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="traces in parallel")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-csv", action="store_true", help="don't save results/bench_*.csv")
    ap.add_argument("--out", help="save the CSV here instead of results/bench_<suite>_<time>.csv")
    ap.add_argument("--list", action="store_true", help="list traces and policies, then exit")
    ap.add_argument("--perf-out", help="save per-step policy timing and metadata bytes to this CSV")
    args = ap.parse_args()
    os.chdir(ROOT)

    loaded = load_policy_files(args.policy_file)
    pats = args.traces or [SUITES[args.suite]]
    traces = sorted({f for pat in pats for f in (glob.glob(pat) or ([pat] if Path(pat).exists() else []))})
    if not args.traces:
        want_long = args.suite == "long"
        traces = [t for t in traces if bool(LONG.search(Path(t).name)) == want_long]

    if args.list:
        print("traces:")
        for t in traces:
            print(f"  {t}  ({Path(t).stat().st_size / 1e6:.0f} MB)")
        print("policies:")
        for name, cls in sorted(POLICIES.items()):
            flags = [f for f, on in (("offline", cls.offline), ("needs scores", cls.needs_scores)) if on]
            print(f"  {name:<16}{', '.join(flags)}")
        if loaded:
            print("loaded policy files:", ", ".join(str(f.relative_to(ROOT) if f.is_relative_to(ROOT) else f)
                                                    for f in loaded))
        return

    if not traces:
        sys.exit("no traces found. Put .npz files in traces/ (or pass --traces), see README.md.")
    policies = sorted(POLICIES) if args.all_policies else list(dict.fromkeys(BASELINES + args.add))
    unknown = [p for p in policies if p not in POLICIES]
    if unknown:
        sys.exit(f"unknown policy {unknown}. Available: {sorted(POLICIES)}\n"
                 f"(is your file in my_policies/ and does it use @register(\"name\")?)")
    # order: LRU first, Belady last, the rest in between
    policies = sorted(policies, key=lambda p: (p != "lru-hisparse", POLICIES[p].offline, p))
    ratios = sorted(set(args.ratios) | {1.0, 2.0})  # 1x and 2x are needed for removes / gap closed
    steps = args.steps

    print(f"suite={args.suite if not args.traces else 'custom'} steps={steps or 'all'} traces={len(traces)} policies={policies} "
          f"ratios={ratios} topk={args.topk or 'trace'} jobs={args.jobs}")
    results, t0 = {}, time.time()
    status = Status(len(traces) * len(ratios) * len(policies), t0)
    with mp.Manager() as mgr, ProcessPoolExecutor(max_workers=args.jobs) as ex:
        progress = mgr.Queue()
        futs = {ex.submit(run_trace, t, policies, ratios, steps, args.layers, args.seed, args.policy_file,
                          progress, args.topk, bool(args.perf_out)) for t in traces}
        while futs:
            try:  # one message per finished (policy, ratio) run
                status.tick(progress.get(timeout=1.0))
            except queue.Empty:
                status.draw()  # keep the clock moving
            for f in [f for f in futs if f.done()]:
                futs.remove(f)
                path, rows, dt, plen, perf_rows = f.result()
                results[path] = (rows, plen, perf_rows)
                status.log(f"  done: {Path(path).name}  ({dt:.0f}s)")
        while not progress.empty():
            status.tick(progress.get())
    status.finish()

    all_rows = []
    for path in traces:  # stable order
        rows, plen, _ = results[path]
        all_rows += rows
        miss = {(r["policy"], r["ratio"]): r["mean_step_miss"] for r in rows}
        print_table(f"{Path(path).stem}   (prompt {plen:,} tokens, {rows[0]['steps']} steps)",
                    miss, policies, ratios)

    if len(traces) > 1:
        avg = {}
        for key in {(r["policy"], r["ratio"]) for r in all_rows}:
            vals = [r["mean_step_miss"] for r in all_rows if (r["policy"], r["ratio"]) == key]
            avg[key] = sum(vals) / len(vals)
        print_table(f"AVERAGE over {len(traces)} traces", avg, policies, ratios)
    if steps and steps < 1000:
        print(f"\nnote: only {steps} steps. Cold-start misses weigh more, so absolute miss rates are higher than "
              "with all 1000 steps.\nCompare policies against each other (gap closed).")

    if args.perf_out:
        write_performance(args.perf_out, (row for path in traces for row in results[path][2]))
        print(f"saved performance metrics to {args.perf_out}")

    if not args.no_csv:
        out = Path(args.out).resolve() if args.out else \
            ROOT / "results" / f"bench_{args.suite}{f'_k{args.topk}' if args.topk else ''}_{datetime.now():%Y%m%d_%H%M%S}.csv"
        out.parent.mkdir(exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nsaved {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}   (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
