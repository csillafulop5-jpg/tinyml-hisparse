"""Collect reusable policy results and access diagnostics; see docs/EVALUATION.md."""
import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import tempfile
import errno
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hisim import POLICIES, Trace, simulate
from scripts.bench import load_policy_files


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    # Preserve the previous checkpoint until a complete replacement is ready.
    # Windows readers/scanners can briefly prevent opening or replacing files.
    for attempt in range(5):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', newline='', encoding='utf-8',
                    dir=path.parent, prefix='.csv-', suffix='.tmp', delete=False) as f:
                temporary = Path(f.name)
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temporary, path)
            return
        except OSError as exc:
            if (os.name != 'nt' or exc.errno not in
                    (errno.EINVAL, errno.EACCES, errno.EPERM) or attempt == 4):
                raise
            time.sleep(0.25 * 2 ** attempt)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def diagnostics(trace, window=100, prefix=128, recent=2048):
    """Group-averaged overlap and pooled observed inter-access gaps per layer.

    Last accesses are maintained across windows. Gaps omit first observations and
    never-returned tokens; they are descriptive, not an uncensored reuse forecast.
    """
    rows = []
    for layer in range(trace.num_layers):
        overlap = []
        hist = np.zeros(trace.num_steps + 1, dtype=np.int64)
        selected_count = start_count = recent_count = 0
        working_sets = []
        for group in range(trace.num_groups):
            last = np.full(trace.num_units, -1, dtype=np.int64)
            previous = np.array([], dtype=np.int32)
            block = []
            for t in range(trace.num_steps):
                ids = trace.selected[t, layer, group]
                ids = np.unique(ids[ids >= 0])
                if t and len(ids):
                    overlap.append(np.intersect1d(ids, previous, assume_unique=True).size / len(ids))
                seen = last[ids] >= 0
                if seen.any():
                    hist += np.bincount(t - last[ids[seen]], minlength=trace.num_steps + 1)
                last[ids] = t
                selected_count += len(ids)
                positions = ids * trace.unit_size
                start_count += int((positions < prefix).sum())
                recent_count += int((positions >= max(0, trace.prompt_len + t - recent + 1)).sum())
                previous = ids
                block.append(ids)
                if (t + 1) % window == 0 or t + 1 == trace.num_steps:
                    # Exclude partial windows so working-set sizes are comparable.
                    if len(block) == window:
                        working_sets.append(len(np.unique(np.concatenate(block))))
                    block = []
        total = hist.sum()
        rows.append(dict(layer=layer,
            adjacent_overlap=float(np.mean(overlap)) if overlap else '',
            observed_gap_mean=float(np.dot(hist, np.arange(len(hist))) / total) if total else '',
            observed_gap_median=int(np.searchsorted(np.cumsum(hist), total / 2)) if total else '',
            observed_gap_gt1_fraction=float(hist[2:].sum() / total) if total else '',
            observed_gap_count=int(total),
            working_set_window=window,
            working_set_mean=float(np.mean(working_sets)) if working_sets else '',
            prefix_fraction=start_count / max(selected_count, 1),
            recent_fraction=recent_count / max(selected_count, 1)))
    return rows


def result_rows(result, window):
    """Summarize a continuous replay, without resetting cache at window boundaries."""
    for layer in range(result.misses.shape[1]):
        for start, stop in [(-1, result.misses.shape[0])] + [
                (s, min(s + window, result.misses.shape[0]))
                for s in range(0, result.misses.shape[0], window)]:
            m = result.misses[max(start, 0):stop, layer]
            c = result.counts[max(start, 0):stop, layer]
            valid = c > 0
            yield dict(layer=layer, start=start, stop=stop,
                       mean_step_miss=float(np.mean(m[valid] / c[valid])) if valid.any() else '',
                       valid_steps=int(valid.sum()),
                       misses=int(m.sum()), selections=int(c.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, epilog='Consolidated interface: evaluate.py run|submit|report|demo --help. Legacy flags above remain supported.')
    ap.add_argument('--traces', nargs='+', default=['traces/*_k2048_100k_*.npz'])
    ap.add_argument('--policies', nargs='+', help='default: every registered policy; baselines always included')
    ap.add_argument('--no-baselines', action='store_true', help='Run only explicitly selected policies; save metrics without baseline-dependent HTML report')
    ap.add_argument('--policy-file', nargs='*', default=[])
    ap.add_argument('--ratios', nargs='+', type=float, default=[1, 2, 4])
    ap.add_argument('--topk', type=int)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--window', type=int, default=100)
    ap.add_argument('--prefix', type=int, default=128, help='prefix region in tokens')
    ap.add_argument('--recent', type=int, default=2048, help='recent region in tokens, including current token')
    ap.add_argument('--out', default='results/evaluation_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    args = ap.parse_args()
    if min(args.window, args.prefix, args.recent) <= 0 or any(not np.isfinite(r) or r < 1 for r in args.ratios):
        ap.error('window/regions must be positive; ratios must be finite and >= 1')
    paths = sorted({str(Path(p).resolve()) for pattern in args.traces for p in glob.glob(pattern)})
    for pattern in args.traces:
        if not glob.glob(pattern):
            ap.error(f'trace pattern matched nothing: {pattern}')
    if not paths:
        ap.error('no traces matched')
    plugins = load_policy_files(args.policy_file)
    if args.no_baselines and not args.policies:
        ap.error('--no-baselines requires --policies')
    policies = list(dict.fromkeys(([] if args.no_baselines else ['lru-hisparse', 'belady']) + (args.policies or sorted(POLICIES))))
    if set(policies) - POLICIES.keys():
        ap.error(f'unknown policies: {set(policies) - POLICIES.keys()}')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    sources = sorted(set(list((ROOT / 'hisim').glob('*.py')) + list((ROOT / 'scripts').glob('*.py')) + plugins))
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    manifest = dict(created=datetime.now(timezone.utc).isoformat(), args=vars(args),
        python=platform.python_version(), numpy=np.__version__, git_commit=git.stdout.strip(),
        policies=policies, policy_environment={k: v for k, v in os.environ.items()
            if k.startswith(('ATTENTION_', 'RECENCY_'))},
        source_sha256={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        traces=[], status='running')
    def save_manifest():
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    save_manifest()
    metrics, accesses = [], []
    for i, path in enumerate(paths):
        trace = Trace.load(path, with_scores=any(POLICIES[p].needs_scores for p in policies))
        if args.topk is not None:
            if not 0 < args.topk <= trace.k:
                raise ValueError('--topk must be positive and <= collected K')
            trace.selected = trace.selected[..., :args.topk]
            if trace.scores is not None:
                trace.scores = trace.scores[..., :args.topk]
        config = trace.meta.get('args', {})
        cohort = dict(model=trace.meta.get('model', 'unknown'), method=trace.meta.get('method', 'unknown'),
            topk=trace.k, context=config.get('target_len', trace.prompt_len), steps=trace.num_steps,
            groups=trace.num_groups, layers=trace.num_layers, unit_size=trace.unit_size,
            sparse=trace.meta.get('apply_sparse', False), yarn=config.get('yarn', 0))
        common = dict(trace_id=f'trace{i:03}', trace=Path(path).name,
            cohort=json.dumps(cohort, sort_keys=True), domain=trace.meta.get('domain', 'unknown'))
        manifest['traces'].append(dict(**common, path=path, bytes=Path(path).stat().st_size,
            mtime_ns=Path(path).stat().st_mtime_ns, meta=trace.meta, prompt_len=trace.prompt_len))
        save_manifest()
        print(f'[{i+1}/{len(paths)}] {Path(path).name}: access diagnostics', flush=True)
        accesses.extend(dict(**common, **row) for row in diagnostics(trace, args.window, args.prefix, args.recent))
        write_csv(out / 'access.csv', accesses)
        for ratio in sorted(set(args.ratios)):
            capacity = round(ratio * trace.k)
            for policy in policies:
                print(f'  {policy} @ {ratio:g}xK', flush=True)
                result = simulate(trace, policy, capacity, seed=args.seed)
                np.savez_compressed(out / f'{common["trace_id"]}_{policies.index(policy):02}_{ratio:g}.npz',
                    misses=result.misses, counts=result.counts)
                metrics.extend(dict(**common, policy=policy, ratio=ratio, capacity=capacity, **row)
                               for row in result_rows(result, args.window))
                write_csv(out / 'metrics.csv', metrics)
    manifest['status'] = 'complete'
    save_manifest()
    if args.no_baselines:
        print(f'Complete. Metrics: {out / "metrics.csv"}; baseline-dependent report omitted.', flush=True)
        return
    from scripts.analyze_evaluation import analyze
    analyze(out)
    print(f'Report: {out / "report.html"}', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] in ('run', 'report', 'submit', 'task', 'demo'):
        from scripts.experiment_cli import main as experiment_main
        experiment_main()
    else:
        main()
