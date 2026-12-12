"""Policy-independent rank/reuse pilot; one full trace per invocation."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hisim.trace import Trace


def measure(selected, scores, horizons=(1, 5, 10, 50), buckets=10):
    """Use a common, fully observed origin window for every horizon.

    Reverse next-access lookup excludes the current access. Bucket 0 is
    highest attention; ties retain recorded order. Aggregate each layer
    separately so downstream analysis can average layers then prompts.
    """
    steps, k = selected.shape
    stop = steps - max(horizons)
    if stop <= 0:
        raise ValueError('Trace shorter than observation horizon')
    next_access = np.full(int(selected.max()) + 1, steps + max(horizons), dtype=np.int32)
    counts = np.zeros(buckets, dtype=np.int64)
    hits = np.zeros((len(horizons), buckets), dtype=np.int64)
    for t in range(steps - 1, -1, -1):
        valid = selected[t] >= 0
        ids = selected[t, valid]
        values = scores[t, valid]
        if len(np.unique(ids)) != len(ids) or not np.isfinite(values).all():
            raise ValueError('Duplicate selected IDs or nonfinite scores')
        order = np.argsort(-values, kind='stable')
        ids = ids[order]
        if t < stop:
            bucket = np.arange(len(ids)) * buckets // len(ids) if len(ids) else np.array([], dtype=int)
            counts += np.bincount(bucket, minlength=buckets)
            distance = next_access[ids] - t
            for i, horizon in enumerate(horizons):
                hits[i] += np.bincount(bucket[distance <= horizon], minlength=buckets)
        next_access[ids] = t
    return counts, hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', required=True)
    parser.add_argument('--domain', required=True, choices=['code', 'icl', 'multidoc'])
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    trace = Trace.load(args.trace, with_scores=True)
    if trace.num_steps != 1000 or trace.k != 2048 or trace.scores is None:
        raise ValueError('Pilot requires full 1000-step K=2048 traces with scores')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='running', trace=str(Path(args.trace).resolve()),
                    trace_bytes=Path(args.trace).stat().st_size, domain=args.domain,
                    shape=list(trace.selected.shape), meta=trace.meta,
                    horizons=[1, 5, 10, 50], origin_steps=950,
                    rank_definition='descending scores, stable ties; bucket 1 highest',
                    script_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest())
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    with (out / 'rank_reuse.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['domain', 'trace', 'layer', 'group', 'horizon', 'bucket', 'accesses', 'reused', 'probability'])
        for layer in range(trace.num_layers):
            for group in range(trace.num_groups):
                counts, hits = measure(trace.selected[:, layer, group], trace.scores[:, layer, group])
                for i, horizon in enumerate(manifest['horizons']):
                    for bucket, count in enumerate(counts):
                        writer.writerow([args.domain, Path(args.trace).name, layer, group, horizon,
                                         bucket + 1, count, hits[i, bucket], hits[i, bucket] / count if count else ''])
            f.flush()
            print(f'Layer {layer + 1}/{trace.num_layers} complete', flush=True)
    manifest['status'] = 'complete'
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'Complete: {out}', flush=True)


if __name__ == '__main__':
    main()
