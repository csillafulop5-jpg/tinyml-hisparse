"""Return after leaving the selected set; one full trace per invocation."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hisim.trace import Trace


def measure(selected, scores, horizons=(1, 5, 10, 50), buckets=10):
    """Event: selected at t, absent at t+1 (the departure step).

    Count return in t+2 through t+1+h inclusive, for horizon h.
    All horizons share origins t=0..T-max(h)-2. Bucket assignment uses
    the full selected set at t, before filtering to departing tokens.
    Repeated departures by one token are distinct events.
    """
    steps, k = selected.shape
    stop = steps - max(horizons) - 1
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
            distance = next_access[ids] - t
            departed = distance > 1
            counts += np.bincount(bucket[departed], minlength=buckets)
            for i, horizon in enumerate(horizons):
                hits[i] += np.bincount(bucket[departed & (distance <= horizon + 1)], minlength=buckets)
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
                    horizons=[1, 5, 10, 50], origin_steps=949,
                    event_definition='selected at t, absent at t+1; return in t+2..t+1+h',
                    bucket_assignment='rank within full selected set at t, before departure filtering',
                    rank_definition='descending scores, stable ties; bucket 1 highest',
                    script_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest())
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    with (out / 'departure_reuse.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['domain', 'trace', 'layer', 'group', 'horizon', 'bucket', 'departure_events', 'returned', 'probability'])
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
