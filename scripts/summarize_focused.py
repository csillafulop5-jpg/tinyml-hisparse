"""Combine the capacity, K, and index-0 context sweeps without duplicate simulations."""
import argparse
import csv
import json
from pathlib import Path

POLICIES = ['lru-hisparse', 'belady', 'lru-2', 'attention-recency']


def load_run(path):
    manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'complete':
        raise ValueError(f'Incomplete run: {path}')
    if set(manifest['policies']) != set(POLICIES):
        raise ValueError(f'Unexpected policies: {path}')
    def read(name):
        with (path / name).open(newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))
    return manifest, read('summary.csv'), read('paired.csv')


def summarize(paths, out):
    runs = {name: load_run(path) for name, path in paths.items()}
    reference = runs['capacity'][0]
    for manifest, _, _ in runs.values():
        assert manifest['policy_environment'] == reference['policy_environment'], 'Policy parameters differ'
        assert manifest['args']['seed'] == reference['args']['seed'], 'Seeds differ'
        for source, digest in reference['source_sha256'].items():
            if '/hisim/' in source.replace('\\', '/') or '/my_policies/' in source.replace('\\', '/'):
                assert manifest['source_sha256'].get(source) == digest, f'Source differs: {source}'
    records = []
    def add(experiment, r, source):
        c = json.loads(r['cohort'])
        assert c['steps'] == 1000, 'Expected full 1000-step traces'
        assert c['model'] == 'Qwen/Qwen3-4B-Thinking-2507' and c['method'] == 'oracle'
        records.append(dict(experiment=experiment, context=c['context'], topk=c['topk'],
            ratio=float(r['ratio']), capacity=round(float(r['ratio']) * c['topk']),
            policy=r['policy'], traces=int(r.get('traces', 1)), miss_rate=float(r['miss_rate']),
            improvement_pp=float(r['improvement_pp']),
            gap_closed=float(r['gap_closed']) if r['gap_closed'] else '', source=str(source)))
    for r in runs['capacity'][1]:
        if r['scope'] == 'ALL':
            assert json.loads(r['cohort'])['context'] == 100000 and int(r['traces']) == 3
            add('capacity', r, paths['capacity'])
            if float(r['ratio']) in (1, 2, 4):
                add('topk', r, paths['capacity'])
    for name in ('k512', 'k1024'):
        for r in runs[name][1]:
            if r['scope'] == 'ALL':
                assert int(r['traces']) == 3
                add('topk', r, paths[name])
    for name in ('capacity', 'context'):
        for r in runs[name][2]:
            if r['trace'].endswith('_idx0.npz') and int(r['start']) == -1 and float(r['ratio']) == 2:
                add('context', r, paths[name])
    expected = {'capacity': 20, 'topk': 36, 'context': 20}
    for name, count in expected.items():
        rows = [r for r in records if r['experiment'] == name]
        assert len(rows) == count, f'{name}: expected {count} rows, got {len(rows)}'
        assert len({(r['context'], r['topk'], r['ratio'], r['policy']) for r in rows}) == count
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = ['# Focused cache-policy experiments', '',
        'Full 1,000-step replay, including cold start. Four policies with fixed parameters. '
        'Miss rates below are percentages; lower is better. Capacity and K experiments average '
        'the same three 100k prompts equally. Context length uses only translation example 0.', '',
        'Attention-recency uses its defaults: alpha=0.5, decay=0.99, tau=50 (no environment overrides).', '',
        'K is truncated from the recorded dense-generation selections. These experiments measure '
        'cache misses, not generation quality or inference speed. Fixed ratios change absolute '
        'capacity when K changes. The context traces have separately generated continuations.', '']
    assert reference['policy_environment'] == {}, 'Update description for environment overrides'
    for name, title in [('capacity', 'Cache capacity: K=2048, three 100k prompts'),
                        ('topk', 'Selection budget: three 100k prompts'),
                        ('context', 'Context length: index 0, K=2048, ratio=2')]:
        lines += [f'## {title}', '',
                  '| Context | K | Ratio | Slots | LRU | Bélády | LRU-2 | Attention-recency |',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|']
        rows = [r for r in records if r['experiment'] == name]
        for key in sorted({(r['context'], r['topk'], r['ratio']) for r in rows}):
            selected = [r for r in rows if (r['context'], r['topk'], r['ratio']) == key]
            rates = {r['policy']: r['miss_rate'] for r in selected}
            lines.append(f'| {key[0]:,} | {key[1]} | {key[2]:g} | {selected[0]["capacity"]} | ' +
                         ' | '.join(f'{rates[p] * 100:.3f}%' for p in POLICIES) + ' |')
        lines.append('')
    lines += ['## Detailed reports', '']
    import os
    for name, path in paths.items():
        link = os.path.relpath(path / 'report.html', out).replace('\\', '/')
        lines.append(f'- [{name}]({link}): per-prompt, layer, and decoding-window results.')
    lines += ['', 'The machine-readable [summary](summary.csv) also includes percentage-point gains '
              'and gap closed. The same completed capacity results supply K=2048 in the K sweep '
              'and 100k in the context sweep; they are not independent repeated trials.', '']
    (out / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(out / 'REPORT.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capacity', 'k512', 'k1024', 'context'):
        parser.add_argument('--' + name, type=Path, default=Path('results/focused_' + name))
    parser.add_argument('--out', type=Path, default=Path('results/focused_summary'))
    args = parser.parse_args()
    summarize({name: getattr(args, name) for name in ('capacity', 'k512', 'k1024', 'context')}, args.out)
