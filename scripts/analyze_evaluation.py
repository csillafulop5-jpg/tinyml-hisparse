"""Regenerate summaries and a standalone HTML report from scripts/evaluate.py output."""
import argparse
import csv
import html
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if rows:
        with path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def compare(miss, lru, belady):
    return dict(improvement_pp=100 * (lru - miss),
                gap_closed=(lru - miss) / (lru - belady) if lru - belady > 1e-12 else '')


def table(rows, columns):
    def fmt(value):
        return f'{value:.4f}' if isinstance(value, float) else str(value)
    return '<table><tr>' + ''.join(f'<th>{html.escape(c)}</th>' for c in columns) + '</tr>' + ''.join(
        '<tr>' + ''.join(f'<td>{html.escape(fmt(r[c]))}</td>' for c in columns) + '</tr>' for r in rows) + '</table>'


def analyze(out):
    out = Path(out)
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'complete':
        raise ValueError('Evaluation is incomplete; do not report partial results.')
    raw = read_csv(out / 'metrics.csv')
    access = read_csv(out / 'access.csv')
    grouped = defaultdict(list)
    for r in raw:
        if r['mean_step_miss'] != '':
            grouped[(r['trace_id'], float(r['ratio']), r['policy'], int(r['start']), int(r['stop']))].append(r)
    means = {key: float(np.average([float(r['mean_step_miss']) for r in rows],
                                  weights=[int(r['valid_steps']) for r in rows]))
             for key, rows in grouped.items()}
    paired = []
    for (tid, ratio, policy, start, stop), miss in means.items():
        r = grouped[(tid, ratio, policy, start, stop)][0]
        paired.append(dict(trace_id=tid, trace=r['trace'], cohort=r['cohort'], domain=r['domain'],
            policy=policy, ratio=ratio, start=start, stop=stop, miss_rate=miss,
            **compare(miss, means[(tid, ratio, 'lru-hisparse', start, stop)],
                      means[(tid, ratio, 'belady', start, stop)])))
    write_csv(out / 'paired.csv', paired)
    pools = defaultdict(list)
    for r in paired:
        if r['start'] == -1:
            for scope in ('ALL', 'domain:' + r['domain']):
                pools[(r['cohort'], scope, r['ratio'], r['policy'])].append(r)
    summaries = []
    for (cohort, scope, ratio, policy), rows in sorted(pools.items()):
        miss = np.array([r['miss_rate'] for r in rows])
        lru = np.mean([means[(r['trace_id'], ratio, 'lru-hisparse', -1, r['stop'])] for r in rows])
        bel = np.mean([means[(r['trace_id'], ratio, 'belady', -1, r['stop'])] for r in rows])
        summaries.append(dict(cohort=cohort, scope=scope, ratio=ratio, policy=policy, traces=len(rows),
            miss_rate=float(miss.mean()), min_miss=float(miss.min()), max_miss=float(miss.max()),
            wins=sum(r['improvement_pp'] > 1e-9 for r in rows),
            ties=sum(abs(r['improvement_pp']) <= 1e-9 for r in rows),
            **compare(float(miss.mean()), lru, bel)))
    write_csv(out / 'summary.csv', summaries)
    lookup = {(r['trace_id'], r['ratio'], r['policy'], r['layer']): float(r['mean_step_miss'])
              for r in raw if r['start'] == '-1' and r['mean_step_miss'] != ''}
    alookup = {(r['trace_id'], r['layer']): r for r in access}
    layers = []
    for r in raw:
        if r['start'] != '-1' or r['mean_step_miss'] == '':
            continue
        key = (r['trace_id'], r['ratio'])
        a = alookup[(r['trace_id'], r['layer'])]
        layers.append(dict(trace_id=r['trace_id'], trace=r['trace'], cohort=r['cohort'],
            policy=r['policy'], ratio=float(r['ratio']), layer=int(r['layer']),
            miss_rate=float(r['mean_step_miss']),
            **compare(float(r['mean_step_miss']), lookup[(*key, 'lru-hisparse', r['layer'])],
                      lookup[(*key, 'belady', r['layer'])]),
            **{k: a[k] for k in ('adjacent_overlap', 'observed_gap_mean', 'working_set_mean',
                                 'prefix_fraction', 'recent_fraction')}))
    write_csv(out / 'layers.csv', layers)
    parts = ['<!doctype html><meta charset="utf-8"><title>Cache policy evaluation</title>',
        '<style>body{font:15px system-ui;margin:32px;color:#172033}table{border-collapse:collapse;margin:16px 0}'
        'td,th{padding:7px;border:1px solid #ccd3dc;text-align:right}th{background:#eef2f6}'
        'code{white-space:pre-wrap}svg{border:1px solid #ccd3dc}summary{cursor:pointer}</style>',
        '<h1>Cache policy evaluation</h1>',
        '<p>Full continuous replay including cold start. Rates and gap closed are fractions; improvement is in '
        'percentage points. Positive improvement favors the policy. Each trace has equal weight. '
        'Gap closed uses cohort mean rates and is blank when the LRU–Bélády gap is zero. '
        'Wins count traces, not layers. These are descriptive results, not held-out claims or confidence intervals.</p>',
        '<p><a href="summary.csv">Summary CSV</a> · <a href="paired.csv">Per-trace/windows</a> · '
        '<a href="layers.csv">Layer comparisons</a> · <a href="access.csv">Access diagnostics</a> · '
        '<a href="manifest.json">Provenance</a></p>']
    for cohort in sorted({r['cohort'] for r in summaries}):
        parts += ['<h2>Comparison group</h2><code>' + html.escape(cohort) + '</code>',
            table([r for r in summaries if r['cohort'] == cohort],
                  ['scope', 'ratio', 'policy', 'traces', 'miss_rate', 'improvement_pp', 'gap_closed', 'wins', 'ties', 'min_miss', 'max_miss'])]
    for trace in manifest['traces']:
        tid = trace['trace_id']
        rows = [r for r in layers if r['trace_id'] == tid and r['ratio'] == 2]
        parts.append('<h2>' + html.escape(trace['trace']) + '</h2>')
        if rows:
            policies = sorted({r['policy'] for r in rows})
            parts.append('<h3>Layer improvement over LRU at 2×K (percentage points)</h3><table><tr><th>Layer</th>' +
                         ''.join('<th>' + html.escape(p) + '</th>' for p in policies) + '</tr>')
            for layer in sorted({r['layer'] for r in rows}):
                parts.append(f'<tr><th>{layer}</th>')
                for policy in policies:
                    value = next(r['improvement_pp'] for r in rows if r['layer'] == layer and r['policy'] == policy)
                    color = '30,150,100' if value >= 0 else '210,60,50'
                    parts.append(f'<td style="background:rgba({color},{min(abs(value)/15, .75):.3f})">{value:.2f}</td>')
                parts.append('</tr>')
            parts.append('</table><h3>Selection stability versus LRU miss rate</h3>'
                         '<p>Horizontal: adjacent overlap (0–1). Vertical: miss rate (0–1). Hover for layer.</p>'
                         '<svg viewBox="0 0 540 280" width="540" role="img" aria-label="Overlap versus LRU miss rate">'
                         '<path d="M30 10V250H510" fill="none" stroke="black"/>'
                         '<text x="10" y="265">0</text><text x="510" y="265">1</text><text x="10" y="20">1</text>')
            for r in rows:
                if r['policy'] == 'lru-hisparse' and r['adjacent_overlap'] != '':
                    x, y = 30 + 480 * float(r['adjacent_overlap']), 250 - 240 * r['miss_rate']
                    parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="#2563eb"><title>Layer {r["layer"]}: '
                                 f'overlap {float(r["adjacent_overlap"]):.3f}, miss {r["miss_rate"]:.3f}</title></circle>')
            parts.append('</svg>')
        parts += ['<details><summary>Continuous replay windows at 2×K</summary>',
            table([r for r in paired if r['trace_id'] == tid and r['ratio'] == 2 and r['start'] >= 0],
                  ['policy', 'start', 'stop', 'miss_rate', 'improvement_pp', 'gap_closed']), '</details>']
    parts.append('<p>Access diagnostics: overlap excludes step zero; reuse gaps include only observed repeat accesses '
        '(first observations and unobserved future returns are excluded). Working sets use complete, nonoverlapping '
        'windows. Prefix/recent regions may overlap. Position statistics for page traces use page start positions. '
        'Bélády layer/window gaps are descriptive; the policy is optimized over the full trace.</p>')
    (out / 'report.html').write_text('\n'.join(parts), encoding='utf-8')
    return summaries


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path)
    analyze(ap.parse_args().run)
