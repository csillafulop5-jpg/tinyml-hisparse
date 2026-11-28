"""Build domain tables and plots from saved full-step metrics; never rerun simulations."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

POLICIES = ['lru-hisparse', 'belady', 'lru-2', 'attention-recency']
LABELS = ['LRU-HiSparse', 'Belady (offline)', 'LRU-2', 'Attention-recency']
COLORS = ['#666666', '#009e73', '#0072b2', '#d55e00']
DOMAINS = ['code', 'icl', 'multidoc']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    args = ap.parse_args()
    out = args.root / 'domain_summary'
    out.mkdir(exist_ok=True)
    data, manifests, expected, missing = {}, {}, {}, []
    for domain in DOMAINS:
        expected[domain] = set()
        for experiment in ['capacity', 'k512', 'k1024']:
            folder = args.root / domain / experiment
            m = json.loads((folder / 'manifest.json').read_text())
            manifests[domain, experiment] = m
            expected[domain].update(t['trace'] for t in m['traces'])
            groups = defaultdict(dict)
            metrics_path = folder / 'metrics.csv'
            metrics_file = (metrics_path.open(newline='') if metrics_path.exists() else
                            gzip.open(folder / 'metrics.csv.gz', 'rt', newline=''))
            with metrics_file as f:
                for r in csv.DictReader(f):
                    if r['start'] != '-1':
                        continue
                    cohort = json.loads(r['cohort'])
                    assert int(r['stop']) == int(r['valid_steps']) == cohort['steps'] == 1000
                    key = (r['trace'], float(r['ratio']), r['policy'])
                    layer = int(r['layer'])
                    assert layer not in groups[key], 'Duplicate metric row'
                    groups[key][layer] = float(r['mean_step_miss']) * 100
            data[domain, experiment] = {
                key: mean(layers.values()) for key, layers in groups.items()
                if set(layers) == set(range(36))}
    lines = ['# Domain evaluation report', '',
             'Miss rates are percentages; lower is better. Each simulation includes 1,000 decode steps and 36 layers. '
             'Tables and plots weight prompts equally. Belady is an offline reference.', '',
             '## Completion audit', '',
             'Expected prompts are inferred from the union of the three downloaded runs in each domain; '
             'this cannot detect traces absent from all three runs. A running manifest describes the downloaded snapshot, not current Slurm state.', '',
             '| Domain | Experiment | Manifest status | Saved / expected simulations |',
             '|---|---|---|---:|']
    matched = {}
    for domain in DOMAINS:
        matched[domain] = expected[domain].copy()
        for experiment in ['capacity', 'k512', 'k1024']:
            m = manifests[domain, experiment]
            vals = data[domain, experiment]
            combinations = [(t, float(r), p) for t in sorted(expected[domain])
                            for r in m['args']['ratios'] for p in POLICIES]
            absent = [k for k in combinations if k not in vals]
            for t, r, p in absent:
                missing.append(dict(domain=domain, experiment=experiment, trace=t, ratio=r, policy=p))
                matched[domain].discard(t)
            lines.append(f'| {domain} | {experiment} | {m["status"]} | {len(vals)} / {len(combinations)} |')
    with (out / 'missing_simulations.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['domain', 'experiment', 'trace', 'ratio', 'policy'])
        w.writeheader()
        w.writerows(missing)
    lines += ['', 'Missing combinations: [CSV](missing_simulations.csv).', '',
              '## Matched comparisons', '',
              'Within each domain, every table and plot uses only prompts complete for ALL K values, ratios, and policies. '
              'This avoids changing the prompt mix between points. Partial-run tables can therefore differ from averages over all available rows.', '',
              'K=512 and K=1024 truncate the ranked selections of the recorded K=2048 trace. '
              'They do not regenerate model outputs. All runs target 100k context. Fixed ratios change absolute cache capacity with K.', '']
    rows = []
    for domain in DOMAINS:
        ids = matched[domain]
        assert ids, f'No complete common prompts for {domain}'
        lines += [f'### {domain}: {len(ids)} matched prompts', '',
                  '| K | Cache ratio | Capacity (tokens/layer) | LRU-HiSparse | Belady | LRU-2 | Attention-recency |',
                  '|---:|---:|---:|---:|---:|---:|---:|']
        for experiment, k in [('k512', 512), ('k1024', 1024), ('capacity', 2048)]:
            vals = data[domain, experiment]
            for ratio in manifests[domain, experiment]['args']['ratios']:
                av = [mean(vals[t, float(ratio), p] for t in ids) for p in POLICIES]
                lines.append(f'| {k} | {ratio:g} | {round(k*ratio)} | ' + ' | '.join(f'{v:.2f}%' for v in av) + ' |')
                for p, v in zip(POLICIES, av):
                    rows.append(dict(domain=domain, prompts=len(ids), k=k, ratio=ratio,
                                     capacity=round(k*ratio), policy=p, miss_rate_pct=v,
                                     improvement_pp=av[0]-v,
                                     gap_closed_pct=100*(av[0]-v)/(av[0]-av[1]) if av[0]-av[1]>1e-12 else '',
                                     wins_vs_lru=sum(vals[t,float(ratio),p] < vals[t,float(ratio),POLICIES[0]]-1e-9 for t in ids)))
        lines += ['', f'![{domain} average miss rates]({domain}_bars.png)', '']
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
        for ax, k in zip(axes, [512, 1024, 2048]):
            ratios = sorted({r['ratio'] for r in rows if r['domain']==domain and r['k']==k})
            x = np.arange(len(ratios))
            for i, (p, label, color) in enumerate(zip(POLICIES, LABELS, COLORS)):
                ys = [next(r['miss_rate_pct'] for r in rows if r['domain']==domain and r['k']==k and r['ratio']==ratio and r['policy']==p) for ratio in ratios]
                ax.bar(x+(i-1.5)*.2, ys, .2, label=label, color=color)
            ax.set_xticks(x, [f'{r:g}' for r in ratios])
            ax.set_title(f'K={k}')
            ax.set_xlabel('Cache capacity / K')
            ax.grid(axis='y', alpha=.2)
        axes[0].set_ylabel('Mean miss rate (%)')
        fig.suptitle(f'{domain}: {len(ids)} matched prompts, 100k context, 1,000 steps')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=4)
        fig.tight_layout(rect=[0,.08,1,.94])
        fig.savefig(out / f'{domain}_bars.png', dpi=170)
        plt.close(fig)
    with (out / 'averages.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for mode in ['policy_gain', 'fixed_capacity']:
        fig, axes = plt.subplots(1, 3, figsize=(14,4.7), sharey=True)
        for ax, domain in zip(axes, DOMAINS):
            for i in ([2,3] if mode=='policy_gain' else range(4)):
                p = POLICIES[i]
                subset = sorted([r for r in rows if r['domain']==domain and r['policy']==p and
                                 (r['k']==2048 if mode=='policy_gain' else r['capacity']==2048)], key=lambda r:r['ratio'] if mode=='policy_gain' else r['k'])
                ax.plot([r['ratio'] if mode=='policy_gain' else r['k'] for r in subset],
                        [r['improvement_pp'] if mode=='policy_gain' else r['miss_rate_pct'] for r in subset],
                        marker='o', color=COLORS[i], label=LABELS[i])
            ax.set_title(f'{domain} (n={len(matched[domain])})')
            ax.set_xlabel('Cache capacity / K' if mode=='policy_gain' else 'K (cache fixed at 2048 tokens/layer)')
            ax.grid(alpha=.2)
            if mode=='policy_gain': ax.axhline(0, color='black', linewidth=.7)
            else: ax.set_xticks([512,1024,2048])
        axes[0].set_ylabel('LRU-HiSparse minus policy miss rate (pp)' if mode=='policy_gain' else 'Mean miss rate (%)')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=4)
        fig.tight_layout(rect=[0,.09,1,1])
        fig.savefig(out / f'{mode}.png', dpi=170)
        plt.close(fig)
    lines += ['## Gap closed relative to LRU-HiSparse', '',
              'Gap closed = 100 × (LRU-HiSparse mean miss rate − policy mean miss rate) / '
              '(LRU-HiSparse mean miss rate − Belady mean miss rate). '
              'These are ratios of prompt-averaged miss rates, not averages of per-prompt gap percentages. '
              '0% matches LRU-HiSparse; 100% matches Belady; negative values are worse than LRU-HiSparse. '
              'At 1×K the gap is zero, so gap closed is undefined (shown as —).', '',
              '### Capacity = 1.5×K, K=2048 (3,072 tokens per layer)', '',
              '| Domain | Prompts | Policy | Mean miss rate | Improvement over LRU-HiSparse (pp) | Gap closed |',
              '|---|---:|---|---:|---:|---:|']
    for r in rows:
        if r['k']==2048 and r['ratio']==1.5:
            lines.append(f'| {r["domain"]} | {r["prompts"]} | {LABELS[POLICIES.index(r["policy"])]} | '
                         f'{r["miss_rate_pct"]:.2f}% | {r["improvement_pp"]:.2f} | {r["gap_closed_pct"]:.2f}% |')
    lines += ['', '### Gap closed across K and cache ratios', '',
              '| Domain | K | Cache ratio | LRU-2 gap closed | Attention-recency gap closed |',
              '|---|---:|---:|---:|---:|']
    for r in rows:
        if r['policy']!='lru-2': continue
        other = next(s for s in rows if s['domain']==r['domain'] and s['k']==r['k'] and
                     s['ratio']==r['ratio'] and s['policy']=='attention-recency')
        gaps = ['—' if s['gap_closed_pct']=='' else f'{s["gap_closed_pct"]:.2f}%' for s in [r,other]]
        lines.append(f'| {r["domain"]} | {r["k"]} | {r["ratio"]:g} | {gaps[0]} | {gaps[1]} |')
    lines += ['', '## Policy benefit versus capacity', '', 'Positive values mean fewer misses than LRU-HiSparse. K is fixed at 2048.', '',
              '![Policy gains](policy_gain.png)', '', '## Change K with absolute cache capacity held fixed', '',
              'All three K values have a shared capacity of 2048 tokens per layer (ratios 4, 2, and 1). '
              'This isolates selection size from cache size in trace replay. At K=2048, capacity equals K and all policies tie. '
              'Miss rates use different selection counts as their denominators; this does not measure model quality or end-to-end latency.', '',
              '![Fixed cache capacity](fixed_capacity.png)', '',
              'Machine-readable averages: [CSV](averages.csv).']
    (out / 'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('Matched prompts:', {d:len(v) for d,v in matched.items()})
    print('Missing simulations:', len(missing))
    print(out / 'REPORT.md')


if __name__ == '__main__':
    main()
