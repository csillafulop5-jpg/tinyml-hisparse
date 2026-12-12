"""Audit paired tau runs and summarize all prompts within each K/domain."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ['code', 'icl', 'multidoc']
KS = [512, 1024, 2048, 4096]
RATIOS = [1, 1.5, 2, 3, 4]


def save(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    out = ROOT / 'results/tau_comparison'
    out.mkdir(exist_ok=True)
    values, sources, identities = {}, [], {}
    expected_hash = hashlib.sha256((ROOT / 'my_policies/attention_recency.py').read_bytes()).hexdigest()
    for path in sorted((ROOT / 'results/engaging_downloads').glob('tau_*/**/manifest.json')):
        m = json.loads(path.read_text())
        assert m['status'] == 'complete', path
        assert set(m['policies']) == {'attention-recency-tau50', 'attention-recency-tau100'}, path
        assert m['args']['topk'] is None and m['args']['seed'] == 0
        assert m['args']['ratios'] == RATIOS
        hashes = {Path(p).name: h for p, h in m['source_sha256'].items()}
        assert hashes['attention_recency.py'] == expected_hash, 'Policy source differs from local fixed tau implementation'
        assert len(m['traces']) == 1
        t = m['traces'][0]
        c = json.loads(t['cohort'])
        assert c['steps'] == 1000 and c['layers'] == 36 and c['groups'] == 1
        assert c['context'] == 100000 and c['unit_size'] == 1 and c['sparse'] is False and c['yarn'] == 0
        d = next(d for d in DOMAINS if re.search(r'[/\\]' + d + r'(?:-k\d+)?[/\\]', str(path)))
        k, idx = c['topk'], int(re.search(r'idx(\d+)', t['trace'])[1])
        identity = (t['meta']['_id'], t['bytes'], t['cohort'])
        assert (d, k, idx) not in identities, 'Duplicate trace run: inspect before combining'
        identities[d, k, idx] = identity
        layers = defaultdict(dict)
        with (path.parent / 'metrics.csv').open() as f:
            for r in csv.DictReader(f):
                if r['start'] != '-1':
                    continue
                assert int(r['stop']) == int(r['valid_steps']) == 1000
                assert r['trace'] == t['trace'] and r['cohort'] == t['cohort']
                ratio = float(r['ratio'])
                assert int(r['capacity']) == round(k * ratio)
                key = (ratio, int(r['policy'].split('tau')[-1]))
                layer = int(r['layer'])
                assert layer not in layers[key]
                layers[key][layer] = 100 * float(r['mean_step_miss'])
        assert set(layers) == {(r, tau) for r in RATIOS for tau in [50, 100]}, path
        for (r, tau), v in layers.items():
            assert set(v) == set(range(36)), path
            values[d, k, idx, r, tau] = mean(v.values())
        sources.append(dict(manifest=str(path.relative_to(ROOT)), source_sha256=m['source_sha256']))
    coverage = []
    for d in DOMAINS:
        for k in KS:
            n = sum(dd == d and kk == k for dd, kk, idx in identities)
            assert n == (40 if k == 2048 else 30), (d, k, n)
            coverage.append(dict(domain=d, k=k, complete_traces=n))
    print('All 390 runs complete and valid', flush=True)
    # Reproduce the original tau50 results before comparing configurations.
    old = {}
    for r in csv.DictReader((ROOT / 'results/k_capacity_summary/per_trace.csv').open()):
        old[r['domain'], int(r['k']), int(r['index']), float(r['ratio']), r['policy']] = float(r['miss_rate_pct'])
    for r in csv.DictReader((ROOT / 'results/integrated_capacity/per_trace.csv').open()):
        idx = int(re.search(r'idx(\d+)', r['trace'])[1])
        old[r['domain'], 2048, idx, float(r['ratio']), r['policy']] = float(r['miss_rate_pct'])
    rows = []
    reproduction_deltas = []
    for d, k, idx in sorted(identities):
        for ratio in RATIOS:
            a, b = [values[d, k, idx, ratio, tau] for tau in [50, 100]]
            reproduction_deltas.append(abs(a - old[d, k, idx, ratio, 'attention-recency']))
            belady = old[d, k, idx, ratio, 'belady']
            assert b >= belady - 1e-8
            if ratio == 1:
                assert abs(a - b) < 1e-8
            rows.append(dict(domain=d, k=k, index=idx, ratio=ratio, tau50_pct=a, tau100_pct=b, improvement_pp=a-b))
    print('Maximum tau50 difference from earlier runs (pp):', max(reproduction_deltas), flush=True)
    summary = []
    for k in KS:
        for d in DOMAINS + ['all']:
            for ratio in RATIOS:
                group = [r for r in rows if r['k'] == k and r['ratio'] == ratio and (d == 'all' or r['domain'] == d)]
                summary.append(dict(domain=d, k=k, ratio=ratio, prompts=len(group),
                    tau50_pct=mean(r['tau50_pct'] for r in group), tau100_pct=mean(r['tau100_pct'] for r in group),
                    improvement_pp=mean(r['improvement_pp'] for r in group),
                    wins=sum(r['improvement_pp'] > 1e-8 for r in group),
                    losses=sum(r['improvement_pp'] < -1e-8 for r in group)))
    save(out/'per_trace.csv', rows)
    save(out/'averages.csv', summary)
    save(out/'coverage.csv', coverage)
    (out/'provenance.json').write_text(json.dumps(sources, indent=2))
    plt.rcParams.update({'font.size': 15, 'axes.titlesize': 20, 'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(1, 4, figsize=(17, 5), sharey=True)
    for ax, k in zip(axes, KS):
        for d, color in zip(DOMAINS, ['#0072b2', '#d95f02', '#009e73']):
            group = [r for r in summary if r['k'] == k and r['domain'] == d]
            ax.plot(RATIOS, [r['improvement_pp'] for r in group], marker='o', label=d, color=color)
        ax.axhline(0, color='gray', linestyle='--', linewidth=1)
        ax.set_title(f'K={k}')
        ax.set_xticks(RATIOS)
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Miss-rate reduction: tau50 − tau100 (pp)')
    fig.supxlabel('Cache capacity / K', y=.1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0,.16,1,1))
    for ext in ['png','pdf']:
        fig.savefig(out/f'tau_benefit.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    lines = ['# Attention-Recency: tau50 versus tau100', '',
        'All 390 trace runs are complete: 40 prompts per domain at K=2048, 30 per domain at each other K. Each uses all 1000 steps, 36 layers, both tau settings, and five capacity ratios (3900 policy/ratio simulations).', '',
        'Alpha=0.5 and attention decay=0.99 are fixed. Named policy implementations fix tau explicitly, overriding the shared RECENCY_TAU environment value. Policy source hashes match the local implementation.', '',
        'Each prompt is averaged across layers; domain means average prompts equally. Cross-domain means weight domains equally (equal prompt counts). Positive reduction means tau100 is better. Tau50 reruns are compared with earlier results below; the paired tau comparison uses only the new runs. Tau100 never beats the offline baseline; both configurations tie at 1xK.', '',
        'These are descriptive paired comparisons, not significance tests. K=2048 uses the original full 40-prompt cohort, not the 30-prompt subset used in the matched-K report. Existing reports remain labeled tau50.', '',
        '![Tau benefit](tau_benefit.png)', '', '## Original K=2048 domain sweep', '',
        '| Domain | Capacity/K | tau50 miss % | tau100 miss % | Reduction (pp) | tau100 wins / prompts |',
        '|---|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['k'] == 2048:
            lines.append(f"| {r['domain']} | {r['ratio']:g} | {r['tau50_pct']:.4f} | {r['tau100_pct']:.4f} | {r['improvement_pp']:.4f} | {r['wins']}/{r['prompts']} |")
    lines += ['', f'Maximum absolute tau50 difference from prior results: {max(reproduction_deltas):.10f} pp. The cause of any nonzero discrepancy has not been established.', '', '## Cross-domain comparison at every K', '', '| K | Capacity/K | tau50 miss % | tau100 miss % | Reduction (pp) |', '|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['domain'] == 'all':
            lines.append(f"| {r['k']} | {r['ratio']:g} | {r['tau50_pct']:.4f} | {r['tau100_pct']:.4f} | {r['improvement_pp']:.4f} |")
    lines += ['', '[All domain averages](averages.csv) · [Paired prompt results](per_trace.csv) · [Coverage](coverage.csv) · [Source provenance](provenance.json) · [Vector figure](tau_benefit.pdf)', '', 'Reproduce: `python scripts/summarize_tau.py`. No simulations are rerun.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    for r in summary:
        if r['domain'] == 'all':
            print(r)


if __name__ == '__main__':
    main()
