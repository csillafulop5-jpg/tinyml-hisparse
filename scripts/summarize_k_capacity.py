"""Audit full native-K evaluations and compare matched prompts across K."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from summarize_integrated_capacity import POLICIES, PLOT_POLICIES, PLOT_COLORS, PLOT_LABELS, RATIOS, DOMAINS

ROOT = Path(__file__).resolve().parents[1]
KS = [512, 1024, 2048, 4096]


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    out = ROOT / 'results/k_capacity_summary'
    out.mkdir(exist_ok=True)
    roots = [ROOT / 'results/local_k_sweep_20261210_014030_40476',
             ROOT / 'results/engaging_downloads']
    values, identities = {}, {}
    sources, skipped = [], []
    duplicates = 0
    for root in roots:
        for path in sorted(root.rglob('manifest.json')):
            # Separate tau ablations are not the eight-policy capacity sweep.
            if any(part.startswith('tau_') for part in path.relative_to(root).parts):
                continue
            m = json.loads(path.read_text())
            if m['status'] != 'complete':
                skipped.append(str(path.relative_to(ROOT)))
                continue
            assert set(m['policies']) == set(POLICIES), path
            assert m['args']['seed'] == 0 and not m['policy_environment'], path
            assert m['args'].get('topk') is None, 'Do not mix truncated K with collected K'
            traces = {}
            for t in m['traces']:
                c = json.loads(t['cohort'])
                assert c['steps'] == 1000 and c['layers'] == 36 and c['groups'] == 1
                assert c['context'] == 100000 and c['unit_size'] == 1 and c['sparse'] is False and c['yarn'] == 0
                assert c['model'] == 'Qwen/Qwen3-4B-Thinking-2507' and c['method'] == 'oracle'
                match = re.search(r'(code|icl|multidoc)-k(512|1024|4096)', str(path))
                if not match:
                    match = re.search(r'(code|icl|multidoc)-k(512|1024|4096)', t['path'])
                assert match, path
                d, k = match[1], int(match[2])
                assert c['topk'] == k
                idx = int(re.search(r'idx(\d+)', t['trace'])[1])
                key = (d, k, idx)
                identity = (t['meta']['_id'], t['bytes'], t['cohort'])
                if key in identities:
                    assert identities[key] == identity, key
                identities[key] = identity
                traces[t['trace']] = key
            layers = defaultdict(dict)
            with (path.parent / 'metrics.csv').open(newline='') as f:
                for r in csv.DictReader(f):
                    if r['start'] != '-1':
                        continue
                    assert int(r['stop']) == int(r['valid_steps']) == 1000
                    key = (*traces[r['trace']], float(r['ratio']), r['policy'])
                    layer = int(r['layer'])
                    assert layer not in layers[key]
                    layers[key][layer] = float(r['mean_step_miss']) * 100
            assert len(layers) == len(traces) * 40, path
            for key, v in layers.items():
                assert set(v) == set(range(36)), key
                avg = mean(v.values())
                if key in values:
                    assert abs(values[key] - avg) < 1e-9, key
                    duplicates += 1
                values[key] = avg
            sources.append(dict(manifest=str(path.relative_to(ROOT)), source_sha256=m['source_sha256']))
    print('Read new runs:', len(sources), flush=True)

    # Use the already audited K=2048 integration, with original metadata for ID matching.
    old_ids = {}
    for base in ['domains_20261126_184753_2154841', 'domain_rerun_20261128_182323']:
        for path in (ROOT / 'results' / base).glob('*/capacity/manifest.json'):
            d = path.parent.parent.name
            for t in json.loads(path.read_text())['traces']:
                idx = int(re.search(r'idx(\d+)', t['trace'])[1])
                old_ids[d, idx] = t['meta']['_id']
    with (ROOT / 'results/integrated_capacity/per_trace.csv').open() as f:
        for r in csv.DictReader(f):
            idx = int(re.search(r'idx(\d+)', r['trace'])[1])
            values[r['domain'], 2048, idx, float(r['ratio']), r['policy']] = float(r['miss_rate_pct'])

    matched, coverage = {}, []
    for d in DOMAINS:
        sets = {k: {idx for dd, kk, idx, _, _ in values if dd == d and kk == k} for k in KS}
        for k in KS:
            assert len(sets[k]) == (40 if k == 2048 else 30), (d, k, len(sets[k]))
            coverage.append(dict(domain=d, k=k, available_prompts=len(sets[k])))
        matched[d] = sorted(set.intersection(*sets.values()))
        assert len(matched[d]) == 30, (d, matched[d])
        for idx in matched[d]:
            assert len({identities[d, k, idx][0] for k in [512, 1024, 4096]} | {old_ids[d, idx]}) == 1

    per_trace, averages = [], []
    for d in DOMAINS:
        for k in KS:
            for ratio in RATIOS:
                for idx in matched[d]:
                    base = values[d, k, idx, ratio, 'lru-hisparse']
                    opt = values[d, k, idx, ratio, 'belady']
                    for policy in POLICIES:
                        v = values[d, k, idx, ratio, policy]
                        assert v >= opt - 1e-8, (d, k, idx, ratio, policy)
                        if ratio == 1:
                            assert abs(v-base) < 1e-8
                        per_trace.append(dict(domain=d, k=k, index=idx, ratio=ratio, capacity=round(k*ratio),
                                              policy=policy, miss_rate_pct=v))
                av = {p: mean(values[d, k, i, ratio, p] for i in matched[d]) for p in POLICIES}
                gap = av['lru-hisparse'] - av['belady']
                for p in POLICIES:
                    benefit = av['lru-hisparse'] - av[p]
                    averages.append(dict(domain=d, k=k, prompts=30, ratio=ratio, capacity=round(k*ratio), policy=p,
                        miss_rate_pct=av[p], improvement_pp=benefit,
                        gap_closed_pct=100*benefit/gap if gap > 1e-10 else ''))
    cross = []
    for k in KS:
        for ratio in RATIOS:
            for p in POLICIES:
                rs = [r for r in averages if r['k']==k and r['ratio']==ratio and r['policy']==p]
                cross.append(dict(domain='cross-domain', k=k, prompts=90, ratio=ratio, capacity=round(k*ratio), policy=p,
                    **{metric: mean(r[metric] for r in rs) if rs[0][metric] != '' else ''
                       for metric in ['miss_rate_pct','improvement_pp','gap_closed_pct']}))
    save_csv(out/'per_trace.csv', per_trace)
    save_csv(out/'averages.csv', averages)
    save_csv(out/'cross_domain.csv', cross)
    save_csv(out/'coverage.csv', coverage)
    (out/'provenance.json').write_text(json.dumps(dict(sources=sources, skipped_incomplete=skipped,
        matching_duplicate_simulations=duplicates, matched_indices=matched,
        k2048_source='results/integrated_capacity/per_trace.csv'), indent=2))

    lines = ['# Policy benefit across selection budgets and cache capacities', '',
        '270 new trace evaluations are complete. The comparison below uses 30 matched dataset IDs per domain at each K=512, 1024, 2048, and 4096 (360 trace configurations). K=2048 is restricted from the original 40 prompts per domain to the matching 30; its means therefore differ from the earlier full-cohort report.', '',
        'All runs: Qwen3-4B-Thinking-2507, oracle selection, 100k target context, 1,000 decoding steps, 36 layers, eight policies, seed 0. Attention-recency uses alpha=0.5, decay=0.99, tau=50. Tau=100 experiments are not included.', '',
        'Means weight layers and prompts equally, then domains equally. Benefit = LRU-HiSparse miss rate minus policy miss rate, in percentage points. Domain gap closed = 100 × benefit / (LRU-HiSparse mean − Bélády mean); cross-domain gap closed averages the three domain percentages. Gap closed is undefined at 1×K.', '',
        'These are separately collected selection budgets with dense-generation metadata (apply_sparse=False), not a model-quality or inference-speed experiment. Matching dataset IDs does not establish identical generated continuations across K. Fixed capacity ratios also change absolute cache capacity as K changes. Results are descriptive; no confidence intervals or significance claims are supplied. LeCaR uses one seed.', '',
        '## Main observations', '',
        '- Attention-recency has the lowest cross-domain online miss rate at 1.5×K and 2×K for every tested K. Its 1.5×K benefit is approximately 1.37–1.40 percentage points across K, while mean gap closed ranges from 19.24% to 29.50%.',
        '- S3-FIFO leads at 4×K for every K. The winner at 3×K varies, so attention-recency is not universally best.',
        '- Larger K does not produce a monotonic change in miss rate at fixed capacity ratio. The selection set, generated continuation, and absolute cache size may all change; this is not a fixed-memory causal comparison.', '',
        '## Coverage and validation', '',
        f'Validated all policy/ratio combinations, all 36 layers, and all 1,000 valid steps. Excluded {len(skipped)} incomplete attempts. Deduplicated {duplicates} agreeing repeated simulations. No online policy beats Bélády; all policies tie at 1×K. Existing K=2048 values come from the previously audited integration.', '',
        '## Best online policy by setting', '',
        '| K | Capacity / K | Best online policy | Miss rate | Benefit (pp) | Mean gap closed |',
        '|---:|---:|---|---:|---:|---:|']
    for k in KS:
        for ratio in RATIOS[1:]:
            best = min((r for r in cross if r['k']==k and r['ratio']==ratio and r['policy'] not in POLICIES[:2]),key=lambda r:r['miss_rate_pct'])
            lines.append(f"| {k} | {ratio:g} | {PLOT_LABELS[best['policy']]} | {best['miss_rate_pct']:.3f}% | {best['improvement_pp']:.3f} | {best['gap_closed_pct']:.2f}% |")

    metrics = [('miss_rate_pct','Average cache miss rate','Miss rate (%)'),
               ('improvement_pp','Policy benefit versus cache capacity','Improvement over LRU (pp)'),
               ('gap_closed_pct','Gap closed versus cache capacity','Gap closed (%)')]
    for metric, title, ylabel in metrics:
        for domain_panels in [False, True]:
            paper_main = metric == 'improvement_pp' and not domain_panels
            fig, axes = plt.subplots(3 if domain_panels else 1,4,figsize=(16,5.4) if paper_main else (20,15 if domain_panels else 6.8),squeeze=False,sharey=True)
            for row, d in enumerate(DOMAINS if domain_panels else ['cross-domain']):
                for col,k in enumerate(KS):
                    ax=axes[row,col]
                    for p in PLOT_POLICIES:
                        if metric!='miss_rate_pct' and p in POLICIES[:2]: continue
                        rs=[r for r in (averages if domain_panels else cross) if r['domain']==d and r['k']==k and r['policy']==p and r[metric]!='']
                        ax.plot([r['ratio'] for r in rs],[r[metric] for r in rs],marker='o',color=PLOT_COLORS[p],label='Attention-Recency' if paper_main and p=='attention-recency' else PLOT_LABELS[p],linestyle='--' if p=='lru-hisparse' else '-',linewidth=2.5 if paper_main and p=='attention-recency' else 1.5)
                    ax.set_title(f'$K={k}$' if paper_main else f'{d} · K={k}',fontsize=24 if paper_main else 15,fontweight='bold')
                    if paper_main: ax.tick_params(axis='both', labelsize=18)
                    ax.set_xticks(RATIOS)
                    if not paper_main: ax.set_xlabel('Cache capacity / K')
                    ax.grid(alpha=.2)
                    if col==0: ax.set_ylabel(ylabel, fontsize=20 if paper_main else 10)
                    if metric!='miss_rate_pct': ax.axhline(0,color='#888888',lw=.7)
            if paper_main:
                fig.supxlabel('Cache capacity / K', fontsize=20, y=.13)
                fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,0),ncol=6,fontsize=18,frameon=False,handlelength=1.5,columnspacing=1.1,handletextpad=.5)
                fig.tight_layout(rect=[0,.20,1,1],pad=.6,w_pad=1)
            else:
                fig.suptitle(title,fontsize=23,fontweight='bold')
                fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,fontsize=11)
                fig.tight_layout(rect=[0,.09 if not domain_panels else .05,1,.93 if not domain_panels else .96])
            name=('domains_' if domain_panels else 'cross_')+metric
            fig.savefig(out/f'{name}.png',dpi=170);fig.savefig(out/f'{name}.pdf');plt.close(fig)
            lines += ['',f'## {title} — '+('by domain' if domain_panels else 'cross-domain'),'',f'![{title}]({name}.png)',f'[PDF]({name}.pdf)']
    fig, axes = plt.subplots(1, 4, figsize=(20, 7), sharey=True)
    for ax, k in zip(axes, KS):
        rs = {r['policy']: r for r in cross if r['k']==k and r['ratio']==2}
        ax.bar(range(8), [rs[p]['miss_rate_pct'] for p in PLOT_POLICIES], color=[PLOT_COLORS[p] for p in PLOT_POLICIES])
        ax.set_xticks(range(8), [PLOT_LABELS[p] for p in PLOT_POLICIES], rotation=65, ha='right')
        ax.set_title(f'K={k}; capacity={2*k}', fontsize=15, fontweight='bold')
        ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    axes[0].set_ylabel('Mean miss rate (%)')
    fig.suptitle('Cross-domain policy comparison at 2×K', fontsize=23, fontweight='bold')
    fig.tight_layout(rect=[0,0,1,.92])
    fig.savefig(out/'cross_miss_rate_bars_2x.png',dpi=170)
    fig.savefig(out/'cross_miss_rate_bars_2x.pdf');plt.close(fig)
    lines += ['', '## All-policy miss rates at 2×K', '', '![All-policy miss rates](cross_miss_rate_bars_2x.png)', '[PDF](cross_miss_rate_bars_2x.pdf)']
    for d, data in [('cross-domain',cross)]+[(d,averages) for d in DOMAINS]:
        lines += ['',f'## {d}: all-policy means','', '| K | Ratio | Policy | Miss rate | Benefit (pp) | Gap closed |','|---:|---:|---|---:|---:|---:|']
        for r in data:
            if r['domain']!=d: continue
            gap='—' if r['gap_closed_pct']=='' else f"{r['gap_closed_pct']:.2f}%"
            lines.append(f"| {r['k']} | {r['ratio']:g} | {PLOT_LABELS[r['policy']]} | {r['miss_rate_pct']:.3f}% | {r['improvement_pp']:.3f} | {gap} |")
    lines += ['', '## Reproduce', '', '`python scripts/summarize_k_capacity.py` from the repository root. No simulations are rerun.', '',
        '[Per-trace values](per_trace.csv) · [Domain averages](averages.csv) · [Cross-domain averages](cross_domain.csv) · [Coverage](coverage.csv) · [Provenance](provenance.json)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Matched counts:',{d:len(v) for d,v in matched.items()},'report:',out/'REPORT.md',flush=True)


if __name__ == '__main__':
    main()
