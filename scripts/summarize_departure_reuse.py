"""Audit and plot the K=2048 departure/return pilot."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ['code', 'icl', 'multidoc']
HORIZONS = [1, 5, 10, 50]


def save(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    source = ROOT / 'results/departure_reuse_FRAmJzYH'
    out = ROOT / 'results/departure_reuse_summary'
    out.mkdir(exist_ok=True)
    prompts, provenance, seen = [], [], set()
    script_hash = hashlib.sha256((ROOT/'scripts/analyze_departure_reuse.py').read_bytes()).hexdigest()
    for path in sorted(source.rglob('manifest.json')):
        m = json.loads(path.read_text())
        assert m['status'] == 'complete' and m['shape'] == [1000, 36, 1, 2048], path
        assert m['origin_steps'] == 949 and m['horizons'] == HORIZONS
        assert m['script_sha256'] == script_hash, 'Analysis source hash mismatch'
        d, trace = m['domain'], Path(m['trace']).name
        assert d in DOMAINS and (d, trace) not in seen
        seen.add((d, trace))
        cells = {}
        for r in csv.DictReader((path.parent/'departure_reuse.csv').open()):
            assert r['domain'] == d and r['trace'] == trace
            key = tuple(int(r[x]) for x in ['layer', 'group', 'horizon', 'bucket'])
            assert key not in cells
            n, reused = int(r['departure_events']), int(r['returned'])
            assert 0 <= reused <= n
            assert (abs(float(r['probability']) - reused/n) < 1e-12) if n else r['probability'] == ''
            cells[key] = (n, reused)
        assert set(cells) == {(l,0,h,b) for l in range(36) for h in HORIZONS for b in range(1,11)}
        for l in range(36):
            for b in range(1,11):
                assert len({cells[l,0,h,b][0] for h in HORIZONS}) == 1
                reuse_counts = [cells[l,0,h,b][1] for h in HORIZONS]
                assert reuse_counts == sorted(reuse_counts)
            assert sum(cells[l,0,1,b][0] for b in range(1,11)) <= 949*2048
        for h in HORIZONS:
            for b in range(1,11):
                valid_layers = [l for l in range(36) if cells[l,0,h,b][0] > 0]
                assert valid_layers, (d, trace, b)
                p = mean(cells[l,0,h,b][1]/cells[l,0,h,b][0] for l in valid_layers)
                prompts.append(dict(domain=d, trace=trace, horizon=h, bucket=b, reuse_pct=100*p, contributing_layers=len(valid_layers), departure_events=sum(cells[l,0,h,b][0] for l in range(36)), min_layer_events=min(cells[l,0,h,b][0] for l in range(36))))
        provenance.append(dict(manifest=str(path.relative_to(ROOT)), trace=m['trace'], trace_bytes=m['trace_bytes'],
                               metadata_id=m['meta'].get('_id'), script_sha256=m['script_sha256']))
    assert all(sum(dd == d for dd,t in seen) == 5 for d in DOMAINS), seen
    avg = []
    for d in DOMAINS:
        for h in HORIZONS:
            for b in range(1,11):
                v = [r['reuse_pct'] for r in prompts if (r['domain'],r['horizon'],r['bucket']) == (d,h,b)]
                avg.append(dict(domain=d,horizon=h,bucket=b,mean_pct=mean(v),min_pct=min(v),max_pct=max(v), departure_events=sum(r['departure_events'] for r in prompts if (r['domain'],r['horizon'],r['bucket'])==(d,h,b)), min_layer_events=min(r['min_layer_events'] for r in prompts if (r['domain'],r['horizon'],r['bucket'])==(d,h,b))))
    save(out/'per_prompt.csv',prompts)
    save(out/'averages.csv',avg)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    plt.rcParams.update({'font.size':16,'axes.titlesize':22,'axes.titleweight':'bold'})
    fig,axes=plt.subplots(1,3,figsize=(16,5.4),sharey=True)
    for ax,d in zip(axes,DOMAINS):
        for h,color in zip(HORIZONS,['#0072b2','#d95f02','#009e73','#cc79a7']):
            rows=[r for r in avg if r['domain']==d and r['horizon']==h]
            ax.plot(range(1,11),[r['mean_pct'] for r in rows],color=color,marker='o',label=f'{h} step'+('s' if h>1 else ''),linewidth=2)
            ax.fill_between(range(1,11),[r['min_pct'] for r in rows],[r['max_pct'] for r in rows],color=color,alpha=.1)
        ax.set_title({'code':'Code','icl':'ICL','multidoc':'Multi-doc'}[d])
        ax.set_xticks([1,2,4,6,8,10])
        ax.set_ylim(0,100)
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Return after departure (%)')
    fig.supxlabel('Last-access attention decile (1 = highest; 10 = lowest)',y=.12)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.18,1,1))
    for ext in ['png','pdf']:
        fig.savefig(out/f'departure_reuse.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    lines=['# Return after leaving the selected set: K=2048 pilot','','All 15 traces completed, with five prompts per domain, 1000 steps and 36 layers. All 21,600 layer/horizon/decile cells pass coverage and horizon-monotonicity checks.','',
        'An event is a token selected at step t but absent at t+1. Return within h steps means selection at least once from t+2 through t+1+h. Origins t=0..948 give all horizons a complete future window. Rank is measured among the full selected set at t, before filtering to departing tokens. Repeated departures by a token count as separate events.','',
        'Layer probabilities are averaged equally within each prompt (excluding layers with zero events for that bucket), then five prompt means are averaged equally per domain. Shading shows the range of prompt means, not a confidence interval. Event counts and contributing layers are saved in the CSVs.','',
        '![Return after departure](departure_reuse.png)','','## Highest versus lowest last-access attention decile','',
        '| Domain | Horizon after departure | Highest decile return % | Lowest decile return % | Difference (pp) |','|---|---:|---:|---:|---:|']
    for d in DOMAINS:
        for h in HORIZONS:
            a=next(r['mean_pct'] for r in avg if (r['domain'],r['horizon'],r['bucket'])==(d,h,1))
            b=next(r['mean_pct'] for r in avg if (r['domain'],r['horizon'],r['bucket'])==(d,h,10))
            lines.append(f'| {d} | {h} | {a:.2f} | {b:.2f} | {a-b:.2f} |')
            print(d,h,round(a,3),round(b,3),flush=True)
    lines += ['', '## Findings', '', 'The highest versus lowest decile has a 10.59 pp next-step return advantage in code, 5.92 pp in ICL, and 11.39 pp in multi-doc. However, the relationship is not strictly monotonic: middle deciles often exceed the highest decile at longer horizons. At 50 steps, the top-versus-bottom advantage is 3.79 pp, 0.15 pp, and 3.82 pp respectively. This supports a short-term association beyond equal last-access recency, not a universal ordering of eviction value by last attention rank.', '', 'All 36 layers contribute for every prompt and bucket. The highest decile contains 519,668 code, 780,221 ICL, and 795,460 multi-doc departure events; the smallest individual prompt-layer count is 69. These repeated events do not replace the five prompts per domain as the replication unit.', '', '## Event counts', '', '| Domain | Decile | Departure events across five prompts | Minimum events in a prompt-layer |', '|---|---:|---:|---:|']
    for r in avg:
        if r['horizon']==1:
            lines.append(f"| {r['domain']} | {r['bucket']} | {r['departure_events']} | {r['min_layer_events']} |")
    lines += ['', '## Interpretation limits', '',
        'This is a retrospective pilot of five filename-selected prompts per domain, not a random sample. All departing tokens have the same last-access recency at departure. Rank?return associations can support a signal beyond last-access recency, but do not control for historical frequency, token age, or other attributes. Conditioning on departure selects a different population from the first pilot; the two probability curves should not be compared as if their denominators matched.', '',
        'Departing tokens are candidates for future eviction only if resident; this analysis does not simulate residency. It does not establish the optimality of the decay formula or cover candidates absent for longer. Event counts are correlated repeated observations, not independent sample sizes. No significance claim is made.', '',
        '[Per-prompt values and counts](per_prompt.csv) ? [Domain averages and counts](averages.csv) ? [Provenance](provenance.json) ? [Vector figure](departure_reuse.pdf)', '', 'Reproduce: `python scripts/summarize_departure_reuse.py`. No simulations are rerun.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
