"""Audit and plot the balanced K=2048 rank/reuse pilot."""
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
    source = ROOT / 'results/rank_reuse_ecvZxE38'
    out = ROOT / 'results/rank_reuse_summary'
    out.mkdir(exist_ok=True)
    prompts, provenance, seen = [], [], set()
    script_hash = hashlib.sha256((ROOT/'scripts/analyze_rank_reuse.py').read_bytes()).hexdigest()
    for path in sorted(source.rglob('manifest.json')):
        m = json.loads(path.read_text())
        assert m['status'] == 'complete' and m['shape'] == [1000, 36, 1, 2048], path
        assert m['origin_steps'] == 950 and m['horizons'] == HORIZONS
        assert m['script_sha256'] == script_hash, 'Analysis source hash mismatch'
        d, trace = m['domain'], Path(m['trace']).name
        assert d in DOMAINS and (d, trace) not in seen
        seen.add((d, trace))
        cells = {}
        for r in csv.DictReader((path.parent/'rank_reuse.csv').open()):
            assert r['domain'] == d and r['trace'] == trace
            key = tuple(int(r[x]) for x in ['layer', 'group', 'horizon', 'bucket'])
            assert key not in cells
            n, reused = int(r['accesses']), int(r['reused'])
            assert 0 <= reused <= n and n > 0
            assert abs(float(r['probability']) - reused/n) < 1e-12
            cells[key] = (n, reused)
        assert set(cells) == {(l,0,h,b) for l in range(36) for h in HORIZONS for b in range(1,11)}
        for l in range(36):
            for b in range(1,11):
                assert len({cells[l,0,h,b][0] for h in HORIZONS}) == 1
                reuse_counts = [cells[l,0,h,b][1] for h in HORIZONS]
                assert reuse_counts == sorted(reuse_counts)
            assert sum(cells[l,0,1,b][0] for b in range(1,11)) <= 950*2048
        for h in HORIZONS:
            for b in range(1,11):
                p = mean(cells[l,0,h,b][1]/cells[l,0,h,b][0] for l in range(36))
                prompts.append(dict(domain=d, trace=trace, horizon=h, bucket=b, reuse_pct=100*p))
        provenance.append(dict(manifest=str(path.relative_to(ROOT)), trace=m['trace'], trace_bytes=m['trace_bytes'],
                               metadata_id=m['meta'].get('_id'), script_sha256=m['script_sha256']))
    assert all(sum(dd == d for dd,t in seen) == 5 for d in DOMAINS), seen
    avg = []
    for d in DOMAINS:
        for h in HORIZONS:
            for b in range(1,11):
                v = [r['reuse_pct'] for r in prompts if (r['domain'],r['horizon'],r['bucket']) == (d,h,b)]
                avg.append(dict(domain=d,horizon=h,bucket=b,mean_pct=mean(v),min_pct=min(v),max_pct=max(v)))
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
    axes[0].set_ylabel('Selected again within horizon (%)')
    fig.supxlabel('Attention-rank decile (1 = highest attention; 10 = lowest)',y=.12)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.18,1,1))
    for ext in ['png','pdf']:
        fig.savefig(out/f'rank_reuse.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    lines=['# Attention rank and future reuse: K=2048 pilot','','All 15 traces completed: five prompts each for code, ICL, and multi-document workloads; 1000 steps and 36 layers per trace. All 21,600 layer/horizon/decile cells pass completeness, probability, and horizon-monotonicity checks. Analysis source hashes match the local script.','',
        'Origins are steps 0–949 for every horizon, with future accesses observed through step 999. Reuse excludes the current step. Tokens are sorted by descending current attention score with stable ties, then split into ten approximately equal rank buckets. Each layer probability is averaged equally within a prompt; five prompt means are averaged equally within a domain. Shading shows the minimum–maximum across the five prompt means, not a confidence interval.','',
        '![Rank versus reuse](rank_reuse.png)','','## Highest versus lowest attention decile','',
        '| Domain | Horizon | Highest decile reuse % | Lowest decile reuse % | Difference (pp) |','|---|---:|---:|---:|---:|']
    for d in DOMAINS:
        for h in HORIZONS:
            a=next(r['mean_pct'] for r in avg if (r['domain'],r['horizon'],r['bucket'])==(d,h,1))
            b=next(r['mean_pct'] for r in avg if (r['domain'],r['horizon'],r['bucket'])==(d,h,10))
            lines.append(f'| {d} | {h} | {a:.2f} | {b:.2f} | {a-b:.2f} |')
            print(d,h,round(a,3),round(b,3),flush=True)
    lines += ['','## Interpretation and limits','',
        'This is a retrospective, descriptive pilot. The five prompts were selected by filename order before viewing reuse outcomes, not sampled randomly. All compared tokens are selected at the origin step, so their last-access time is equal. An association between rank and future reuse supports rank as an additional predictive signal, but does not establish a causal effect or the optimality of the Attention-Recency decay formula.','',
        'Currently selected tokens are protected from eviction. This analysis does not measure reuse after a token leaves the selected set, nor does it directly test replacement decisions among eligible residents. Token age, historical frequency, and other attributes are not controlled. Temporal-overlap curves were not part of this pilot.','',
        '[Per-prompt values](per_prompt.csv) · [Domain averages and ranges](averages.csv) · [Provenance](provenance.json) · [Vector figure](rank_reuse.pdf)','','Reproduce: `python scripts/summarize_rank_reuse.py`. No trace processing or simulations are rerun.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
