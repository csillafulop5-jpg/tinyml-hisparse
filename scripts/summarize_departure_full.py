"""Audit and plot the K=2048 departure/return pilot."""
import numpy as np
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
    source = ROOT / 'results/departure_full_blD7saGC'
    out = ROOT / 'results/departure_full_summary'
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
    assert all(sum(dd == d for dd,t in seen) == 40 for d in DOMAINS), seen
    # Verify the full cohort against original policy evaluations.
    expected = {(r['domain'], r['trace']) for r in csv.DictReader((ROOT/'results/integrated_capacity/per_trace.csv').open())}
    assert seen == expected
    pilot = list(csv.DictReader((ROOT/'results/departure_reuse_summary/per_prompt.csv').open()))
    lookup = {(r['domain'],r['trace'],r['horizon'],r['bucket']):r for r in prompts}
    for r in pilot:
        actual = lookup[r['domain'],r['trace'],int(r['horizon']),int(r['bucket'])]
        assert abs(actual['reuse_pct']-float(r['reuse_pct'])) < 1e-10
        assert actual['departure_events'] == int(r['departure_events'])
    avg, contrasts = [], []
    rng = np.random.default_rng(20261211)
    for d in DOMAINS:
        traces = sorted(t for dd,t in seen if dd==d)
        matrix = np.array([[[lookup[d,t,h,b]['reuse_pct'] for b in range(1,11)] for h in HORIZONS] for t in traces])
        # Resample whole prompts, preserving paired buckets/horizons.
        indices = rng.integers(0,40,size=(10000,40))
        boot = matrix[indices].mean(axis=1)
        lo, hi = np.percentile(boot,[2.5,97.5],axis=0)
        for i,h in enumerate(HORIZONS):
            delta = matrix[:,i,0]-matrix[:,i,9]
            ci = np.percentile(boot[:,i,0]-boot[:,i,9],[2.5,97.5])
            pilot_rows = [r for r in pilot if r['domain']==d and int(r['horizon'])==h]
            pilot_delta = mean(float(r['reuse_pct']) for r in pilot_rows if r['bucket']=='1')-mean(float(r['reuse_pct']) for r in pilot_rows if r['bucket']=='10')
            contrasts.append(dict(domain=d,horizon=h,top_pct=matrix[:,i,0].mean(),bottom_pct=matrix[:,i,9].mean(),difference_pp=delta.mean(),ci_low=ci[0],ci_high=ci[1],positive_prompts=int((delta>0).sum()),prompts=40,pilot_difference_pp=pilot_delta))
            for j,b in enumerate(range(1,11)):
                rows=[lookup[d,t,h,b] for t in traces]
                avg.append(dict(domain=d,horizon=h,bucket=b,mean_pct=matrix[:,i,j].mean(),ci_low=lo[i,j],ci_high=hi[i,j],departure_events=sum(r['departure_events'] for r in rows),min_layer_events=min(r['min_layer_events'] for r in rows)))
    save(out/'per_prompt.csv',prompts)
    save(out/'averages.csv',avg)
    save(out/'paired_comparisons.csv',contrasts)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    plt.rcParams.update({'font.size':16,'axes.titlesize':22,'axes.titleweight':'bold'})
    fig,axes=plt.subplots(1,3,figsize=(16,5.4),sharey=True)
    for ax,d in zip(axes,DOMAINS):
        for h,color in zip(HORIZONS,['#0072b2','#d95f02','#009e73','#cc79a7']):
            rows=[r for r in avg if r['domain']==d and r['horizon']==h]
            ax.plot(range(1,11),[r['mean_pct'] for r in rows],color=color,marker='o',label=f'{h} step'+('s' if h>1 else ''),linewidth=2)
            ax.fill_between(range(1,11),[r['ci_low'] for r in rows],[r['ci_high'] for r in rows],color=color,alpha=.15)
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
    lines=['# Full K=2048 departure-return analysis','','## Audit and method','','All 120 runs completed, 40 prompts per domain. All 172,800 layer/horizon/decile cells passed checks for completeness, count/probability consistency and monotonic return counts across horizons. Trace filenames match the original policy-evaluation cohort; analysis source hashes match locally. All 15 pilot prompts reproduce their prior probabilities and event counts.','',
        'A departure is selection at t followed by absence at t+1. Return within h steps means selection during t+2 through t+1+h. All horizons use origins t=0..948, providing complete follow-up. Attention decile is measured within the full selection at t, before filtering departures. Repeated departures count as separate events.','',
        'Average probabilities equally across contributing layers within each prompt, then equally across 40 prompts per domain. Zero-event layers are omitted; contributing-layer counts are included in the CSV. Bands are pointwise 95% percentile bootstrap intervals from 10,000 whole-prompt resamples, seed 20261211. The same prompt resample is used across buckets and horizons, including for paired differences. They are not simultaneous intervals or adjusted for multiple comparisons.','',
        '![Full departure analysis](departure_reuse.png)','','## Highest minus lowest attention decile','','| Domain | Horizon | Top return % | Bottom return % | Difference pp (95% CI) | Positive prompts | Pilot difference pp |','|---|---:|---:|---:|---|---:|---:|']
    for r in contrasts:
        lines.append(f"| {r['domain']} | {r['horizon']} | {r['top_pct']:.2f} | {r['bottom_pct']:.2f} | {r['difference_pp']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}] | {r['positive_prompts']}/40 | {r['pilot_difference_pp']:.2f} |")
        print(r,flush=True)
    lines += ['', '## Limits', '', 'These are retrospective associations at equal last-access recency, not causal effects or validation of the precise decay formula. Departure conditioning changes the population relative to unconditional reuse analysis. Residency is not simulated, and candidates absent for longer are not studied. Historical frequency and token age are not controlled. The 15 pilot prompts are included in the full 120, so this is an expansion rather than an independent replication. Bootstrap intervals quantify between-prompt variability under resampling of this cohort; they do not establish representativeness of other models or datasets.', '', '[Per-prompt values](per_prompt.csv) | [Domain averages, intervals and event counts](averages.csv) | [Paired contrasts](paired_comparisons.csv) | [Provenance](provenance.json) | [Vector figure](departure_reuse.pdf)', '', 'Reproduce: `python scripts/summarize_departure_full.py`. No simulations are rerun.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Contributing layers range:',min(r['contributing_layers'] for r in prompts),max(r['contributing_layers'] for r in prompts))


if __name__=='__main__':
    main()
