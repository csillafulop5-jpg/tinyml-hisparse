"""Combine capacity runs and per-trace arrays, checking repeated results agree."""
import argparse,csv,gzip,json
from pathlib import Path
from collections import defaultdict
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

POLICIES=['lru-hisparse','belady','lfu','lru-2','arc','s3-fifo','LeCar','attention-recency']
LABELS=['LRU-HiSparse','Belady (offline)','LFU','LRU-2','ARC','S3-FIFO','LeCaR','Attention-recency']
PLOT_POLICIES=['lru-hisparse','belady','attention-recency','LeCar','arc','lru-2','lfu','s3-fifo']
PLOT_COLORS={
 'lru-hisparse':'#888888', 'belady':'#111111', 'attention-recency':'#d95f02',
 'LeCar':'#0072b2', 'arc':'#009e73', 'lru-2':'#cc79a7',
 'lfu':'#56b4e9', 's3-fifo':'#e69f00'}
PLOT_LABELS={p:LABELS[POLICIES.index(p)] for p in POLICIES}
PLOT_LABELS['lru-hisparse']='LRU-HiSparse (baseline)'
RATIOS=[1,1.5,2,3,4]
DOMAINS=['code','icl','multidoc']

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--old',type=Path,required=True)
 ap.add_argument('--rerun',type=Path,required=True)
 ap.add_argument('--arrays',type=Path,required=True)
 ap.add_argument('--out',type=Path,required=True)
 a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
 values={}; identities={}; sources=[]; duplicates=0
 paths=list(a.old.glob('*/capacity/manifest.json'))+list(a.rerun.glob('*/capacity/manifest.json'))+list(a.arrays.rglob('manifest.json'))
 for path in paths:
  m=json.loads(path.read_text()); folder=path.parent
  domain=next(d for d in DOMAINS if d in path.parts)
  assert m['args']['seed']==0
  assert not m['policy_environment'], 'Different policy environment requires review'
  for t in m['traces']:
   c=json.loads(t['cohort'])
   assert c['topk']==2048 and c['steps']==1000 and c['layers']==36 and c['groups']==1 and c['context']==100000
   key=(domain,t['trace']); identity=(t['cohort'],t['meta'].get('_id'),t['bytes'])
   if key in identities: assert identities[key]==identity, f'Trace identity mismatch: {key}'
   identities[key]=identity
  p=folder/'metrics.csv'; f=p.open(newline='') if p.exists() else gzip.open(folder/'metrics.csv.gz','rt',newline='')
  grouped=defaultdict(dict)
  with f:
   for r in csv.DictReader(f):
    if r['start']!='-1': continue
    assert int(r['stop'])==int(r['valid_steps'])==1000
    key=(domain,r['trace'],float(r['ratio']),r['policy']); layer=int(r['layer'])
    assert layer not in grouped[key]
    grouped[key][layer]=float(r['mean_step_miss'])*100
  for key,layers in grouped.items():
   assert set(layers)==set(range(36)), f'Incomplete layers: {key}'
   v=mean(layers.values())
   if key in values:
    assert abs(values[key]-v)<1e-10, f'Repeated result differs: {key}'
    duplicates+=1
   values[key]=v
  sources.append(dict(path=str(path),status=m['status'],simulations=len(grouped),source_sha256=m['source_sha256']))
 rows=[]; per_trace=[]; counts={}
 for d in DOMAINS:
  ids=sorted(t for domain,t in identities if domain==d); counts[d]=len(ids)
  for t in ids:
   for r in RATIOS:
    for p in POLICIES: assert (d,t,r,p) in values, f'Missing: {d,t,r,p}'
    b=values[d,t,r,'belady']; l=values[d,t,r,'lru-hisparse']
    for p in POLICIES:
     v=values[d,t,r,p]
     assert v>=b-1e-9
     if r==1: assert abs(v-l)<1e-9
     per_trace.append(dict(domain=d,trace=t,ratio=r,policy=p,miss_rate_pct=v))
  for r in RATIOS:
   av={p:mean(values[d,t,r,p] for t in ids) for p in POLICIES}
   for p in POLICIES:
    delta=av['lru-hisparse']-av[p]; gap=av['lru-hisparse']-av['belady']
    rows.append(dict(domain=d,prompts=len(ids),ratio=r,capacity=int(2048*r),policy=p,miss_rate_pct=av[p],improvement_pp=delta,gap_closed_pct=100*delta/gap if gap>1e-12 else '',wins_vs_lru=sum(values[d,t,r,p]<values[d,t,r,'lru-hisparse']-1e-9 for t in ids)))
 for name,rs in [('averages.csv',rows),('per_trace.csv',per_trace)]:
  with (a.out/name).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
 (a.out/'provenance.json').write_text(json.dumps(dict(sources=sources,matching_duplicate_simulations=duplicates,prompts=counts),indent=2))
 lines=['# Integrated policy capacity comparison','','K=2048; target context 100k; 1,000 decode steps; 36 layers; seed 0. Each domain uses all 40 prompts across all eight policies and five cache ratios. Means weight prompts equally.','',
 'The two reruns and all 120 array tasks are complete. Earlier partial results are retained only where consistent: repeated per-trace results agree within 1e-10 percentage points. No policies beat Belady, and all policies tie at 1×K.','',
 'Gap closed = 100 × (LRU-HiSparse mean − policy mean) / (LRU-HiSparse mean − Belady mean). These are ratios of averaged miss rates, not averages of per-prompt ratios. At 1×K the denominator is zero, so gap closed is undefined. Negative values mean worse than LRU-HiSparse.','',
 'These are batched trace-replay implementations, not model-quality or latency measurements. LeCaR uses one random seed; no claim about variability across seeds is made.','']
 lines += ['## Cross-domain summary', '',
           'This table averages the three domain means, so each domain has equal weight.', '',
           '| Cache ratio | Best online policy | Mean improvement over LRU-HiSparse (pp) | Mean gap closed |',
           '|---:|---|---:|---:|']
 for ratio in RATIOS[1:]:
  candidates=[]
  for p in POLICIES[2:]:
   rs=[r for r in rows if r['ratio']==ratio and r['policy']==p]
   candidates.append((mean(r['improvement_pp'] for r in rs),
                      mean(r['gap_closed_pct'] for r in rs),p))
  improvement,gap,p=max(candidates)
  lines.append(f'| {ratio:g} | {LABELS[POLICIES.index(p)]} | {improvement:.2f} | {gap:.2f}% |')
 lines += ['', '### Cross-domain mean miss rates', '',
           '| Cache ratio | ' + ' | '.join(LABELS) + ' |',
           '|---:|' + '---:|' * len(POLICIES)]
 for ratio in RATIOS:
  values=[]
  for p in POLICIES:
   rs=[r for r in rows if r['ratio']==ratio and r['policy']==p]
   values.append(mean(r['miss_rate_pct'] for r in rs))
  lines.append(f'| {ratio:g} | ' + ' | '.join(f'{v:.2f}%' for v in values) + ' |')
 lines += ['', '### Cross-domain policy benefit and gap closed', '',
           '| Cache ratio | Policy | Mean miss rate | Improvement over LRU-HiSparse (pp) | Mean gap closed |',
           '|---:|---|---:|---:|---:|']
 for ratio in RATIOS:
  for p in POLICIES:
   rs=[r for r in rows if r['ratio']==ratio and r['policy']==p]
   miss=mean(r['miss_rate_pct'] for r in rs)
   improvement=mean(r['improvement_pp'] for r in rs)
   gaps=[r['gap_closed_pct'] for r in rs if r['gap_closed_pct']!='']
   gap='—' if not gaps else f'{mean(gaps):.2f}%'
   lines.append(f'| {ratio:g} | {LABELS[POLICIES.index(p)]} | {miss:.2f}% | {improvement:.2f} | {gap} |')
 lines.append('')
 for metric,title,ylabel in [('improvement_pp','Policy benefit versus cache capacity','Improvement over LRU-HiSparse (pp)'),('gap_closed_pct','Gap closed versus cache capacity','Gap closed toward Belady (%)'),('miss_rate_pct','Average miss rate versus cache capacity','Mean miss rate (%)')]:
  fig,axes=plt.subplots(1,3,figsize=(15,6.25),sharey=True)
  for ax,d in zip(axes,DOMAINS):
   for p in PLOT_POLICIES:
    if metric!='miss_rate_pct' and p in ('lru-hisparse','belady'):continue
    rs=[r for r in rows if r['domain']==d and r['policy']==p and r[metric]!='']
    ax.plot([r['ratio'] for r in rs],[r[metric] for r in rs],marker='o',
            label=PLOT_LABELS[p],color=PLOT_COLORS[p],
            linestyle='--' if p=='lru-hisparse' else '-')
   if metric!='miss_rate_pct':ax.axhline(0,color='#888888',lw=.7)
   ax.set_title(f'{d} (40 prompts)', fontsize=14, fontweight='bold')
   ax.set_xticks(RATIOS);ax.set_xlabel('Cache capacity / K');ax.grid(alpha=.2)
  axes[0].set_ylabel(ylabel)
  fig.suptitle(title+' — K=2048', fontsize=19, fontweight='bold')
  fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4)
  fig.tight_layout(rect=[0,.13,1,.94])
  fig.savefig(a.out/f'{metric}.png',dpi=180);fig.savefig(a.out/f'{metric}.pdf');plt.close(fig)
  lines += [f'## {title}','',f'![{title}]({metric}.png)','']
 for d in DOMAINS:
  lines += [f'## {d}: mean miss rates (%)','','| Cache ratio | '+' | '.join(LABELS)+' |','|---|'+'---:|'*8]
  for ratio in RATIOS:
   rs=[r for r in rows if r['domain']==d and r['ratio']==ratio]
   lines.append(f'| {ratio:g} | '+' | '.join(f'{r["miss_rate_pct"]:.2f}' for r in rs)+' |')
  lines += ['',f'### {d}: policy benefit and gap closed','','| Ratio | Policy | Improvement (pp) | Gap closed | Wins vs LRU-HiSparse |','|---:|---|---:|---:|---:|']
  for r in rows:
   if r['domain']!=d or r['policy'] in POLICIES[:2]:continue
   g='—' if r['gap_closed_pct']=='' else f'{r["gap_closed_pct"]:.2f}%'
   lines.append(f'| {r["ratio"]:g} | {LABELS[POLICIES.index(r["policy"])]} | {r["improvement_pp"]:.2f} | {g} | {r["wins_vs_lru"]}/40 |')
  lines.append('')
 lines+=['## Reproducibility','','[Averages](averages.csv), [per-trace results](per_trace.csv), and [source manifests and code hashes](provenance.json). Original array results were read from Downloads; these derived CSVs are self-contained. No simulation was rerun.']
 (a.out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print('Verified:',counts,'duplicate simulations:',duplicates)
 print('Report:', a.out/'REPORT.md')
if __name__=='__main__':main()
