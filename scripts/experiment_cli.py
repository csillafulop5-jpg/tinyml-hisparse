"""Configuration and execution interface around the existing evaluator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import glob
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid
import zipfile
from collections import defaultdict
from statistics import mean
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def prepare(args):
    config = json.loads(Path(args.config).read_text())
    assert set(config) <= {'name', 'description', 'traces', 'evaluation'}, 'Unknown config field'
    spec, evaluation = config['traces'], config['evaluation']
    assert set(spec) <= {'root', 'groups', 'expected_k', 'expected_steps'}
    assert set(evaluation) <= {'policies', 'cache_ratios', 'seed', 'policy_parameters'}
    from scripts.bench import load_policy_files
    from hisim import POLICIES
    load_policy_files([])
    assert evaluation['policies'] and len(set(evaluation['policies'])) == len(evaluation['policies'])
    assert set(evaluation['policies']) <= POLICIES.keys(), 'Unknown policy'
    assert evaluation['cache_ratios'] and all(np.isfinite(r) and r >= 1 for r in evaluation['cache_ratios'])
    assert len(set(evaluation['cache_ratios'])) == len(evaluation['cache_ratios'])
    parameters = evaluation.setdefault('policy_parameters', {})
    assert set(parameters) <= {'attention-recency'}, 'Only attention-recency supports configurable parameters'
    params = parameters.setdefault('attention-recency', {'alpha': .5, 'decay': .99, 'tau': 50})
    assert set(params) == {'alpha', 'decay', 'tau'}
    assert all(np.isfinite(v) for v in params.values()) and 0 <= params['alpha'] <= 1 and 0 <= params['decay'] <= 1 and params['tau'] > 0
    evaluation.setdefault('seed', 0)
    root = Path(args.trace_root or spec.get('root', 'traces')).resolve()
    tasks, seen = [], set()
    for group in spec['groups']:
        assert set(group) <= {'domain', 'pattern', 'expected_count', 'expected_k', 'expected_steps'}
        files = sorted(glob.glob(str(root / group['pattern']), recursive=True))
        assert files and len(files) == group['expected_count'], f"{group['domain']}: expected {group['expected_count']} traces, found {len(files)}"
        for name in files:
            p = Path(name).resolve()
            assert str(p) not in seen, f'Duplicate trace: {p}'
            seen.add(str(p))
            with zipfile.ZipFile(p) as z:
                with z.open('selected.npy') as f:
                    version = np.lib.format.read_magic(f)
                    shape, _, _ = (np.lib.format.read_array_header_1_0(f) if version == (1,0) else np.lib.format.read_array_header_2_0(f))
                assert shape[0] == group.get('expected_steps', spec.get('expected_steps', 1000))
                assert shape[-1] == group.get('expected_k', spec.get('expected_k')), f'Wrong collected K: {p}'
                if any(POLICIES[x].needs_scores for x in evaluation['policies']):
                    assert 'scores.npy' in z.namelist(), f'Scores missing: {p}'
            tasks.append(dict(trace=str(p), domain=group['domain'], k=shape[-1], steps=shape[0], layers=shape[1], bytes=p.stat().st_size, mtime=p.stat().st_mtime_ns))
    # Record code identity for resume; external trace identities use size/mtime.
    sources = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
               for folder in ['hisim','my_policies','scripts'] for p in (ROOT/folder).glob('*.py')}
    return dict(config=config, tasks=tasks, sources=sources)


def execute(out, index):
    plan = json.loads((out/'experiment.json').read_text())
    task = plan['tasks'][index]
    source = Path(task['trace'])
    assert (source.stat().st_size, source.stat().st_mtime_ns) == (task['bytes'],task['mtime']), 'Trace changed since planning'
    for path, digest in plan['sources'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest, 'Code changed since planning'
    base = out / f'task_{index:04}'
    base.mkdir(exist_ok=True)
    if (base/'complete.json').exists():
        completed_metrics(out, index)
        return
    attempt = base / ('attempt_' + uuid.uuid4().hex[:12])
    ev = plan['config']['evaluation']
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(('ATTENTION_', 'RECENCY_')):
            del env[key]
    params = ev['policy_parameters']['attention-recency']
    env.update(ATTENTION_ALPHA=str(params['alpha']), ATTENTION_DECAY=str(params['decay']), RECENCY_TAU=str(params['tau']), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    cmd = [sys.executable, '-u', str(ROOT/'scripts/evaluate.py'), '--traces', task['trace'], '--no-baselines', '--policies', *ev['policies'], '--ratios', *map(str,ev['cache_ratios']), '--seed',str(ev['seed']), '--out',str(attempt)]
    print(f"Task {index+1}/{len(plan['tasks'])}: {source.name}", flush=True)
    with attempt.with_suffix('.log').open('w') as log:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    write_json(base/'complete.json', {'attempt':attempt.name})
    completed_metrics(out,index)


def completed_metrics(out, index):
    plan = json.loads((out/'experiment.json').read_text())
    t, ev = plan['tasks'][index], plan['config']['evaluation']
    base = out/f'task_{index:04}'
    pointer = json.loads((base/'complete.json').read_text())['attempt']
    assert Path(pointer).name == pointer
    folder = base/pointer
    manifest = json.loads((folder/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['policies']==ev['policies']
    assert manifest['args']['seed']==ev['seed'] and manifest['args']['topk'] is None
    assert manifest['args']['ratios']==ev['cache_ratios']
    assert len(manifest['traces'])==1 and manifest['traces'][0]['path']==t['trace']
    cells = {}
    with (folder/'metrics.csv').open() as f:
        for r in csv.DictReader(f):
            if r['start']!='-1': continue
            assert int(r['stop'])==int(r['valid_steps'])==t['steps']
            key = (r['policy'],float(r['ratio']),int(r['layer']))
            assert key not in cells
            assert int(r['capacity'])==round(float(r['ratio'])*t['k'])
            cells[key] = float(r['mean_step_miss'])*100
    assert set(cells)=={(p,float(r),l) for p in ev['policies'] for r in ev['cache_ratios'] for l in range(t['layers'])}
    return cells


def report(out):
    plan = json.loads((out/'experiment.json').read_text())
    pooled = defaultdict(list)
    for i,t in enumerate(plan['tasks']):
        cells = completed_metrics(out,i)
        for p in plan['config']['evaluation']['policies']:
            for ratio in plan['config']['evaluation']['cache_ratios']:
                pooled[t['domain'],t['k'],float(ratio),p].append(mean(cells[p,float(ratio),l] for l in range(t['layers'])))
    rows=[]
    for (d,k,r,p),v in sorted(pooled.items()):
        lru=pooled.get((d,k,r,'lru-hisparse'))
        belady=pooled.get((d,k,r,'belady'))
        delta=mean(lru)-mean(v) if lru else None
        gap=mean(lru)-mean(belady) if lru and belady else 0
        rows.append(dict(domain=d,k=k,ratio=r,policy=p,prompts=len(v),miss_rate_pct=mean(v),improvement_pp=delta if delta is not None else '',gap_closed_pct=100*delta/gap if gap>1e-10 else ''))
    from scripts.evaluate import write_csv
    write_csv(out/'averages.csv',rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lines=['# '+plan['config']['name'], '', 'Complete run. Means weight layers equally within traces and traces equally within each domain/K group. Gap closed is computed from domain means; undefined at zero baseline gap.', '', '| Domain | K | Ratio | Policy | Miss % | Gap closed % |','|---|---:|---:|---|---:|---:|']
    for x in rows:
        gap=f"{x['gap_closed_pct']:.3f}" if x['gap_closed_pct']!='' else '—'
        lines.append(f"| {x['domain']} | {x['k']} | {x['ratio']:g} | {x['policy']} | {x['miss_rate_pct']:.3f} | {gap} |")
    for n,(domain,k) in enumerate(sorted({(x['domain'],x['k']) for x in rows})):
        fig, ax=plt.subplots(figsize=(9,6))
        for p in plan['config']['evaluation']['policies']:
            data=[x for x in rows if (x['domain'],x['k'],x['policy'])==(domain,k,p)]
            ax.plot([x['ratio'] for x in data],[x['miss_rate_pct'] for x in data],marker='o',label=p)
        ax.set(xlabel='Cache capacity / K',ylabel='Mean miss rate (%)',title=f'{domain}: K={k}')
        ax.legend(fontsize=8);fig.tight_layout()
        for ext in ['png','pdf']: fig.savefig(out/f'miss_rate_{n}.{ext}')
        plt.close(fig)
        lines += ['',f'![{domain}](miss_rate_{n}.png)']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Report: {out / "REPORT.md"}')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='command',required=True)
    for command in ['run','submit']:
        p=sub.add_parser(command)
        p.add_argument('--config',required=True);p.add_argument('--trace-root');p.add_argument('--out',required=True)
        p.add_argument('--dry-run',action='store_true');p.add_argument('--resume',action='store_true')
        if command=='run': p.add_argument('--workers',type=int,default=1)
        else: p.add_argument('--cluster-config',required=True)
    p=sub.add_parser('report');p.add_argument('--input',required=True)
    p=sub.add_parser('task');p.add_argument('--input',required=True);p.add_argument('--index',type=int,required=True)
    p=sub.add_parser('demo');p.add_argument('--out',required=True)
    args=ap.parse_args(sys.argv[1:])
    try:
        if args.command=='report': return report(Path(args.input).resolve())
        if args.command=='task': return execute(Path(args.input).resolve(),args.index)
        if args.command=='demo':
            from hisim.synthetic import make_synthetic_trace
            out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
            trace=make_synthetic_trace(steps=30,layers=2,k=16,prompt_len=128,sink=1,recent=2)
            trace.save(out/'demo.npz')
            cfg={'name':'Synthetic demo (not paper results)','traces':{'groups':[{'domain':'synthetic','pattern':'demo.npz','expected_count':1}],'expected_k':16,'expected_steps':30},'evaluation':{'policies':['lru-hisparse','belady','lfu'],'cache_ratios':[1,2,4]}}
            write_json(out/'demo.json',cfg)
            args.config=str(out/'demo.json');args.trace_root=str(out);args.out=str(out/'evaluation');args.resume=False;args.dry_run=False;args.workers=1;args.command='run'
        plan=prepare(args);out=Path(args.out).resolve()
        if args.dry_run:
            print(f"Validated {len(plan['tasks'])} traces; {len(plan['config']['evaluation']['policies'])} policies. No jobs launched.")
            return
        if out.exists():
            assert args.resume and json.loads((out/'experiment.json').read_text())==plan, 'Use a fresh output path, or --resume with identical inputs and code'
        else:
            out.mkdir(parents=True);write_json(out/'experiment.json',plan)
        if args.command=='run':
            assert args.workers>0
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(lambda i:execute(out,i),range(len(plan['tasks']))))
            report(out)
        else:
            cluster=json.loads(Path(args.cluster_config).read_text())
            assert set(cluster)=={'partition','memory','time','parallel','python','setup'}
            assert int(cluster['parallel'])>0
            script=out/'array.sh'
            script.write_text('#!/bin/bash\nset -euo pipefail\n'+cluster['setup']+'\n'+shlex.join([cluster['python'],str(ROOT/'scripts/evaluate.py'),'task','--input',str(out),'--index'])+' "${SLURM_ARRAY_TASK_ID}"\n',encoding='utf-8',newline='\n')
            cmd=['sbatch','--parsable','--cpus-per-task=1','--ntasks=1',f"--partition={cluster['partition']}",f"--mem={cluster['memory']}",f"--time={cluster['time']}",f"--array=0-{len(plan['tasks'])-1}%{cluster['parallel']}",f'--output={out}/slurm-%A_%a.log',str(script)]
            job=subprocess.check_output(cmd,text=True).strip();(out/'job_id.txt').write_text(job)
            print(f'Submitted {job}. When complete: python scripts/evaluate.py report --input {out}')
    except (AssertionError,ValueError,KeyError,FileNotFoundError,subprocess.CalledProcessError) as exc:
        ap.exit(1,f'Error: {exc}\n')
