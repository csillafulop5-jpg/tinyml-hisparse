import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
from hisim.synthetic import make_synthetic_trace
from scripts.experiment_cli import prepare, completed_metrics, ROOT


@pytest.fixture(autouse=True)
def preserve_policy_registry():
    # Config validation loads plugins; do not change other tests' registry.
    from hisim import POLICIES
    original = POLICIES.copy()
    yield
    POLICIES.clear()
    POLICIES.update(original)


def test_slurm_submission_uses_task_interface(tmp_path, monkeypatch):
    from scripts import experiment_cli as cli
    plan={'tasks':[{'trace':'placeholder'}],'config':{},'sources':{}}
    monkeypatch.setattr(cli,'prepare',lambda args:plan)
    cluster=tmp_path/'cluster.json'
    cluster.write_text(json.dumps(dict(partition='cpu',memory='8G',time='01:00:00',parallel=2,python='/env/bin/python',setup='module load python')))
    out=tmp_path/'output space'
    monkeypatch.setattr(sys,'argv',['evaluate.py','submit','--config','unused','--out',str(out),'--cluster-config',str(cluster)])
    commands=[]
    monkeypatch.setattr(cli.subprocess,'check_output',lambda cmd,**kwargs:commands.append(cmd) or '12345\n')
    cli.main()
    assert commands[0][0]=='sbatch' and '--array=0-0%2' in commands[0]
    assert 'task --input' in (out/'array.sh').read_text()
    assert '${SLURM_ARRAY_TASK_ID}' in (out/'array.sh').read_text()
    assert (out/'job_id.txt').read_text()=='12345'


def test_demo_report_resume_and_incomplete_rejection(tmp_path):
    entry = ROOT/'scripts/evaluate.py'
    subprocess.run([sys.executable,str(entry),'demo','--out',str(tmp_path/'demo')],check=True)
    out=tmp_path/'demo/evaluation'
    assert (out/'REPORT.md').exists()
    before=(out/'averages.csv').read_bytes()
    subprocess.run([sys.executable,str(entry),'run','--config',str(tmp_path/'demo/demo.json'),
                    '--trace-root',str(tmp_path/'demo'),'--out',str(out),'--resume'],check=True)
    assert before==(out/'averages.csv').read_bytes()
    pointer=json.loads((out/'task_0000/complete.json').read_text())
    metrics=out/'task_0000'/pointer['attempt']/'metrics.csv'
    metrics.write_text(metrics.read_text().splitlines()[0]+'\n')
    with pytest.raises(AssertionError): completed_metrics(out,0)


def test_wrong_k_and_unknown_config_rejected(tmp_path):
    make_synthetic_trace(steps=10,layers=1,k=16,prompt_len=128,sink=1,recent=2).save(tmp_path/'trace.npz')
    cfg={'name':'test','traces':{'expected_k':32,'expected_steps':10,'groups':[{'domain':'test','pattern':'*.npz','expected_count':1}]},
         'evaluation':{'policies':['lru-hisparse'],'cache_ratios':[1,2]}}
    path=tmp_path/'config.json';path.write_text(json.dumps(cfg))
    args=SimpleNamespace(config=str(path),trace_root=str(tmp_path))
    with pytest.raises(AssertionError,match='Wrong collected K'): prepare(args)
    cfg['traces']['expected_k']=16;cfg['unknown']=True;path.write_text(json.dumps(cfg))
    with pytest.raises(AssertionError,match='Unknown config'): prepare(args)


@pytest.mark.parametrize("policy,tau", [("attention-recency-tau50", 50), ("attention-recency-tau100", 100)])
def test_fixed_tau_variants_with_shared_cache(policy, tau, monkeypatch):
    import numpy as np
    from scripts.bench import load_policy_files
    from hisim import POLICIES, simulate
    load_policy_files([])
    monkeypatch.setenv("ATTENTION_ALPHA", "0.1")
    monkeypatch.setenv("ATTENTION_DECAY", "0.8")
    monkeypatch.setenv("RECENCY_TAU", "7")
    cache = POLICIES[policy]()
    cache.reset(128, [], np.array([], dtype=int), None)
    assert (cache.alpha, cache.decay, cache.tau) == (0.5, 0.99, tau)
    trace = make_synthetic_trace(steps=30, layers=2, k=16, prompt_len=128, sink=1, recent=2)
    trace.scores = np.random.default_rng(42).random(trace.selected.shape).astype(np.float32)
    fixed = simulate(trace, policy, 32, seed=0)
    monkeypatch.setenv("ATTENTION_ALPHA", "0.5")
    monkeypatch.setenv("ATTENTION_DECAY", "0.99")
    monkeypatch.setenv("RECENCY_TAU", str(tau))
    configured = simulate(trace, "attention-recency", 32, seed=0)
    np.testing.assert_array_equal(fixed.misses, configured.misses)
    np.testing.assert_array_equal(fixed.counts, configured.counts)
