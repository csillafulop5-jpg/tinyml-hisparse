"""Independent pipeline checks: known access patterns and continuous replay."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hisim import Trace, simulate
from scripts.evaluate import diagnostics, result_rows, write_csv
from scripts.analyze_evaluation import analyze, compare


def test_known_access_diagnostics():
    trace = Trace(np.array([[[0, 1]], [[1, 2]], [[0, 2]], [[0, 2]]]), prompt_len=10)
    row = diagnostics(trace, window=2, prefix=1, recent=2)[0]
    assert row['adjacent_overlap'] == pytest.approx(2 / 3)
    assert row['observed_gap_count'] == 5
    assert row['observed_gap_mean'] == pytest.approx(6 / 5)
    assert row['observed_gap_median'] == 1
    assert row['working_set_mean'] == 2.5
    assert row['prefix_fraction'] == 3 / 8
    assert row['recent_fraction'] == 0


def test_windows_preserve_cache_and_counts():
    trace = Trace(np.array([[[0, 1]]] * 6), prompt_len=100)
    result = simulate(trace, 'lru-hisparse', 4)
    full, *windows = list(result_rows(result, 2))
    assert full['misses'] == sum(r['misses'] for r in windows)
    assert full['selections'] == sum(r['selections'] for r in windows)
    assert windows[1]['misses'] == 0  # restarting would introduce two misses
    assert windows[2]['misses'] == 0


def test_zero_baseline_gap_is_undefined():
    assert compare(.2, .2, .2)['gap_closed'] == ''


def test_report_paired_summary_and_cohorts(tmp_path):
    manifest = {'status': 'complete', 'traces': []}
    rows, access = [], []
    # Unequal step counts belong in separate cohorts; two prompts share cohort a.
    for tid, cohort, rates in [('one', 'a', [.4, .2, .3]),
                               ('two', 'a', [.2, .1, .25]), ('three', 'b', [.8, .4, .6])]:
        manifest['traces'].append({'trace_id': tid, 'trace': tid})
        common = dict(trace_id=tid, trace=tid, cohort=cohort, domain='test')
        for policy, rate in zip(['lru-hisparse', 'belady', 'candidate'], rates):
            rows.append(dict(**common, policy=policy, ratio=2., layer=0, start=-1, stop=10,
                             mean_step_miss=rate, valid_steps=10))
        access.append(dict(**common, layer=0, adjacent_overlap=.5, observed_gap_mean=2,
                           working_set_mean=3, prefix_fraction=.1, recent_fraction=.2))
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    write_csv(tmp_path / 'metrics.csv', rows)
    write_csv(tmp_path / 'access.csv', access)
    summary = analyze(tmp_path)
    r = next(r for r in summary if r['cohort'] == 'a' and r['scope'] == 'ALL' and r['policy'] == 'candidate')
    assert r['traces'] == 2
    assert r['wins'] == 1
    assert r['miss_rate'] == pytest.approx(.275)
    assert r['improvement_pp'] == pytest.approx(2.5)
    assert r['gap_closed'] == pytest.approx(1 / 6)
    assert (tmp_path / 'report.html').exists()


def test_incomplete_run_not_reported(tmp_path):
    (tmp_path / 'manifest.json').write_text('{"status": "running"}')
    with pytest.raises(ValueError, match='incomplete'):
        analyze(tmp_path)


def test_cli_end_to_end_without_scores(tmp_path):
    trace_path = tmp_path / 'input.npz'
    Trace(np.array([[[0, 1]], [[1, 2]], [[0, 2]]] * 2), prompt_len=10).save(trace_path)
    out = tmp_path / 'run'
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run([sys.executable, str(root / 'scripts/evaluate.py'),
        '--traces', str(trace_path), '--out', str(out), '--policies', 'lru',
        '--ratios', '2', '--window', '2'], cwd=tmp_path, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    assert manifest['policies'] == ['lru-hisparse', 'belady', 'lru']
    assert len(list(out.glob('*.npz'))) == 3
    before = (out / 'summary.csv').read_bytes()
    analyze(out)
    assert (out / 'summary.csv').read_bytes() == before
