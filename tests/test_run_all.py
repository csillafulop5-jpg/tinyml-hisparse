"""Check dispatch without collecting traces, simulating, or submitting jobs."""
import os
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = ("C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else shutil.which("bash"))
pytestmark = pytest.mark.skipif(not BASH or not Path(BASH).exists(), reason="Bash unavailable")

@pytest.fixture
def runner(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy2(ROOT / "scripts/run_all.sh", scripts / "run_all.sh")
    (scripts / "CASHS_performance_tradeoff.sh").write_text("echo performance >> calls.log\n")
    stub = tmp_path / "python3"
    stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> calls.log\n')
    stub.chmod(0o755)
    env = dict(os.environ, PYTHON="./python3")
    env["PATH"] = str(tmp_path) + os.pathsep + env["PATH"]
    def run(*args):
        result = subprocess.run([BASH, "scripts/run_all.sh", *args], cwd=tmp_path,
                                env=env, text=True, encoding="utf-8", capture_output=True)
        log = tmp_path / "calls.log"
        return result, log.read_text().splitlines() if log.exists() else []
    return run

@pytest.mark.parametrize("name,config", [("capacity","capacity"),("k-sweep","k-sweep"),("tau","tau-sensitivity")])
def test_experiment_dispatch(runner, name, config):
    result, args = runner("--experiment", name, "--out", "output space", "--trace-root", "trace space",
                          "--workers", "2", "--resume", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert args == ["scripts/evaluate.py", "run", "--workers", "2", "--config", f"configs/{config}.json",
                    "--trace-root", "trace space", "--out", "output space", "--resume", "--dry-run"]

def test_submit_dispatch(runner):
    result, args = runner("--experiment", "tau", "--out", "out", "--submit", "--cluster-config", "cluster space.json")
    assert result.returncode == 0, result.stderr
    assert args[:4] == ["scripts/evaluate.py", "submit", "--cluster-config", "cluster space.json"]

@pytest.mark.parametrize("args", [
    ["--experiment"], ["--experiment","unknown","--out","out"],
    ["--experiment","tau"], ["--workers","2"],
    ["--experiment","tau","--out","out","--engaging"],
    ["--experiment","tau","--out","out","--submit","--workers","2"],
    ["--experiment","tau","--out","out","--cluster-config","x"],
    ["--experiment","tau","--out","out","--workers","0"],
])
def test_invalid_options_do_not_launch(runner, args):
    result, calls = runner(*args)
    assert result.returncode == 2
    assert not calls

def test_existing_skip_collection_workflow(runner):
    result, calls = runner("--skip-collection", "--idx-only")
    assert result.returncode == 0, result.stderr
    assert calls[0] == "scripts/bench.py"
    assert "CASHS" in calls and "CASHS-rank" in calls
    assert "performance" in calls
    assert_paper_figures(calls, calls.index("performance"))


def test_default_workflow_still_collects_and_benchmarks(runner):
    result, calls = runner()
    assert result.returncode == 0, result.stderr
    assert calls[0] == "scripts/collect_batch.py"
    assert "scripts/bench.py" in calls
    assert "scripts/evaluate.py" not in calls
    assert "performance" in calls
    assert_paper_figures(calls, calls.index("performance"))


def assert_paper_figures(calls, after):
    # Phases 4-6 (the additional-experiment figures) run after the performance plot
    rest = calls[after + 1:]
    for script in ("experiments/decode_steps/per_trace.py", "experiments/cashs/per_layer_cashs.py",
                   "experiments/decode_steps/plot_pooled.py", "experiments/cashs/plot_weights.py",
                   "experiments/cashs/plot_ctx_combined.py"):
        assert script in rest, script
