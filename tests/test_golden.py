"""Golden regression test: exact miss counts of every policy on small synthetic traces.

Runs in seconds and needs no real traces. tests/golden_synthetic.json was recorded before
the cache-interface refactor; a simulator change must reproduce it exactly.
Policies not in the file (new ones) are skipped. To re-record after an *intended* change:

    python tests/test_golden.py --update
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hisim import POLICIES, simulate  # noqa: E402
from hisim.synthetic import make_synthetic_trace  # noqa: E402

GOLDEN = Path(__file__).with_name("golden_synthetic.json")
CASES = {  # name -> synthetic trace settings
    "hot": dict(steps=120, layers=2, k=64, prompt_len=3000, keep=0.8, hot_frac=0.05, seed=11),
    "churn": dict(steps=120, layers=2, k=64, prompt_len=3000, keep=0.4, hot_frac=0.2, seed=12),
}
RATIOS = (1, 2, 4)


def load_user_policies():
    for f in sorted((ROOT / "my_policies").glob("*.py")):
        if not f.name.startswith("_"):
            spec = importlib.util.spec_from_file_location(f"golden_{f.stem}", f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)


def measure(policies):
    out = {}
    for case, kw in CASES.items():
        tr = make_synthetic_trace(**kw)
        for ratio in RATIOS:
            for p in policies:
                r = simulate(tr, p, ratio * tr.k, seed=0)
                out[f"{case}/{ratio}x/{p}"] = int(r.misses.sum())
    return out


load_user_policies()
GOLD = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}


@pytest.mark.parametrize("key", sorted(GOLD))
def test_golden(key):
    case, ratio, policy = key.split("/")
    if policy not in POLICIES:
        pytest.skip(f"policy {policy} not available")
    tr = make_synthetic_trace(**CASES[case])
    got = int(simulate(tr, policy, int(ratio[:-1]) * tr.k, seed=0).misses.sum())
    assert got == GOLD[key], f"{key}: {got} misses, golden {GOLD[key]}"


if __name__ == "__main__" and "--update" in sys.argv:
    GOLDEN.write_text(json.dumps(measure(sorted(POLICIES)), indent=1, sort_keys=True) + "\n")
    print("wrote", GOLDEN)
