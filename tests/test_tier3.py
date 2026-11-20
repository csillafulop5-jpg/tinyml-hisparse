"""Three-list policies (my_policies/tier3.py)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hisim import simulate, simulate_cache
from hisim.synthetic import make_synthetic_trace

spec = importlib.util.spec_from_file_location("tier3", Path(__file__).parents[1] / "my_policies" / "tier3.py")
tier3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tier3)

ALL = [tier3.Tier3Any, tier3.Tier3Streaks, tier3.ARC3Any, tier3.ARC3Streaks,
       tier3.Tier3AnyAging, tier3.Tier3StreaksAging, tier3.ARC3RateAny, tier3.ARC3RateStreaks,
       tier3.Tier3Bonus]


def test_tiers_follow_the_selection_history():
    # token 0: one isolated step; 1: one streak of 3; 2: streak, gap, single step; 3: two streaks
    stream = [[1, 2, 3], [1, 2, 3], [0, 1], [], [2, 3], [3]]
    for cls, want in [(tier3.Tier3Any, [tier3.T1, tier3.S, tier3.T3, tier3.T3]),
                      (tier3.Tier3Streaks, [tier3.T1, tier3.S, tier3.S, tier3.T3])]:
        p = cls()
        p.capacity = 10
        p.setup(10, 10, [np.array(s) for s in stream], np.full(len(stream), -1), None)
        for t, s in enumerate(stream):
            p._observe(t, np.array(s, dtype=np.int64))
        assert list(p.tier(np.arange(4))) == want, cls.name


class _Checks:
    def access(self, t, sel, hit, new_unit, scores):
        super().access(t, sel, hit, new_unit, scores)
        for k in range(3):
            g = self.ghosts[k]
            assert len(g) <= self.capacity and len(np.unique(g)) == len(g)
            assert (self.ghost[g] == k).all() and not self.resident[g].any()
        assert np.isclose(self.target.sum(), self.capacity)


@pytest.mark.parametrize("cls", ALL, ids=lambda c: c.name)
def test_belady_bound_and_capacity_k(cls):
    tr = make_synthetic_trace(steps=150, layers=2, k=64, prompt_len=2000, seed=4)
    if issubclass(cls, tier3._ARC3):
        cls = type(f"Checked{cls.__name__}", (_Checks, cls), {})
    for ratio in (1, 2, 4):
        cap = 64 * ratio
        assert simulate(tr, cls(), cap).overall_miss_rate() >= simulate(tr, "belady", cap).overall_miss_rate() - 1e-12
    # capacity == K: no choices left, must equal LRU
    assert simulate(tr, cls(), 64).overall_miss_rate() == simulate(tr, "lru", 64).overall_miss_rate()


def test_waterfill_takes_from_the_most_over_target():
    take = tier3._ARC3._waterfill(np.array([50.0, 10.0, -20.0]), np.array([100, 100, 100]), 30)
    assert list(take) == [30, 0, 0]
    take = tier3._ARC3._waterfill(np.array([20.0, 20.0, 0.0]), np.array([100, 5, 100]), 30)
    assert take.sum() == 30 and take[1] == 5


def test_aging_demotes_stale_tokens():
    p = tier3.Tier3StreaksAging()
    p.setup(10, 10, [np.array([0])], np.full(1, -1), None)
    # token 0: T3 but last used at step 1; token 1: S used at step 5; token 2: T1 used at step 8
    p.n_long[:3] = [2, 1, 0]
    p.last_use[:3] = [1, 5, 8]
    pr = p.victim_priority(9, np.array([0, 1, 2]))
    assert list(np.argsort(pr)) == [0, 1, 2]       # stale T3 and S are older than the only T1
    p.last_use[:3] = [7, 6, 2]
    pr = p.victim_priority(9, np.array([0, 1, 2]))
    assert list(np.argsort(pr)) == [2, 1, 0]       # fresh: plain tier order


def test_rate_weights_normalize_by_ghost_list_size():
    w = tier3.ARC3RateAny()._weights(np.array([10.0, 5.0, 100.0]), np.array([100.0, 10.0, 4000.0]))
    assert np.allclose(w, [0.1, 0.5, 0.025])


def test_bonus_zero_is_lru_ranking():
    p = tier3.Tier3Bonus()
    p.setup(10, 10, [np.array([0])], np.full(1, -1), None)
    p.n_long[:3] = [2, 1, 0]
    p.last_use[:3] = [1, 5, 8]
    assert list(np.argsort(p.victim_priority(9, np.array([0, 1, 2])))) == [0, 1, 2]   # bonus 0: LRU
    p.bonus = 100.0
    assert list(np.argsort(p.victim_priority(9, np.array([0, 1, 2])))) == [2, 1, 0]   # huge: tiers
