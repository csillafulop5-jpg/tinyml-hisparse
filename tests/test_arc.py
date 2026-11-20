"""ARC (my_policies/arc.py) and PriorityCache's evicted() hook."""

import importlib.util
from pathlib import Path

import numpy as np

from hisim import simulate
from hisim.synthetic import make_synthetic_trace

spec = importlib.util.spec_from_file_location("arc", Path(__file__).parents[1] / "my_policies" / "arc.py")
arc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arc)


class CheckedARC(arc.ARC):
    """ARC that mirrors the cache contents through the hooks and checks its own lists."""

    def reset(self, n_units, *a, **kw):
        super().reset(n_units, *a, **kw)
        self.mirror = np.zeros(n_units, dtype=bool)

    def evicted(self, t, units):
        assert self.mirror[units].all(), "evicted a unit that was not resident"
        self.mirror[units] = False
        super().evicted(t, units)

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        assert self.mirror[sel[hit]].all() or new_unit in sel  # hits were resident
        self.mirror[sel] = True
        if new_inserted:
            self.mirror[new_unit] = True
        super().update(t, sel, hit, new_unit, new_inserted, scores)
        assert self.mirror.sum() <= self.capacity
        res = np.isin(self.where, (arc.T1, arc.T2))
        assert np.array_equal(res, self.mirror), "T1 + T2 differ from the cache contents"
        assert self.n1 == (self.where == arc.T1).sum() and self.n2 == (self.where == arc.T2).sum()
        nb1, nb2 = (self.where == arc.B1).sum(), (self.where == arc.B2).sum()
        assert self.n1 + nb1 <= self.capacity and self.n1 + self.n2 + nb1 + nb2 <= 2 * self.capacity
        assert 0 <= self.p <= self.capacity


def test_arc_bookkeeping_and_bounds():
    tr = make_synthetic_trace(steps=150, layers=2, k=64, prompt_len=2000, seed=3)
    for ratio in (1, 2, 4):
        cap = 64 * ratio
        a = simulate(tr, CheckedARC(), cap).overall_miss_rate()
        b = simulate(tr, "belady", cap).overall_miss_rate()
        assert a >= b - 1e-12


def test_arc_capacity_k_equals_everyone():
    # with capacity == K nothing is left to choose: ARC must match LRU exactly
    tr = make_synthetic_trace(steps=80, layers=1, k=32, prompt_len=600, seed=1)
    assert simulate(tr, CheckedARC(), 32).overall_miss_rate() == simulate(tr, "lru", 32).overall_miss_rate()
