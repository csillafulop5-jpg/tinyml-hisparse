"""ARC (my_policies/arc.py): list bookkeeping, bounds, and sanity against LRU / Belady."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hisim import make_policy, simulate, simulate_cache
from hisim.synthetic import make_synthetic_trace

spec = importlib.util.spec_from_file_location("arc", Path(__file__).parents[1] / "my_policies" / "arc.py")
arc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arc)


class _Checks:
    """Mixin: an ARC that checks its own lists after every step."""

    def access(self, t, sel, hit, new_unit, scores):
        super().access(t, sel, hit, new_unit, scores)
        cached = np.zeros(len(self.where), dtype=bool)
        cached[self.contents()] = True
        assert np.array_equal(np.isin(self.where, (arc.T1, arc.T2)), cached), "T1 + T2 != cache contents"
        assert self.n1 == (self.where == arc.T1).sum() and self.n2 == (self.where == arc.T2).sum()
        assert (self.where[sel] == arc.T2).sum() + (self.where[sel] == arc.T1).sum() == len(sel)
        nb1, nb2 = (self.where == arc.B1).sum(), (self.where == arc.B2).sum()
        assert self.n1 + nb1 <= self.capacity, "|T1| + |B1| > c"
        assert self.n1 + self.n2 + nb1 + nb2 <= 2 * self.capacity, "total > 2c"
        assert 0 <= self.p <= self.capacity


class CheckedARC(_Checks, arc.ARC):
    pass


CHECKED_VARIANTS = [type(f"Checked{c.__name__}", (_Checks, c), {})
                    for c in (arc.ARC, arc.ARCDamped, arc.ARCDamped05, arc.ARCDamped2, arc.ARCCRP, arc.ARCCRPDamped)]


@pytest.mark.parametrize("cls", CHECKED_VARIANTS, ids=lambda c: c.__name__)
def test_arc_bookkeeping_and_bounds(cls):
    tr = make_synthetic_trace(steps=150, layers=2, k=64, prompt_len=2000, seed=3)
    for ratio in (1, 2, 4):
        cap = 64 * ratio
        a = simulate(tr, cls(), cap).overall_miss_rate()
        b = simulate(tr, "belady", cap).overall_miss_rate()
        assert a >= b - 1e-12


def test_arc_capacity_k_equals_everyone():
    # with capacity == K nothing is left to choose: ARC must match LRU exactly
    tr = make_synthetic_trace(steps=80, layers=1, k=32, prompt_len=600, seed=1)
    assert simulate(tr, CheckedARC(), 32).overall_miss_rate() == simulate(tr, "lru", 32).overall_miss_rate()


def test_arc_scan_resistance():
    # classic scan resistance: a hot set used several times in a row (so ARC promotes it to
    # T2), then a long one-off scan. LRU lets the scan flush the hot set; ARC evicts the scan
    # tokens from T1 and keeps T2, so the hot set hits when it comes back.
    hot = np.arange(6)
    stream, nxt = [], 1000
    for cycle in range(20):
        stream += [hot] * 3                            # hot phase
        for _ in range(10):                            # scan phase: 40 one-off tokens
            stream.append(np.arange(nxt, nxt + 4))
            nxt += 4
    no_new = np.full(len(stream), -1)
    def rate(policy):
        m, c = simulate_cache(policy, stream, no_new, 10_000, 10)
        return m.sum() / c.sum()
    a, lru, bel = rate(CheckedARC()), rate(make_policy("lru")), rate(make_policy("belady"))
    assert bel <= a < lru, (a, lru, bel)


def test_arc_crp_promotes_only_comebacks():
    # token 0 is selected in back-to-back steps (stays in T1); token 1 drops out for a step
    # and comes back while still cached (moves to T2)
    stream = [np.array([0, 1]), np.array([0, 2]), np.array([0, 1])]
    no_new = np.full(len(stream), -1)
    crp, plain = CheckedARCCRP(), CheckedARC()
    simulate_cache(crp, stream, no_new, 10, 4)
    simulate_cache(plain, stream, no_new, 10, 4)
    assert crp.where[0] == arc.T1 and crp.where[1] == arc.T2
    assert plain.where[0] == arc.T2 and plain.where[1] == arc.T2


CheckedARCCRP = CHECKED_VARIANTS[-2]
