import numpy as np
import pytest

from hisim import POLICIES, Cache, Trace, make_policy, simulate, simulate_cache
from hisim.synthetic import make_synthetic_trace


def trace_from_stream(stream, k, prompt_len=100):
    sel = np.full((len(stream), 1, 1, k), -1, dtype=np.int32)
    for t, s in enumerate(stream):
        sel[t, 0, 0, : len(s)] = s
    return Trace(sel, prompt_len=prompt_len)


def total_misses(tr, policy, cap):
    """Textbook replay of one cache WITHOUT generated tokens (new_units = -1)."""
    stream = [np.unique(s[s >= 0]) for s in tr.selected[:, 0, 0]]
    no_new = np.full(len(stream), -1)
    m, _ = simulate_cache(make_policy(policy), stream, no_new, tr.num_units, cap)
    return int(m.sum())


def test_lru_vs_belady_cyclic():
    # classic cyclic pattern, K=1, capacity 2
    tr = trace_from_stream([[0], [1], [2], [0], [1], [2]], k=1)
    assert total_misses(tr, "lru", 2) == 6
    assert total_misses(tr, "fifo", 2) == 6
    assert total_misses(tr, "belady", 2) == 4


def test_capacity_equal_k_forces_evictions():
    tr = trace_from_stream([[0, 1], [2, 0], [1, 0], [2, 1]], k=2)
    for p in ["lru", "lru-hisparse", "fifo", "lfu", "belady", "random"]:
        assert total_misses(tr, p, 2) == 5, p


def test_huge_cache_only_compulsory_misses():
    tr = make_synthetic_trace(steps=60, layers=2, k=64, prompt_len=2048, seed=1)
    def prompt_units(l):
        s = tr.selected[:, l, 0]
        return np.unique(s[(s >= 0) & (s < tr.prompt_len)])  # generated tokens are written, never fetched

    distinct = sum(len(prompt_units(l)) for l in range(2))
    for p in POLICIES:
        if POLICIES[p].needs_scores and tr.scores is None:
            continue  # the synthetic trace has no attention scores
        assert int(simulate(tr, p, 10_000).misses.sum()) == distinct, p


@pytest.mark.parametrize("ratio", [1, 2, 4])
def test_belady_is_lower_bound(ratio):
    tr = make_synthetic_trace(steps=150, layers=2, k=128, prompt_len=4096, seed=2)
    cap = ratio * tr.k + 1
    b = simulate(tr, "belady", cap).overall_miss_rate()
    for p in ["lru", "lru-hisparse", "fifo", "lfu", "random"]:
        assert b <= simulate(tr, p, cap).overall_miss_rate() + 1e-12, p


def test_miss_rate_monotone_in_capacity_for_lru():
    tr = make_synthetic_trace(steps=150, layers=2, k=128, prompt_len=4096, seed=3)
    rates = [simulate(tr, "lru", c).overall_miss_rate() for c in (129, 256, 512, 1024)]
    assert all(a >= b for a, b in zip(rates, rates[1:]))


def test_new_token_insert_is_not_a_miss():
    # prompt_len=10: step t writes token 10+t; selecting it at the same step is a hit
    tr = trace_from_stream([[10], [11], [10, 11]], k=2, prompt_len=10)
    assert int(simulate(tr, "lru", 4).misses.sum()) == 0
    # with capacity 2 the newest tokens are always kept resident too
    assert int(simulate(tr, "lru", 2).misses.sum()) == 0


def test_capacity_smaller_than_k_raises():
    tr = trace_from_stream([[0, 1, 2]], k=3)
    with pytest.raises(ValueError):
        simulate(tr, "lru", 2)


class Cheater(Cache):
    """Claims to serve the step without caching anything."""
    def access(self, t, sel, hit, new_unit, scores):
        pass


class Hoarder(Cache):
    """Keeps every unit it ever sees, ignoring the capacity (its own bookkeeping, no helpers)."""
    def reset(self, n_units, stream, new_units, scores):
        self.seen = np.zeros(n_units, dtype=bool)

    def access(self, t, sel, hit, new_unit, scores):
        self.seen[sel] = True

    def contents(self):
        return np.flatnonzero(self.seen)


class Prefetcher(Cache):
    """Also loads the token after each selected one, without it being requested."""
    def access(self, t, sel, hit, new_unit, scores):
        self.evict(self.contents())
        self.insert(sel)
        extra = np.setdiff1d(sel + 1, sel)[: self.capacity - self.size]
        self.insert(extra)


def test_simulator_rejects_caches_that_break_the_rules():
    tr = trace_from_stream([[0, 1], [2, 3], [4, 5]], k=2)
    with pytest.raises(RuntimeError, match="not in the cache"):
        simulate(tr, Cheater(), 4)
    with pytest.raises(RuntimeError, match="capacity"):
        simulate(tr, Hoarder(), 2)
    with pytest.raises(RuntimeError, match="wasn't requested"):
        simulate(tr, Prefetcher(), 4)


def test_save_load_roundtrip(tmp_path):
    tr = make_synthetic_trace(steps=10, layers=2, k=16, prompt_len=256)
    p = tmp_path / "t.npz"
    tr.save(p)
    tr2 = Trace.load(p)
    assert np.array_equal(tr.selected, tr2.selected)
    assert tr2.prompt_len == 256 and tr2.meta["model"] == "synthetic"


def test_select_victims_override_is_used():
    """A PriorityCache subclass can pick victims itself (S3-FIFO does) instead of by victim_priority."""
    base = POLICIES["lru-hisparse"]

    class MostRecentFirst(base):
        calls = 0

        def select_victims(self, t, units, count):
            type(self).calls += 1
            pr = self.victim_priority(t, units)
            return np.argsort(-pr, kind="stable")[:count]   # the opposite of LRU

    tr = make_synthetic_trace(steps=80, layers=1, k=64, prompt_len=2048, seed=4)
    lru = simulate(tr, "lru-hisparse", 2 * tr.k).mean_step_miss_rate()
    mru = simulate(tr, MostRecentFirst(), 2 * tr.k).mean_step_miss_rate()  # simulator checks the rules
    assert MostRecentFirst.calls > 0
    assert mru != lru
