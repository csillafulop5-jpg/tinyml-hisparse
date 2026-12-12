"""Compatibility and queue invariants for branch-imported cache policies."""
import numpy as np
import pytest

from hisim import PriorityCache, simulate_cache, make_policy
from hisim.synthetic import make_synthetic_trace
from hisim import simulate
from my_policies.s3_fifo import S3FIFO, SMALL, ABSENT
from my_policies.lecar import LeCar


class CheckedS3(S3FIFO):
    def access(self, *args):
        super().access(*args)
        assert np.array_equal(self.queue != ABSENT, self.resident)
        assert self.small_size == np.count_nonzero(self.queue == SMALL)
        assert np.all(self.credit <= 3)


@pytest.mark.parametrize('capacity', [32, 48, 64, 128])
def test_lecar_reproducibility_and_bounds(capacity):
    trace = make_synthetic_trace(steps=150, layers=2, k=32, prompt_len=600, seed=7)
    result = simulate(trace, LeCar(seed=3), capacity)
    np.testing.assert_array_equal(result.misses, simulate(trace, LeCar(seed=3), capacity).misses)
    assert result.overall_miss_rate() >= simulate(trace, 'belady', capacity).overall_miss_rate()-1e-12
    if capacity == 32:
        np.testing.assert_array_equal(result.misses, simulate(trace, 'lru-hisparse', capacity).misses)


@pytest.mark.parametrize('ratio', [1, 1.5, 2, 4])
def test_s3_invariants_and_bounds(ratio):
    trace = make_synthetic_trace(steps=150, layers=2, k=32, prompt_len=600, seed=7)
    cap = int(32*ratio)
    result = simulate(trace, CheckedS3(), cap)
    assert result.overall_miss_rate() >= simulate(trace, 'belady', cap).overall_miss_rate()-1e-12
    if ratio == 1:
        np.testing.assert_array_equal(result.misses, simulate(trace, 'lru-hisparse', cap).misses)


@pytest.mark.parametrize('name', ['lru-hisparse', 'lfu', 'belady'])
def test_full_cache_interface_preserves_legacy_results(name):
    legacy = make_policy(name)
    class Adapter(PriorityCache):
        def reset(self, *args):
            super().reset(*args)
            legacy.reset(*args)
        def victim_priority(self, t, units):
            return legacy.victim_priority(t, units)
        def update(self, *args):
            legacy.update(*args)
    rng = np.random.default_rng(17)
    stream = [np.sort(rng.choice(t+60, 16, replace=False)) for t in range(100)]
    new = np.arange(60,160)
    for capacity in [16,24,32,64]:
        old = simulate_cache(make_policy(name), stream, new, 160, capacity)
        adapted = simulate_cache(Adapter(), stream, new, 160, capacity)
        np.testing.assert_array_equal(old, adapted)
