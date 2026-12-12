"""Compare vectorized next-access analysis with direct future-window searches."""
import numpy as np
from scripts.analyze_departure_reuse import measure


def test_departure_reuse_matches_brute_force():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        selected = np.array([rng.choice(20, 8, replace=False) for _ in range(15)])
        scores = rng.random(selected.shape)
        selected[2, -2:] = -1
        horizons, buckets = (1, 3, 5), 4
        counts, hits = measure(selected, scores, horizons, buckets)
        expected_counts = np.zeros(buckets, dtype=int)
        expected_hits = np.zeros((len(horizons), buckets), dtype=int)
        for t in range(len(selected) - max(horizons) - 1):
            valid = selected[t] >= 0
            ids = selected[t, valid][np.argsort(-scores[t, valid], kind='stable')]
            for rank, token in enumerate(ids):
                if token in selected[t + 1]:
                    continue
                bucket = rank * buckets // len(ids)
                expected_counts[bucket] += 1
                for i, h in enumerate(horizons):
                    expected_hits[i, bucket] += any(token in row for row in selected[t+2:t+2+h])
        np.testing.assert_array_equal(counts, expected_counts)
        np.testing.assert_array_equal(hits, expected_hits)


def test_no_departures():
    selected = np.tile(np.arange(8), (10, 1))
    counts, hits = measure(selected, np.ones_like(selected), (1, 3), 4)
    assert not counts.any() and not hits.any()
