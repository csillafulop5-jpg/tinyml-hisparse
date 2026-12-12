"""Replay adapter for imported full-cache policies."""
from __future__ import annotations
import numpy as np
from .cache import Cache

def simulate_cache(cache: Cache, stream: list[np.ndarray], new_units: np.ndarray, n_units: int,
                   capacity: int, scores: list[np.ndarray] | None = None):
    """Replay one cache's selection stream. Returns (misses[T], counts[T]).
    ``new_units[t]`` = unit generated at step t, or -1 to model no generated tokens."""
    T = len(stream)
    cache.setup(n_units, capacity, stream, new_units, scores)
    misses = np.zeros(T, dtype=np.int64)
    counts = np.array([len(s) for s in stream], dtype=np.int64)

    cached_before = np.zeros(n_units, dtype=bool)   # the simulator's own record; the cache starts empty

    for t in range(T):
        sel, new = stream[t], int(new_units[t])
        if len(sel) > capacity:
            raise ValueError(f"step {t}: {len(sel)} units selected but capacity is {capacity}")

        # misses: selected units that weren't cached before this step
        hit = cached_before[sel]
        if new >= 0 and not cached_before[new]: # new: id of the newly generated token, only -1 in tests when we end generation early
            hit[sel == new] = True                     # produced on the GPU this step, not fetched
        misses[t] = len(sel) - int(hit.sum())

        cache.access(t, sel, hit, new, None if scores is None else scores[t])

        # check what the cache holds now
        after = np.asarray(cache.contents(), dtype=np.int64)
        cached_after = np.zeros(n_units, dtype=bool)
        cached_after[after] = True
        if len(after) > capacity:
            raise RuntimeError(f"{cache.name}: step {t}: {len(after)} units cached, capacity {capacity}")
        if not cached_after[sel].all():
            raise RuntimeError(f"{cache.name}: step {t}: a selected unit is not in the cache")
        # no prefetching: everything cached now was either cached before, or requested this step
        requested = np.zeros(n_units, dtype=bool)
        requested[sel] = True
        if new >= 0:
            requested[new] = True
        allowed = cached_before | requested
        if not allowed[after].all():
            raise RuntimeError(f"{cache.name}: step {t}: cached a unit that wasn't requested")

        cached_before = cached_after
    return misses, counts
