"""Trace-driven simulator for a HiSparse-style GPU KV cache.

Model (following HiSparse §4.3):
  * every (request, layer) -- or (request, layer, kv-head) if the trace selects per head --
    owns an independent GPU cache of ``capacity`` units;
  * at each decode step, ALL selected units must be in the cache; selected units that
    weren't there before the step are misses (fetched from host memory);
  * the KV of the token generated at step t is produced on the GPU: selecting it at its own
    step is not a miss, and the cache may keep it (see PriorityCache);
  * what to keep and what to evict is entirely up to the policy (a Cache, hisim/cache.py).
    The simulator talks to it only through ``access()`` ("serve step t") and ``contents()``
    ("what do you hold?"). From the contents before and after each step it counts the
    misses itself and checks that every selected unit is cached, the capacity is
    respected, and nothing was loaded that step t didn't ask for (the generated token
    aside).

Metric: the paper reports the per-step miss rate averaged over steps and layers
(``mean_step_miss_rate``). ``overall_miss_rate`` (total misses / total selections) is
also reported.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from .cache import Cache
from .performance import MEMORY_FIELDS, input_buffer_ids, metadata_bytes
from .policies import make_policy
from .trace import Trace


@dataclass
class SimResult:
    policy: str
    capacity: int
    misses: np.ndarray  # [T, L, H] misses per step per cache
    counts: np.ndarray  # [T, L, H] selected units per step per cache

    performance: np.ndarray | None = None  # [T, 1 + memory categories], summed across caches

    def mean_step_miss_rate(self, warmup: int = 0, layers=None) -> float:
        m, c = self._view(warmup, layers)
        valid = c > 0
        return float((m[valid] / c[valid]).mean()) if valid.any() else float("nan")

    def overall_miss_rate(self, warmup: int = 0, layers=None) -> float:
        m, c = self._view(warmup, layers)
        return float(m.sum() / max(c.sum(), 1))

    def per_layer_miss_rate(self, warmup: int = 0) -> np.ndarray:
        m, c = self.misses[warmup:], self.counts[warmup:]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(c > 0, m / np.maximum(c, 1), np.nan)
        return np.nanmean(r, axis=(0, 2))

    def per_step_miss_rate(self, layers=None) -> np.ndarray:
        m, c = self._view(0, layers)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(c > 0, m / np.maximum(c, 1), np.nan)
        return np.nanmean(r, axis=(1, 2))

    def _view(self, warmup, layers):
        m, c = self.misses[warmup:], self.counts[warmup:]
        if layers is not None:
            m, c = m[:, layers], c[:, layers]
        return m, c


def simulate_cache(cache: Cache, stream: list[np.ndarray], new_units: np.ndarray, n_units: int,
                   capacity: int, scores: list[np.ndarray] | None = None, *, performance=None):
    """Replay one cache's selection stream. Returns (misses[T], counts[T]).
    ``new_units[t]`` = unit generated at step t, or -1 to model no generated tokens."""
    T = len(stream)
    cache.setup(n_units, capacity, stream, new_units, scores)
    if performance is not None:
        input_buffers = input_buffer_ids(stream, new_units, scores)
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

        step_scores = None if scores is None else scores[t]
        if performance is None:
            cache.access(t, sel, hit, new, step_scores)
        else:
            start = perf_counter_ns()
            cache.access(t, sel, hit, new, step_scores)
            performance[t, 0] += perf_counter_ns() - start
            performance[t, 1:] += metadata_bytes(cache, input_buffers)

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


def _selections(trace: Trace, layer: int, group: int):
    """Per step: sorted unique selected units, and their scores (or None) in the same order."""
    stream, sc = [], [] if trace.scores is not None else None
    for t in range(trace.num_steps):
        s = trace.selected[t, layer, group]
        keep = s >= 0
        u, first = np.unique(s[keep], return_index=True)  # dedupe defensively
        stream.append(u)
        if sc is not None:
            sc.append(trace.scores[t, layer, group][keep][first].astype(np.float32))
    return stream, sc


def simulate(trace: Trace, policy: str | Cache, capacity: int, layers: list[int] | None = None,
             seed: int = 0, *, profile: bool = False) -> SimResult:
    """Replay every (layer, group) cache of ``trace`` with the given policy and capacity
    (in units: tokens for token-level traces, pages for page-level traces)."""
    cache = make_policy(policy, seed=seed) if isinstance(policy, str) else policy
    if cache.needs_scores and trace.scores is None:
        raise ValueError(f"policy {cache.name!r} needs scores, but this trace has none; "
                         "re-collect it with scripts/collect_batch.py")
    T, L, H = trace.num_steps, trace.num_layers, trace.num_groups
    layers = list(range(L)) if layers is None else layers
    misses = np.zeros((T, L, H), dtype=np.int64)
    counts = np.zeros((T, L, H), dtype=np.int64)
    new_units = np.array([trace.new_unit(t) for t in range(T)], dtype=np.int64)

    performance = np.zeros((T, 1 + len(MEMORY_FIELDS)), dtype=np.int64) if profile else None
    for l in layers:
        for h in range(H):
            stream, sc = _selections(trace, l, h)
            misses[:, l, h], counts[:, l, h] = simulate_cache(cache, stream, new_units, trace.num_units,
                                                              capacity, sc, performance=performance)
    return SimResult(cache.name, capacity, misses, counts, performance)
