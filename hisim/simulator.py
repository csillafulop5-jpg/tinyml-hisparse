"""Trace-driven simulator for a HiSparse-style GPU KV cache.

Model (following HiSparse §4.3):
  * every (request, layer) -- or (request, layer, kv-head) if the trace selects per head --
    owns an independent GPU cache with ``capacity`` unit slots;
  * at each decode step, ALL selected units must be resident; selected units that are
    not resident are misses and get fetched from host memory;
  * if the cache is full, resident units that are neither selected at this step nor
    being written this step are evicted, lowest policy priority first;
  * ``new_token="insert"`` (default): the KV of the token produced at step t is written
    straight into the GPU cache (no miss, as in HiSparse's reserved slot) and then
    competes for space like any other unit. ``"exclude"`` drops generated units from
    the selections entirely so only prompt KV is studied.

Metric: the paper reports the per-step miss rate averaged over steps and layers
(``mean_step_miss_rate``). ``overall_miss_rate`` (total misses / total selections) is
also reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .policies import Policy, make_policy
from .trace import Trace
from .cache import Cache
from .cache_replay import simulate_cache as replay_full_cache


@dataclass
class SimResult:
    policy: str
    capacity: int
    misses: np.ndarray  # [T, L, H] misses per step per cache
    counts: np.ndarray  # [T, L, H] selected units per step per cache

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


def _stream(trace: Trace, layer: int, group: int, new_token: str) -> list[np.ndarray]:
    out = []
    first_gen = trace.first_generated_unit
    for t in range(trace.num_steps):
        s = trace.selected[t, layer, group]
        s = s[s >= 0]
        if new_token == "exclude":
            s = s[s < first_gen]
        out.append(np.unique(s))  # dedupe defensively
    return out


def simulate_cache(policy: Policy, stream: list[np.ndarray], new_units: np.ndarray,
                   n_units: int, capacity: int, scores: list[np.ndarray] | None = None):
    """Replay one cache's selection stream. Returns (misses[T], counts[T])."""
    if isinstance(policy, Cache):
        return replay_full_cache(policy, stream, new_units, n_units, capacity, scores)
    T = len(stream)
    policy.reset(n_units, stream, new_units, scores)

    slots = np.full(capacity, -1, dtype=np.int64)  # unit held by each slot
    resident = np.zeros(n_units, dtype=bool)
    protected = np.zeros(n_units, dtype=bool)
    misses = np.zeros(T, dtype=np.int64)
    counts = np.zeros(T, dtype=np.int64)

    for t in range(T):
        sel = stream[t]
        new = int(new_units[t])
        counts[t] = len(sel)
        if len(sel) > capacity:
            raise ValueError(f"step {t}: {len(sel)} units selected but capacity is {capacity}")

        hit = resident[sel].copy()
        incoming = sel[~hit]  # must be placed this step
        new_needs_slot = new >= 0 and not resident[new]
        new_is_selected = False
        if new_needs_slot and len(incoming):
            new_is_selected = bool((incoming == new).any())
        n_miss = len(incoming) - int(new_is_selected)
        misses[t] = n_miss
        if new_is_selected:
            hit[sel == new] = True  # produced on-GPU, not fetched

        # optional extra placement: the freshly written unit when it isn't selected
        want_extra = new_needs_slot and not new_is_selected

        protected[sel] = True
        if new >= 0:
            protected[new] = True

        free_idx = np.flatnonzero(slots < 0)
        n_need = len(incoming) + int(want_extra)
        n_evict = max(0, n_need - len(free_idx))
        if n_evict:
            occ_idx = np.flatnonzero(slots >= 0)
            cand_idx = occ_idx[~protected[slots[occ_idx]]]
            if n_evict > len(cand_idx):
                # not enough room for the extra write: drop it (it can be fetched later)
                if want_extra and n_evict - 1 <= len(cand_idx):
                    want_extra, n_need, n_evict = False, n_need - 1, n_evict - 1
                else:
                    raise ValueError(f"step {t}: capacity {capacity} too small")
            if n_evict:
                pr = policy.victim_priority(t, slots[cand_idx])
                if n_evict < len(cand_idx):
                    victims = cand_idx[np.argpartition(pr, n_evict - 1)[:n_evict]]
                else:
                    victims = cand_idx
                resident[slots[victims]] = False
                slots[victims] = -1
                free_idx = np.flatnonzero(slots < 0)

        place = incoming if not want_extra else np.append(incoming, new)
        tgt = free_idx[: len(place)]
        slots[tgt] = place
        resident[place] = True

        protected[sel] = False
        if new >= 0:
            protected[new] = False

        new_inserted = bool(new_needs_slot and resident[new]) if new >= 0 else False
        policy.update(t, sel, hit, new, new_inserted, None if scores is None else scores[t])

    return misses, counts


def simulate(trace: Trace, policy: str | Policy, capacity: int, new_token: str = "insert",
             layers: list[int] | None = None, seed: int = 0) -> SimResult:
    """Replay every (layer, group) cache of ``trace`` with the given policy and capacity
    (in units: tokens for token-level traces, pages for page-level traces)."""
    if isinstance(policy, str):
        policy = make_policy(policy, seed=seed)
    assert new_token in ("insert", "exclude")
    if policy.needs_scores and trace.scores is None:
        raise ValueError(f"policy {policy.name!r} needs scores, but this trace has none; "
                         "re-collect it with scripts/collect_traces.py --record-scores")
    T, L, H = trace.num_steps, trace.num_layers, trace.num_groups
    layers = list(range(L)) if layers is None else layers
    misses = np.zeros((T, L, H), dtype=np.int64)
    counts = np.zeros((T, L, H), dtype=np.int64)
    if new_token == "insert":
        new_units = np.array([trace.new_unit(t) for t in range(T)], dtype=np.int64)
    else:
        new_units = np.full(T, -1, dtype=np.int64)

    for l in layers:
        for h in range(H):
            stream = _stream(trace, l, h, new_token)
            sc = None
            if trace.scores is not None:
                sc = []
                for t in range(T):
                    s, v = trace.selected[t, l, h], trace.scores[t, l, h]
                    keep = s >= 0
                    s, v = s[keep], v[keep]
                    if new_token == "exclude":
                        keep = s < trace.first_generated_unit
                        s, v = s[keep], v[keep]
                    # align with np.unique ordering used in _stream
                    order = np.argsort(s, kind="stable")
                    s, v = s[order], v[order]
                    _, first = np.unique(s, return_index=True)
                    sc.append(v[first].astype(np.float32))
            m, c = simulate_cache(policy, stream, new_units, trace.num_units, capacity, sc)
            misses[:, l, h] = m
            counts[:, l, h] = c
    return SimResult(policy.name, capacity, misses, counts)
