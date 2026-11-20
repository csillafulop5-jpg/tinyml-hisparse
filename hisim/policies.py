"""Policy registry and the built-in replacement policies.

A policy is a Cache subclass (see hisim/cache.py). The built-ins are all PriorityCache
subclasses: they keep ``self.prio`` per unit, and on eviction the units with the LOWEST
priority that aren't needed this step leave first.

To add a policy: subclass ``PriorityCache`` (implement ``update``) or ``Cache`` (implement
``access``) and decorate it with ``@register("name")``. Teammates' policies live in
my_policies/ (see my_policies/_template.py).
"""

from __future__ import annotations

import numpy as np

from .cache import Cache, PriorityCache

POLICIES: dict[str, type[Cache]] = {}


def register(name: str):
    def deco(cls):
        cls.name = name
        POLICIES[name] = cls
        return cls

    return deco


def make_policy(name: str, **kwargs) -> Cache:
    if name not in POLICIES:
        raise KeyError(f"unknown policy {name!r}; available: {sorted(POLICIES)}")
    return POLICIES[name](**kwargs)


@register("lru")
class LRU(PriorityCache):
    """Plain LRU: everything touched at step t gets the same recency."""

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        if new_unit >= 0:
            self.prio[new_unit] = t
        self.prio[sel] = t


@register("lru-hisparse")
class HiSparseLRU(PriorityCache):
    """LRU as described in the HiSparse paper: within a step, hits are promoted above
    newly fetched misses, so one-off selections leave first."""

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        self.prio[sel[~hit]] = t
        self.prio[sel[hit]] = t + 0.5
        if new_unit >= 0:
            self.prio[new_unit] = t + 0.5


@register("fifo")
class FIFO(PriorityCache):
    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        self.prio[sel[~hit]] = t
        if new_inserted:
            self.prio[new_unit] = t


@register("random")
class Random(PriorityCache):
    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.rng = np.random.default_rng(self.seed)

    def victim_priority(self, t, units):
        return self.rng.random(len(units))

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        pass


@register("lfu")
class LFU(PriorityCache):
    """Perfect LFU (frequency counts survive eviction), ties broken by recency."""

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)
        self.count = np.zeros(n_units, dtype=np.float64)

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        self.count[sel] += 1
        rec = t / (self.T + 1)  # in [0, 1): recency tie-break
        self.prio[sel] = self.count[sel] + rec
        if new_inserted:
            self.prio[new_unit] = self.count[new_unit] + rec


@register("belady")
class Belady(PriorityCache):
    """Offline optimal (MIN): evict the unit whose next use is furthest in the future."""

    offline = True

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)
        T = len(stream)
        inf = float(T + 1)
        next_seen = np.full(n_units, inf)
        self.nxt = [None] * T          # next use strictly after t, aligned with stream[t]
        self.ins_next = np.full(T, inf)  # next use (>= t) of new_units[t]
        for t in range(T - 1, -1, -1):
            s = stream[t]
            self.nxt[t] = next_seen[s].copy()
            next_seen[s] = t
            if new_units[t] >= 0:
                self.ins_next[t] = next_seen[new_units[t]]

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        if new_unit >= 0:
            self.prio[new_unit] = -self.ins_next[t]
        self.prio[sel] = -self.nxt[t]
