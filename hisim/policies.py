"""Cache replacement policies.

Every policy keeps a per-unit priority array; on eviction the simulator removes the
resident, *unprotected* units with the LOWEST priority. (Units selected at the current
step, and the unit being written this step, are protected: all of the step's Top-K
selections must be on the GPU at the same time.)

To add a policy: subclass ``Policy``, implement ``update`` (and optionally ``reset`` /
``victim_priority``), and decorate it with ``@register("name")``. See README.md.
"""

from __future__ import annotations

import numpy as np

POLICIES: dict[str, type["Policy"]] = {}


def register(name: str):
    def deco(cls):
        cls.name = name
        POLICIES[name] = cls
        return cls

    return deco


def make_policy(name: str, **kwargs) -> "Policy":
    if name not in POLICIES:
        raise KeyError(f"unknown policy {name!r}; available: {sorted(POLICIES)}")
    return POLICIES[name](**kwargs)


class Policy:
    """Base class. One instance is reused for every (layer, group) cache; ``reset`` is
    called before each cache's stream is replayed."""

    name = "base"
    offline = False       # True if the policy looks at the future (e.g. Belady)
    needs_scores = False  # True if update() uses `scores`; the simulator then requires a trace
                          # collected with --record-scores

    capacity: int | None = None  # cache size in units; set by the simulator before reset()

    def __init__(self, seed: int = 0):
        self.seed = seed

    def reset(self, n_units: int, stream: list[np.ndarray], new_units: np.ndarray,
              scores: list[np.ndarray] | None) -> None:
        """Called once per cache before replay.

        n_units   : size of the unit id space
        stream    : stream[t] = int array of units selected at step t (this layer/group)
        new_units : new_units[t] = unit written at step t (or -1 if not modelled)
        scores    : optional, scores[t] aligned with stream[t]
        """
        self.prio = np.zeros(n_units, dtype=np.float64)
        self.T = len(stream)

    def victim_priority(self, t: int, units: np.ndarray) -> np.ndarray:
        """Priorities of eviction candidates (lower = evicted first)."""
        return self.prio[units]

    def evicted(self, t: int, units: np.ndarray) -> None:
        """Called during step t with the units just evicted (before ``update(t, ...)``).
        Optional: only policies that track evicted units (ARC's ghost lists, ...) need it."""

    def update(self, t: int, sel: np.ndarray, hit: np.ndarray, new_unit: int,
               new_inserted: bool, scores: np.ndarray | None) -> None:
        """Called after step t is served.

        sel          : units selected at step t
        hit          : bool mask over ``sel``; True if the unit did NOT have to be fetched
        new_unit     : unit written at step t (-1 if not modelled)
        new_inserted : True if new_unit was placed into the cache during this step
        scores       : float32 array aligned with ``sel`` (scores[i] is the score of sel[i]
                       at step t), or None if the trace has no scores. For oracle traces this
                       is the attention probability averaged over heads; for Quest traces it
                       is the page's upper-bound logit. Only selected units have scores.
        """
        raise NotImplementedError


@register("lru")
class LRU(Policy):
    """Plain LRU: everything touched at step t gets the same recency."""

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        if new_unit >= 0:
            self.prio[new_unit] = t
        self.prio[sel] = t


@register("lru-hisparse")
class HiSparseLRU(Policy):
    """LRU as described in the HiSparse paper: within a step, hits are promoted above
    newly fetched misses, so one-off selections leave first."""

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        self.prio[sel[~hit]] = t
        self.prio[sel[hit]] = t + 0.5
        if new_unit >= 0:
            self.prio[new_unit] = t + 0.5


@register("fifo")
class FIFO(Policy):
    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        self.prio[sel[~hit]] = t
        if new_inserted:
            self.prio[new_unit] = t


@register("random")
class Random(Policy):
    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.rng = np.random.default_rng(self.seed)

    def victim_priority(self, t, units):
        return self.rng.random(len(units))

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        pass


@register("lfu")
class LFU(Policy):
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
class Belady(Policy):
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
