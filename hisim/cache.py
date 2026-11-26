"""Cache interface. A replacement policy is a Cache subclass that manages its own contents.

The simulator uses only three methods:

    cache.setup(n_units, capacity, stream, new_units, scores)   before each (layer, group) cache
    cache.access(t, sel, hit, new_unit, scores)                 serve decode step t
    cache.contents()                                            the units currently cached

It keeps its own record of the contents, counts hits from what was cached *before* each step,
and checks after each step that every unit in ``sel`` is cached, at most ``capacity`` units
are cached, and the only new units are ones selected at step t or the unit generated at step
t (no free prefetching). A cache never reports its own hit rate. ``resident``, ``size``,
``insert`` and ``evict`` are helpers for writing a cache; the simulator doesn't use them.

Two ways to write a policy:
  * ``PriorityCache`` (most policies): keep a priority per unit in ``self.prio`` and update it
    in ``update()``; the base class fetches the misses and evicts the lowest-priority
    units that aren't selected this step.
  * ``Cache`` directly: implement ``access()`` and move units in and out with
    ``self.insert(units)`` / ``self.evict(units)`` (e.g. list-based ARC, prefetching).
"""

from __future__ import annotations

import numpy as np


class Cache:
    """Base class. One instance is reused for every (layer, group) cache: ``setup`` (called by
    the simulator) clears the contents and then calls ``reset`` for the policy's own state."""

    name = "base"
    offline = False       # True if the policy looks at the future (e.g. Belady)
    needs_scores = False  # True if the policy uses `scores` (trace collected with --record-scores)

    def __init__(self, seed: int = 0):
        self.seed = seed

    # ------------------------------------------------------------ called by the simulator
    def setup(self, n_units: int, capacity: int, stream: list[np.ndarray], new_units: np.ndarray,
              scores: list[np.ndarray] | None) -> None:
        self.capacity = capacity
        self.resident = np.zeros(n_units, dtype=bool)        # resident[u]: unit u is cached
        self.slots = np.full(capacity, -1, dtype=np.int64)   # unit held by each slot (-1 = free)
        self.slot_of = np.full(n_units, -1, dtype=np.int64)  # slot holding each unit
        self.size = 0
        self.T = len(stream)
        self.reset(n_units, stream, new_units, scores)

    def access(self, t: int, sel: np.ndarray, hit: np.ndarray, new_unit: int,
               scores: np.ndarray | None) -> None:
        """Serve decode step t. Afterwards every unit in ``sel`` must be resident.

        sel      : units selected at step t (sorted, unique)
        hit      : bool mask over ``sel``: True if it was resident before this step (or is the
                   token generated at this step, which is produced on the GPU)
        new_unit : unit whose KV is generated at step t (-1 if not modelled); the cache may
                   keep it (no fetch needed) or not
        scores   : float32 array aligned with ``sel`` (oracle: head-averaged attention prob.;
                   Quest: page upper-bound logit), or None if the trace has no scores
        """
        raise NotImplementedError

    def reset(self, n_units: int, stream: list[np.ndarray], new_units: np.ndarray,
              scores: list[np.ndarray] | None) -> None:
        """Initialise the policy's own state. ``stream[t]`` = units selected at step t, the
        whole future: only offline policies (Belady) may look beyond the current step."""

    # ------------------------------------------------------------ helpers for subclasses
    def insert(self, units: np.ndarray) -> None:
        """Put units into the lowest free slots (in order). There must be room."""
        if len(units) == 0:
            return
        free = np.flatnonzero(self.slots < 0)[: len(units)]
        if len(free) < len(units):
            raise ValueError(f"cache full: can't insert {len(units)} units into {len(free)} free slots")
        self.slots[free] = units
        self.slot_of[units] = free
        self.resident[units] = True
        self.size += len(units)

    def evict(self, units: np.ndarray) -> None:
        """Remove resident units."""
        if len(units) == 0:
            return
        self.slots[self.slot_of[units]] = -1
        self.slot_of[units] = -1
        self.resident[units] = False
        self.size -= len(units)

    def contents(self) -> np.ndarray:
        """Resident units, in slot order."""
        return self.slots[self.slots >= 0]


class PriorityCache(Cache):
    """Fetch every missing selected unit; when full, evict the units with the LOWEST
    ``self.prio`` among those that are neither selected this step nor the newly generated unit.
    The generated unit is written into the cache if there is (or can be made) room.

    Subclasses implement ``update`` (and optionally ``reset`` / ``victim_priority`` /
    ``select_victims`` / ``evicted``)."""

    def reset(self, n_units, stream, new_units, scores):
        """Subclasses that override this must call ``super().reset(...)`` (creates self.prio)."""
        self.prio = np.zeros(n_units, dtype=np.float64)
        self._protected = np.zeros(n_units, dtype=bool)

    def victim_priority(self, t: int, units: np.ndarray) -> np.ndarray:
        """Priorities of eviction candidates (lower = evicted first)."""
        return self.prio[units]

    def select_victims(self, t: int, units: np.ndarray, count: int) -> np.ndarray:
        """Return ``count`` distinct indices into the eligible units."""
        priorities = self.victim_priority(t, units)
        if count == len(units):
            return np.arange(count)
        return np.argpartition(priorities, count - 1)[:count]

    def evicted(self, t: int, units: np.ndarray) -> None:
        """Optional: told which units are about to be evicted at step t (before ``update``)."""

    def update(self, t: int, sel: np.ndarray, hit: np.ndarray, new_unit: int,
               new_inserted: bool, scores: np.ndarray | None) -> None:
        """Called after step t is served. ``new_inserted``: the generated unit was placed into
        the cache this step. Other arguments as in ``Cache.access``."""
        raise NotImplementedError

    def access(self, t, sel, hit, new_unit, scores):
        res = self.resident
        incoming = sel[~res[sel]]  # must be fetched (or, for new_unit, written) this step
        new_needs_slot = new_unit >= 0 and not res[new_unit]
        new_is_selected = bool(new_needs_slot and len(incoming) and (incoming == new_unit).any())
        want_extra = new_needs_slot and not new_is_selected  # optional write of the new unit

        prot = self._protected
        prot[sel] = True
        if new_unit >= 0:
            prot[new_unit] = True

        n_evict = max(0, len(incoming) + int(want_extra) - (self.capacity - self.size))
        if n_evict:
            occ = np.flatnonzero(self.slots >= 0)
            cand = occ[~prot[self.slots[occ]]]  # evictable slots, in slot order
            if n_evict > len(cand):
                if want_extra and n_evict - 1 <= len(cand):
                    want_extra, n_evict = False, n_evict - 1  # no room: skip writing new_unit
                else:
                    raise ValueError(f"step {t}: capacity {self.capacity} too small")
            if n_evict:
                candidates = self.slots[cand]
                units = candidates[self.select_victims(t, candidates, n_evict)]
                self.evicted(t, units)
                self.evict(units)

        self.insert(incoming if not want_extra else np.append(incoming, new_unit))

        prot[sel] = False
        if new_unit >= 0:
            prot[new_unit] = False
        new_inserted = bool(new_needs_slot and res[new_unit])
        self.update(t, sel, hit, new_unit, new_inserted, scores)
