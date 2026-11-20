"""Template for your own policy. Copy this file to my_policies/<something>.py (no leading "_"),
rename the class and the @register name, then run:

    python scripts/bench.py --add my-policy

Files in my_policies/ whose names start with "_" are NOT loaded, so this template stays inactive.

A policy IS the cache (hisim/cache.py): it decides what to keep and what to evict, and keeps
track of its own contents. One instance is reused for every (layer, group) cache; before
each one the simulator clears it and calls reset(). Then, for every decode step t:

  simulator -> cache : access(t, sel, ...)   "step t needs the tokens in sel"
  cache              : evicts / loads whatever it decides, updating its own state
  simulator          : misses = tokens in sel that weren't cached before the step; then checks
                       that all of sel is cached, size <= capacity, and that the cache only
                       loaded tokens in sel (plus the token generated at step t)

Two ways to write one:

A) PriorityCache (easiest, most policies): keep a score per unit in self.prio; the base
   class fetches the misses and evicts the LOWEST-prio units that aren't selected this step.
     reset(n_units, stream, new_units, scores)             once per cache (call super().reset)
     update(t, sel, hit, new_unit, new_inserted, scores)   after step t is served
     victim_priority(t, units)   optional: compute priorities at eviction time instead
     evicted(t, units)           optional: told which units are being evicted (ARC's ghosts)

B) Cache (full control: your own lists/queues, your own eviction order, ...):
     access(t, sel, hit, new_unit, scores)   serve the step yourself, recording every change
     with self.insert(units) / self.evict(units); read self.resident[u], self.size,
     self.contents() for what's cached

Arguments: sel = units selected at step t (sorted), hit = bool mask over sel (was cached
before this step), new_unit = token generated at step t (written on the GPU, free to keep),
scores = attention scores aligned with sel (or None), self.capacity = cache size.

Rules: online policies only use information up to step t (never stream[t+1:]; only belady,
offline = True, may). Keep everything vectorized numpy: a step runs 36,000 times per trace.
"""

import numpy as np

from hisim import Cache, PriorityCache, register


# ---------------------------------------------------------------- A) PriorityCache
@register("my-policy")
class MyPolicy(PriorityCache):
    needs_scores = False  # set True to get the Top-K scores (trace needs --record-scores)
    offline = False       # set True only if you look at the future (like belady)

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)  # creates self.prio (zeros)
        # add your own per-unit state here, e.g. self.count = np.zeros(n_units)

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        # example = plain LRU: whatever was used at step t gets the highest priority
        self.prio[sel] = t
        if new_unit >= 0:
            self.prio[new_unit] = t


# ---------------------------------------------------------------- B) Cache, full control
@register("my-cache")
class MyCache(Cache):
    """Example: LRU written from scratch. It doesn't keep the generated token (it is fetched
    the first time it's selected again), so its numbers differ slightly from `lru`."""

    def reset(self, n_units, stream, new_units, scores):
        self.last = np.full(n_units, -1)  # last step each unit was used

    def access(self, t, sel, hit, new_unit, scores):
        # sel = the tokens step t needs. Some are cached already, the rest must be loaded.
        missing = sel[~self.resident[sel]]
        # not enough free space? THIS policy picks the victims: the least recently used
        # cached tokens, skipping the ones step t needs
        overflow = self.size + len(missing) - self.capacity
        if overflow > 0:
            cached = self.contents()
            cand = cached[~np.isin(cached, sel)]
            oldest = cand[np.argsort(self.last[cand], kind="stable")[:overflow]]
            self.evict(oldest)      # record our decision in our own state
        self.insert(missing)        # load the misses (the simulator counts them, not us)
        self.last[sel] = t          # remember the recency for next time
