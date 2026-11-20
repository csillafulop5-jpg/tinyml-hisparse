"""Template for your own policy. Copy this file to my_policies/<something>.py (no leading "_"),
rename the class and the @register name, then run:

    python scripts/bench.py --add my-policy

Files in my_policies/ whose names start with "_" are NOT loaded, so this template stays inactive.

How the simulator calls a policy (one instance per (layer, group) cache, reset before each):
  reset(n_units, stream, new_units, scores)  once, before replaying the cache's stream
  victim_priority(t, units)                  priorities of eviction candidates, LOWER = evicted first
  update(t, sel, hit, new_unit, new_inserted, scores)   after step t is served
  evicted(t, units)                          optional: units evicted during step t (e.g. ARC's ghost lists)
  self.capacity                              the cache size in units (set before reset)
Selected units at step t are always protected; you only choose among the other residents.
Online policies must only use information up to step t: do not read stream[t+1:] (only belady may).
Keep update() vectorized (numpy on the whole `sel` array); it runs 36,000 times per trace.
"""

import numpy as np

from hisim import Policy, register


@register("my-policy")
class MyPolicy(Policy):
    needs_scores = False  # set True to get the Top-K scores in update() (trace needs --record-scores)
    offline = False       # set True only if you look at the future (like belady)

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)  # creates self.prio (zeros) and self.T
        # add your own per-unit state here, e.g. self.count = np.zeros(n_units)

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        # example = plain LRU: whatever was used at step t gets the highest priority
        self.prio[sel] = t
        if new_unit >= 0:
            self.prio[new_unit] = t
