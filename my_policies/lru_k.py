"""LRU-K (O'Neil, O'Neil & Weikum, SIGMOD 1993).

Evict the unit whose K-th most recent reference is oldest (the largest "backward
K-distance"). Units with fewer than K references count as infinitely distant, so they
leave first. Among those, ties go to plain LRU (the oldest last reference leaves first).
LRU-1 is plain LRU.

Correlated reference period (CRP): a token is usually selected for several steps in a
row (about 66% of a step's selection was also selected at the step before). Counting
every step as a reference makes LRU-2 almost the same as LRU, because any token selected
in two consecutive steps has its 2nd-to-last reference at t-1. With `crp > 0`, a
selection within `crp` steps of the previous one continues the same "burst": it updates
the burst's time but doesn't count as a new reference. LRU-K then ranks tokens by when
their K-th most recent *burst* ended, so tokens that keep coming back after dropping out
are kept longer than tokens that showed up once.

History survives eviction, like the built-in `lfu`. That's the "retained information"
of the original paper, with no time limit.

Variants:
  lru-2          K=2, every step is a reference (the textbook version)
  lru-2-crp      K=2, consecutive-step selections merged into one burst
  lru-3-crp      K=3, same
"""

import numpy as np

from hisim import PriorityCache, register


class _LRUK(PriorityCache):
    K = 2
    CRP = 0  # steps; a re-selection at most this many steps after the last one is correlated

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)
        # hist[u, i] = time of u's (i+1)-th most recent reference (burst), -1 = none
        self.hist = np.full((n_units, self.K), -1.0)
        self.scale = 1.0 / (self.T + 2)

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        refs = sel
        if new_unit >= 0:
            refs = np.unique(np.append(sel, new_unit))  # sel is already unique and sorted

        h = self.hist
        last = h[refs, 0]
        new_ref = (last < 0) | (t - last > self.CRP)

        # a new reference shifts the history and records t
        nr = refs[new_ref]
        if self.K > 1:
            h[nr, 1:] = h[nr, :-1]
        h[nr, 0] = t
        # a correlated reference only extends the current burst
        h[refs[~new_ref], 0] = t

        # priority: K-th most recent reference time (-1 if fewer than K), tie-broken by
        # the last reference. The tie-break term is in (0, 1), so it never outranks a
        # whole step of K-distance.
        self.prio[refs] = h[refs, self.K - 1] + (h[refs, 0] + 1) * self.scale


@register("lru-2")
class LRU2(_LRUK):
    K, CRP = 2, 0


@register("lru-2-crp")
class LRU2CRP(_LRUK):
    K, CRP = 2, 1


@register("lru-3-crp")
class LRU3CRP(_LRUK):
    K, CRP = 3, 1
