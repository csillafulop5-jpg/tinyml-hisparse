"""arc-prio: the PriorityCache version of ARC, kept as an expert for the shadow-cache
policies (CASHS, lecar-vote, lecar-all). main's my_policies/arc.py is now a full Cache
(PR #5) with no victim_priority, so it can't rank another cache's eviction candidates.
This file is the earlier PriorityCache ARC, unchanged except for its registered name, so
all numbers reported for those policies stay exactly the same.

ARC: Adaptive Replacement Cache (Megiddo & Modha, FAST 2003), textbook version.

Four lists, cache size c:
  T1  resident, referenced once recently        (recency)
  T2  resident, referenced at least twice        (frequency)
  B1  ghosts: ids recently evicted from T1        (no data, just the id)
  B2  ghosts: ids recently evicted from T2
p is the target size of T1 (starts at 0) and adapts online:
  miss on a B1 ghost -> T1 was too small: p += max(|B2| / |B1|, 1)
  miss on a B2 ghost -> T2 was too small: p -= max(|B1| / |B2|, 1)
REPLACE evicts the LRU end of T1 while |T1| > p, otherwise the LRU end of T2, and the
evicted id goes to the matching ghost list. A hit (or ghost hit) moves the unit to T2;
a brand-new unit enters T1. Ghost lists are trimmed so |T1| + |B1| <= c and
|T1| + |T2| + |B1| + |B2| <= 2c.

Adaptation to this simulator (a step serves ~2048 requests at once, not one). Built on
PriorityCache so evictions are batched exactly like the other policies:
  * Evictions for step t happen before update(t), so each step's evictions use the p
    from the end of step t-1, and REPLACE is applied as one batch: the oldest
    max(0, |T1| - p) evictable T1 units first, then T2 in LRU order, then the rest of T1.
  * All ghost hits of a step adapt p together, with the list sizes at the start of the
    step (the same total as applying them one by one with fixed ratios).
  * The selected units can't be evicted, so REPLACE skips them (PriorityCache only
    offers unprotected units).
  * The newly generated token (written into the cache by the simulator) enters T1.

Note: in sparse attention about 2/3 of a step's selection was also selected at the step
before, so "referenced twice" happens almost immediately and most of the cache ends up
in T2. That makes this basic ARC close to LRU; see the LRU-K "crp" variants for one fix.
"""

import numpy as np

from hisim import PriorityCache, register

NONE, T1, T2, B1, B2 = 0, 1, 2, 3, 4


@register("arc-prio")
class ARCPrio(PriorityCache):
    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)
        self.c = int(self.capacity)
        self.where = np.zeros(n_units, dtype=np.int8)   # which list each unit is in
        self.last = np.full(n_units, -1, dtype=np.int64)  # last reference step (LRU order)
        self.n1 = self.n2 = 0                             # |T1|, |T2|
        self.p = 0.0
        # ghost lists as id arrays, oldest first; entries that left the list (ghost hit)
        # are dropped lazily by checking `where`
        self.g1 = np.empty(0, dtype=np.int64)
        self.g2 = np.empty(0, dtype=np.int64)
        self.BIG = self.T + 10

    # ------------------------------------------------------------ eviction (REPLACE)
    def victim_priority(self, t, units):
        w, last = self.where[units], self.last[units]
        pr = last - 2 * self.BIG                  # T2: middle band, LRU order inside
        in1 = np.flatnonzero(w == T1)
        if len(in1):
            m = max(0, int(np.ceil(self.n1 - self.p)))  # how many T1 evictions before T2
            order = in1[np.argsort(last[in1], kind="stable")]
            pr[order[:m]] = last[order[:m]] - 3 * self.BIG  # lowest: evicted first
            pr[order[m:]] = last[order[m:]] - 1 * self.BIG  # highest: only if T2 runs out
        return pr

    def evicted(self, t, units):
        w = self.where[units]
        for lst, ghost in ((T1, B1), (T2, B2)):
            u = units[w == lst]
            if not len(u):
                continue
            u = u[np.argsort(self.last[u], kind="stable")]  # LRU first = oldest ghost
            self.where[u] = ghost
            if lst == T1:
                self.n1 -= len(u)
                self.g1 = np.concatenate([self.g1, u])
            else:
                self.n2 -= len(u)
                self.g2 = np.concatenate([self.g2, u])

    # ------------------------------------------------------------ after each step
    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        # drop ghosts that were hit since (they are in T2 now)
        self.g1 = self.g1[self.where[self.g1] == B1]
        self.g2 = self.g2[self.where[self.g2] == B2]
        nb1, nb2 = len(self.g1), len(self.g2)

        w = self.where[sel]
        h1 = int((w == B1).sum())
        h2 = int((w == B2).sum())
        if h1:
            self.p = min(float(self.c), self.p + h1 * max(nb2 / nb1, 1.0))
        if h2:
            self.p = max(0.0, self.p - h2 * max(nb1 / max(nb2, 1), 1.0))

        # hits in T1 / T2 and ghost hits -> T2;  brand-new units -> T1
        self.n1 += int((w == NONE).sum()) - int((w == T1).sum())
        self.n2 += int(((w == T1) | (w == B1) | (w == B2)).sum())
        self.where[sel] = np.where(w == NONE, T1, T2).astype(np.int8)
        self.last[sel] = t

        if new_inserted and self.where[new_unit] == NONE:
            self.where[new_unit] = T1
            self.n1 += 1
            self.last[new_unit] = t
        elif new_unit >= 0 and self.where[new_unit] in (T1, T2):
            self.last[new_unit] = t

        # bound the ghost lists: |T1| + |B1| <= c, total <= 2c (drop the oldest ghosts)
        self.g1 = self.g1[self.where[self.g1] == B1]
        self.g2 = self.g2[self.where[self.g2] == B2]
        drop = len(self.g1) - max(0, self.c - self.n1)
        if drop > 0:
            self.where[self.g1[:drop]] = NONE
            self.g1 = self.g1[drop:]
        drop = self.n1 + self.n2 + len(self.g1) + len(self.g2) - 2 * self.c
        if drop > 0:
            d2 = min(drop, len(self.g2))
            self.where[self.g2[:d2]] = NONE
            self.g2 = self.g2[d2:]
            d1 = min(drop - d2, len(self.g1))
            if d1 > 0:
                self.where[self.g1[:d1]] = NONE
                self.g1 = self.g1[d1:]
