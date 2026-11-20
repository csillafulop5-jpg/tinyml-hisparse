"""ARC: Adaptive Replacement Cache (Megiddo & Modha, FAST 2003), written as a full Cache.

Four lists, cache size c:
  T1  cached, referenced once recently            (recency)
  T2  cached, referenced at least twice            (frequency)
  B1  ghosts: ids recently evicted from T1          (no data, just the id)
  B2  ghosts: ids recently evicted from T2
p is the target size of T1 (starts at 0) and adapts online:
  request finds a B1 ghost -> T1 was too small: p += max(|B2| / |B1|, 1)
  request finds a B2 ghost -> T2 was too small: p -= max(|B1| / |B2|, 1)
REPLACE evicts the LRU end of T1 while |T1| > p, otherwise the LRU end of T2; the evicted
id goes to the matching ghost list. Lists are trimmed so |T1| + |B1| <= c and
|T1| + |T2| + |B1| + |B2| <= 2c.

One decode step requests ~2048 tokens at once, so each step is served in this order:
  1. hits: tokens in T1 move to T2 (now referenced twice); T2 hits stay in T2
  2. adapt p once for all of this step's ghost hits (list sizes as at the step's start)
  3. REPLACE as a batch: evict max(0, |T1| - p) LRU tokens from T1, the rest from T2's
     LRU end (switching lists if one runs out). Tokens requested this step are never evicted.
  4. load the misses: ghost hits (B1/B2) enter T2, brand-new tokens enter T1
  5. trim the ghost lists
The token generated at step t is written into T1 if there is (or can be made) room, like
the other policies do, so the comparison stays fair.

Note: in sparse attention about 2/3 of a step's selection was also selected at the step
before, so "referenced twice" happens almost immediately and most of the cache ends up in
T2. That keeps basic ARC close to LRU.
"""

import numpy as np

from hisim import Cache, register

NONE, T1, T2, B1, B2 = 0, 1, 2, 3, 4


@register("arc")
class ARC(Cache):
    def reset(self, n_units, stream, new_units, scores):
        self.c = self.capacity
        self.where = np.zeros(n_units, dtype=np.int8)     # which list each token is in
        self.last = np.full(n_units, -1, dtype=np.int64)  # last step it was used (LRU order)
        self.n1 = self.n2 = 0                             # |T1|, |T2|
        self.p = 0.0
        self.b1 = np.empty(0, dtype=np.int64)  # ghost ids, oldest first; ids that left a ghost
        self.b2 = np.empty(0, dtype=np.int64)  # list (ghost hit, trimmed) are dropped lazily

    def access(self, t, sel, hit, new_unit, scores):
        w = self.where[sel]
        cached = (w == T1) | (w == T2)

        # 1. hits: T1 -> T2 (which T1 hits count as a second reference: see _promote)
        in_t1 = sel[w == T1]
        to_t2 = in_t1[self._promote(t, in_t1)]
        self.where[to_t2] = T2
        self.n1 -= len(to_t2)
        self.n2 += len(to_t2)
        self.last[sel[cached]] = t

        # 2. adapt the target size of T1 to this step's ghost hits
        self.b1 = self.b1[self.where[self.b1] == B1]
        self.b2 = self.b2[self.where[self.b2] == B2]
        self._adapt_p(int((w == B1).sum()), int((w == B2).sum()))

        # 3. make room (REPLACE), never evicting what this step needs
        missing = sel[~cached]
        write_new = new_unit >= 0 and self.where[new_unit] in (NONE, B1, B2) and not (sel == new_unit).any()
        need = self.size + len(missing) + int(write_new) - self.c
        if need > 0:
            inside = self.contents()
            keep = np.isin(inside, sel) | (inside == new_unit)
            cand1 = inside[(self.where[inside] == T1) & ~keep]
            cand2 = inside[(self.where[inside] == T2) & ~keep]
            if need > len(cand1) + len(cand2):         # no room for the optional new-token write
                write_new, need = False, need - 1
            k1 = min(need, len(cand1), max(0, int(np.ceil(self.n1 - self.p))))
            k2 = min(need - k1, len(cand2))
            k1 = need - k2                             # T2 ran out: take the rest from T1
            self._evict_lru(cand1, k1, B1)
            self._evict_lru(cand2, k2, B2)

        # 4. load: ghost hits -> T2, brand-new -> T1
        wm = self.where[missing]
        new_t1 = missing[wm == NONE]
        if write_new:
            new_t1 = np.append(new_t1, new_unit)
        self.insert(missing if not write_new else np.append(missing, new_unit))
        self.where[missing[wm != NONE]] = T2
        self.where[new_t1] = T1
        self.n2 += int((wm != NONE).sum())
        self.n1 += len(new_t1)
        self.last[missing] = t
        if write_new:
            self.last[new_unit] = t

        # 5. trim the ghost lists (oldest first)
        self.b1 = self.b1[self.where[self.b1] == B1]
        self.b2 = self.b2[self.where[self.b2] == B2]
        self._trim(B1, len(self.b1) - max(0, self.c - self.n1))
        over = self.n1 + self.n2 + len(self.b1) + len(self.b2) - 2 * self.c
        if over > 0:
            d2 = min(over, len(self.b2))
            self._trim(B2, d2)
            self._trim(B1, over - d2)

    def _promote(self, t, in_t1):
        """Which of this step's T1 hits move to T2. Textbook: every hit is a second reference.
        ``self.last`` still holds each token's previous use (it's updated after this)."""
        return np.ones(len(in_t1), dtype=bool)

    def _adapt_p(self, h1, h2):
        """Textbook: each B1 ghost hit moves p up by max(|B2|/|B1|, 1), each B2 ghost hit down
        by max(|B1|/|B2|, 1) (all of the step's ghost hits applied together)."""
        if h1:
            self.p = min(float(self.c), self.p + h1 * max(len(self.b2) / len(self.b1), 1.0))
        if h2:
            self.p = max(0.0, self.p - h2 * max(len(self.b1) / len(self.b2), 1.0))

    def _evict_lru(self, cand, k, ghost):
        if k <= 0:
            return
        victims = cand[np.argsort(self.last[cand], kind="stable")[:k]]  # least recently used first
        self.evict(victims)
        self.where[victims] = ghost
        if ghost == B1:
            self.n1 -= k
            self.b1 = np.concatenate([self.b1, victims])
        else:
            self.n2 -= k
            self.b2 = np.concatenate([self.b2, victims])

    def _trim(self, ghost, k):
        if k <= 0:
            return
        lst = self.b1 if ghost == B1 else self.b2
        self.where[lst[:k]] = NONE
        if ghost == B1:
            self.b1 = lst[k:]
        else:
            self.b2 = lst[k:]


class _ARCDamped(ARC):
    """ARC with a damped target: p moves by ONE fixed step per decode step, in the direction
    of the step's ghost-hit evidence, instead of by every ghost hit times a ratio.

    The evidence is compared per ghost (hit rate of each ghost list), so a bigger ghost
    list doesn't win just by being bigger:
        h1 / |B1| > h2 / |B2|  ->  p += STEP * c   (tokens evicted from T1 come back more: grow T1)
        h1 / |B1| < h2 / |B2|  ->  p -= STEP * c   (grow T2)
    In the textbook update a step's ~100 ghost hits move p by hundreds of slots at once, and
    p spends most of the time at 0 (T1 gets no room).
    """

    STEP = 0.01  # fraction of the cache size per decode step

    def _adapt_p(self, h1, h2):
        r1 = h1 / len(self.b1) if len(self.b1) else 0.0
        r2 = h2 / len(self.b2) if len(self.b2) else 0.0
        if r1 > r2:
            self.p = min(float(self.c), self.p + self.STEP * self.c)
        elif r2 > r1:
            self.p = max(0.0, self.p - self.STEP * self.c)


@register("arc-damped")
class ARCDamped(_ARCDamped):
    STEP = 0.01


@register("arc-damped-0.5")
class ARCDamped05(_ARCDamped):
    STEP = 0.005


@register("arc-damped-2")
class ARCDamped2(_ARCDamped):
    STEP = 0.02


@register("arc-crp")
class ARCCRP(ARC):
    """ARC with a correlated reference period (CRP), like the LRU-K "-crp" variants.

    Selected again at the very next step = the same reference continuing (stays in T1,
    recency refreshed). Selected again after dropping out of the selection for at least one
    step = a real second reference (moves to T2). In plain ARC ~82% of hits are back-to-back
    re-selections, so almost every token reaches T2 after two steps and T2 ends up holding
    ~90% of the cache; with CRP, T2 means "tokens that come back" and T1 "tokens that are only
    streaky". Ghost hits (evicted, then requested again) are comebacks, so they still go to T2.
    """

    def _promote(self, t, in_t1):
        return self.last[in_t1] < t - 1


@register("arc-crp-damped")
class ARCCRPDamped(ARCCRP, ARCDamped):
    """CRP promotion (arc-crp) + damped target (arc-damped, 1% of the cache per step), so T1,
    which now holds the streaky-only tokens, can actually grow when B1 ghost hits ask for it."""
