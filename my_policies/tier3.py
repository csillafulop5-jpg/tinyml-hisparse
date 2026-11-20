"""Three-list policies: tokens are grouped by how they have been selected so far.

  T1  "single": only ever selected for single, isolated steps
  S   "streak": has had a streak (selected in >= 2 consecutive steps), but hasn't come back yet
  T3  "recurring": came back after dropping out of the selection

On 100k traces, when a token drops out of the selection the chance it's selected again
within 20 steps is ~21% (T1), ~47% (S), ~66% (T3), so the groups carry information that
recency alone doesn't.

Two definitions of T3 (the "-any" / "-streaks" suffix):
  any      T3 = selected again after any gap (any number of streaks >= 2, of any length);
           S = has had a streak of >= 2 steps; T1 = otherwise
  streaks  T3 = has had >= 2 streaks of >= 2 steps; S = exactly one such streak; T1 = otherwise

Two ways to share the cache between the lists:
  tier3-*  strict order: every evictable T1 token goes before any S token, every S before any
           T3; least recently used first inside a list.
  arc3-*   adaptive, no tuning constant: each list remembers the ids of its last c evicted
           tokens (ghosts, c = cache size). When a missed token is a ghost, it was evicted but
           needed, and counts for the list it was evicted from. Each list's target size is the
           cache size times its share of this step's ghost hits; evictions take tokens from
           the lists that are most over their target (least recently used first).
  tier3-*-aging  strict order, but a token keeps its tier only while it is more recent than
           the oldest evictable token of the tier below (no stale tokens protected forever).
  arc3r-*  like arc3, but lists share the cache by ghost hits PER GHOST (how likely an evicted
           token of that list is to be needed again) instead of raw ghost-hit counts.
The token generated at step t is written into the cache (T1) like the other policies do.
"""

import numpy as np

from hisim import Cache, PriorityCache, register

T1, S, T3 = 0, 1, 2


class _History:
    """Per-token selection history: current streak and how many streaks so far."""

    STRICT = False  # False: "-any" definition of T3; True: "-streaks"

    def _reset_history(self, n_units):
        self.last_sel = np.full(n_units, -2, dtype=np.int64)  # last step selected
        self.run = np.zeros(n_units, dtype=np.int32)          # length of the current/last streak
        self.n_runs = np.zeros(n_units, dtype=np.int32)       # streaks of any length
        self.n_long = np.zeros(n_units, dtype=np.int32)       # streaks that reached >= 2 steps

    def _observe(self, t, sel):
        cont = self.last_sel[sel] == t - 1
        run = np.where(cont, self.run[sel] + 1, 1)
        self.run[sel] = run
        self.n_runs[sel] += ~cont
        self.n_long[sel] += run == 2
        self.last_sel[sel] = t

    def tier(self, units):
        if self.STRICT:
            n = self.n_long[units]
            return np.where(n >= 2, T3, np.where(n == 1, S, T1))
        return np.where(self.n_runs[units] >= 2, T3, np.where(self.n_long[units] >= 1, S, T1))


# ---------------------------------------------------------------- strict tiers
class _Tier3(_History, PriorityCache):
    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)
        self._reset_history(n_units)
        self.BIG = self.T + 10
        self.last_use = np.full(n_units, -1, dtype=np.int64)

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        self._observe(t, sel)
        self.prio[sel] = self.tier(sel) * self.BIG + t   # tier first, then recency
        self.last_use[sel] = t
        if new_inserted:
            self.prio[new_unit] = T1 * self.BIG + t
            self.last_use[new_unit] = t


class _Tier3Aging(_Tier3):
    """Strict tiers, but a token only keeps its tier while it is more recent than the oldest
    evictable token of the tier below; otherwise it counts as that lower tier (first T3 vs S,
    then S vs T1). Tiers reorder tokens only within the time span the lower tier covers, so
    tokens that haven't been used for a long time can't be protected forever."""

    def victim_priority(self, t, units):
        last = self.last_use[units]
        eff = self.tier(units)
        for lower in (S, T1):
            m = eff == lower
            if m.any():
                eff[(eff > lower) & (last < last[m].min())] = lower
        return eff * self.BIG + last


@register("tier3-any")
class Tier3Any(_Tier3):
    STRICT = False


@register("tier3-streaks")
class Tier3Streaks(_Tier3):
    STRICT = True


# ---------------------------------------------------------------- adaptive (ARC-style)
class _ARC3(_History, Cache):
    def reset(self, n_units, stream, new_units, scores):
        self._reset_history(n_units)
        self.c = self.capacity
        self.last = np.full(n_units, -1, dtype=np.int64)     # last use, for LRU inside a list
        self.ghost = np.full(n_units, -1, dtype=np.int8)     # list a ghost was evicted from
        self.ghosts = [np.empty(0, dtype=np.int64) for _ in range(3)]  # per list, oldest first
        self.target = np.full(3, self.c / 3.0)

    def access(self, t, sel, hit, new_unit, scores):
        missing = sel[~self.resident[sel]]

        # 1. where did this step's evicted-but-needed tokens come from? -> new targets
        g = self.ghost[missing]
        counts = np.bincount(g[g >= 0], minlength=3).astype(float)
        weight = self._weights(counts, np.array([len(gh) for gh in self.ghosts], dtype=float))
        if weight.sum() > 0:
            self.target = self.c * weight / weight.sum()
        self.ghost[missing] = -1
        self.ghosts = [gh[self.ghost[gh] == k] for k, gh in enumerate(self.ghosts)]

        # 2. update the history (tiers can change), recency
        self._observe(t, sel)
        self.last[sel] = t

        # 3. make room, never evicting what this step needs
        write_new = new_unit >= 0 and not self.resident[new_unit] and not (sel == new_unit).any()
        need = self.size + len(missing) + int(write_new) - self.c
        if need > 0:
            inside = self.contents()
            evictable = inside[~(np.isin(inside, sel) | (inside == new_unit))]
            if need > len(evictable):
                write_new, need = False, need - 1
            after = np.concatenate([inside, missing, [new_unit] if write_new else []]).astype(np.int64)
            size = np.bincount(self.tier(after), minlength=3).astype(float)
            ev_tier = self.tier(evictable)
            avail = np.bincount(ev_tier, minlength=3)
            take = self._waterfill(size - self.target, avail, need)
            for k in range(3):
                if take[k]:
                    cand = evictable[ev_tier == k]
                    self._evict_lru(cand, take[k], k)

        # 4. load the misses (and the generated token)
        self.insert(missing if not write_new else np.append(missing, new_unit))
        if write_new:
            self.last[new_unit] = t
            self.ghost[new_unit] = -1

    def _weights(self, counts, n_ghosts):
        """How to share the cache: by this step's ghost hits per list (counts)."""
        return counts

    @staticmethod
    def _waterfill(excess, avail, need):
        """Evict `need` tokens so that the lists end up as evenly over their targets as
        possible: take e_k = clip(excess_k - L, 0, avail_k) with the level L chosen so the
        e_k add up to `need` (then round to integers)."""
        lo, hi = float(excess.min() - need - 1), float(excess.max() + 1)
        for _ in range(50):
            mid = (lo + hi) / 2
            if np.clip(excess - mid, 0, avail).sum() > need:
                lo = mid
            else:
                hi = mid
        e = np.clip(excess - hi, 0, avail)
        take = np.floor(e).astype(np.int64)
        rest = need - int(take.sum())
        for k in np.argsort(-(e - take)):        # hand out the remainder, largest fractions first
            if rest == 0:
                break
            add = min(rest, int(avail[k] - take[k]))
            take[k] += add
            rest -= add
        return take

    def _evict_lru(self, cand, k, lst):
        victims = cand[np.argsort(self.last[cand], kind="stable")[:k]]
        self.evict(victims)
        self.ghost[victims] = lst
        gh = np.concatenate([self.ghosts[lst], victims])
        gh = gh[self.ghost[gh] == lst]          # drop ids that came back or moved meanwhile
        rev = gh[::-1]                          # an id evicted twice: keep only its latest entry
        _, first = np.unique(rev, return_index=True)
        gh = rev[np.sort(first)][::-1]
        if len(gh) > self.c:                    # each list remembers its last c evictions
            self.ghost[gh[: len(gh) - self.c]] = -1
            gh = gh[len(gh) - self.c:]
        self.ghosts[lst] = gh


@register("arc3-any")
class ARC3Any(_ARC3):
    STRICT = False


@register("arc3-streaks")
class ARC3Streaks(_ARC3):
    STRICT = True


@register("tier3-any-aging")
class Tier3AnyAging(_Tier3Aging):
    STRICT = False


@register("tier3-streaks-aging")
class Tier3StreaksAging(_Tier3Aging):
    STRICT = True


class _ARC3Rate(_ARC3):
    """arc3 that shares the cache by ghost hits PER GHOST (hit rate of each list's ghosts)
    instead of raw counts: a list gets more room when its evicted tokens are more likely to be
    needed again, not just because it is big (a big list has many ghosts, hence many hits)."""

    def _weights(self, counts, n_ghosts):
        return np.divide(counts, n_ghosts, out=np.zeros(3), where=n_ghosts > 0)


@register("arc3r-any")
class ARC3RateAny(_ARC3Rate):
    STRICT = False


@register("arc3r-streaks")
class ARC3RateStreaks(_ARC3Rate):
    STRICT = True


class _Tier3Bonus(_Tier3):
    """Recency plus an adaptive tier bonus: a token ranks as if it had been used
    `bonus * tier` steps more recently than it was (T1 +0, S +bonus, T3 +2*bonus).
    bonus = 0 is plain LRU, a huge bonus is the strict tiers (tier3-*).

    The bonus tunes itself from ghosts (each evicted token is remembered with its tier; the
    last c evictions are kept). Each step, the ghost-hit rate PER GHOST of the higher tiers
    (S + T3) is compared with T1's: if evicted higher-tier tokens are needed again more often,
    bonus grows by the number of those ghost hits, otherwise it shrinks by T1's ghost hits
    (like ARC's p, in steps instead of slots)."""

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)
        self.bonus = 0.0
        self.ghost = np.full(n_units, -1, dtype=np.int8)   # tier at eviction, -1 = not a ghost
        self.ghost_list = np.empty(0, dtype=np.int64)       # oldest first

    def victim_priority(self, t, units):
        return self.last_use[units] + self.bonus * self.tier(units)

    def evicted(self, t, units):
        self.ghost[units] = self.tier(units)
        gl = np.concatenate([self.ghost_list[self.ghost[self.ghost_list] >= 0], units])
        rev = gl[::-1]                                       # keep each id's latest eviction
        _, first = np.unique(rev, return_index=True)
        gl = rev[np.sort(first)][::-1]
        if len(gl) > self.capacity:                          # remember the last c evictions
            self.ghost[gl[: len(gl) - self.capacity]] = -1
            gl = gl[len(gl) - self.capacity:]
        self.ghost_list = gl

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        missing = sel[~hit]
        g = self.ghost[missing]
        live = self.ghost_list[self.ghost[self.ghost_list] >= 0]
        n_lo = int((self.ghost[live] == T1).sum())
        n_hi = len(live) - n_lo
        h_lo = int((g == T1).sum())
        h_hi = int((g > T1).sum())
        r_lo = h_lo / n_lo if n_lo else 0.0
        r_hi = h_hi / n_hi if n_hi else 0.0
        if r_hi > r_lo:
            self.bonus += h_hi
        elif r_lo > r_hi:
            self.bonus = max(0.0, self.bonus - h_lo)
        self.ghost[missing] = -1
        super().update(t, sel, hit, new_unit, new_inserted, scores)


@register("tier3-bonus")
class Tier3Bonus(_Tier3Bonus):
    STRICT = True
