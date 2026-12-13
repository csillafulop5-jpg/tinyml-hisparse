"""S3-FIFO adapted to batched Top-K cache replay.

Current selections stay protected throughout eviction. The queues share the
resident slots, with the small-queue target (10% by default) guiding eviction.
FIFO order within a batch follows token ID, with a separate new write last.
Ghost membership is checked after the batch's evictions.
"""

from math import ceil

import numpy as np

from hisim import PriorityCache, register


ABSENT, SMALL, MAIN = 0, 1, 2


@register("s3-fifo")
class S3FIFO(PriorityCache):
    def __init__(self, seed: int = 0, small_fraction: float = 0.10):
        super().__init__(seed=seed)
        if not 0 < small_fraction < 1:
            raise ValueError("small_fraction must be between 0 and 1")
        self.small_fraction = small_fraction

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)
        self.small_target = max(1, ceil(self.capacity * self.small_fraction))
        self.ghost_limit = self.capacity - self.small_target
        self.queue = np.zeros(n_units, dtype=np.uint8)
        self.credit = np.zeros(n_units, dtype=np.uint8)
        self.order = np.zeros(n_units, dtype=np.int64)
        # An insertion sequence number lets us expire old ghost IDs in bulk.
        self.ghost_order = np.zeros(n_units, dtype=np.int64)
        self.clock = 0
        self.ghost_clock = 0
        self.small_size = 0

    def _append(self, units):
        self.order[units] = self.clock + np.arange(len(units))
        self.clock += len(units)

    def victim_priority(self, t, units):
        """Side-effect-free ranking of `units` (lower = evicted first), in the order
        select_victims would evict them. Used when S3-FIFO votes as an expert in
        CASHS / lecar-vote (my_policies/cashs.py); its own cache still evicts with select_victims."""
        q, c, o = self.queue[units], self.credit[units].astype(np.float64), self.order[units]
        big = 2.0 * (self.clock + 1)             # > clock + any order value
        band = 5 * big                           # > any main rank (credit <= 3)
        small = q == SMALL
        hot = small & (c >= 2)
        cold = small & ~hot
        pr = band + c * big + o                  # main: CLOCK sweeps, by (credit, FIFO)
        # a small scan promotes hot units to the main tail with credit 0: after every
        # credit-0 main unit, before the credit-1 ones
        pr[hot] = band + self.clock + o[hot]
        if self.small_size >= self.small_target or not (~small).any():
            pr[cold] = o[cold]                   # small tail goes first
        else:
            pr[small] = 2 * band + o[small]      # small only once main runs out
        return pr

    def select_victims(self, t, units, count):
        ordered = np.argsort(self.order[units])
        in_small = self.queue[units[ordered]] == SMALL
        small = ordered[in_small]
        main = ordered[~in_small]
        victims = []
        remaining = count
        while remaining:
            if len(small) and (self.small_size >= self.small_target or not len(main)):
                # Once a small scan starts, continue through promotions until a
                # victim is found. Reconsider the threshold after each victim.
                cold = np.flatnonzero(self.credit[units[small]] < 2)
                budget = max(1, self.small_size - self.small_target + 1)
                within_budget = np.searchsorted(cold, budget - 1)
                take = min(remaining, within_budget + 1, len(cold))
                finished = take == remaining or within_budget < len(cold)
                stop = cold[take - 1] + 1 if finished else len(small)
                evicted = small[cold[:take]]
                scanned = small[:stop]
                promoted = scanned[self.credit[units[scanned]] >= 2]
                self.queue[units[promoted]] = MAIN
                self.credit[units[promoted]] = 0
                self._append(units[promoted])
                main = np.concatenate((main, promoted))
                self.small_size -= stop
                small = small[stop:]
                self.ghost_order[units[evicted]] = self.ghost_clock + 1 + np.arange(take)
                self.ghost_clock += take
            else:
                # Scan complete FIFO passes in bulk. The last pass can stop
                # partway through once it finds the final required victim.
                cold = np.flatnonzero(self.credit[units[main]] == 0)
                take = min(remaining, len(cold))
                stop = cold[take - 1] + 1 if take == remaining else len(main)
                evicted = main[cold[:take]]
                scanned = main[:stop]
                rotated = scanned[self.credit[units[scanned]] > 0]
                self.credit[units[rotated]] -= 1
                self._append(units[rotated])
                main = np.concatenate((main[stop:], rotated))

            self.queue[units[evicted]] = ABSENT
            victims.append(evicted)
            remaining -= take

        return np.concatenate(victims)

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        # A selected token written for free can be marked as a hit by the
        # simulator, but it starts with zero reuse credit.
        resident = self.queue[sel] != ABSENT
        hits = sel[hit & resident]
        self.credit[hits] = np.minimum(self.credit[hits] + 1, 3)
        admitted = sel[~resident]
        if new_inserted and not np.any(admitted == new_unit):
            admitted = np.append(admitted, new_unit)

        ghost_hits = self.ghost_order[admitted] > max(0, self.ghost_clock - self.ghost_limit)
        self.queue[admitted] = np.where(ghost_hits, MAIN, SMALL)
        self.small_size += np.count_nonzero(~ghost_hits)
        self.ghost_order[admitted] = 0
        self.credit[admitted] = 0
        self._append(admitted)
