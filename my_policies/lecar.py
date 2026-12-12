'''
Source: https://files.usenix.org/s3fs-public/cdn/hotstorage18-paper-vietri.pdf

Learning Cache Replacement (LeCaR)

This is a mixed strategy between LRU and LFU. At any step, we randomly choose whether to use
LRU or LFU based on a probability distribution weighted by w_LRU and w_LFU. These weights are 
adjusted as "poor" evictions are made by either policy to reflect the regret of the history of evictions.

Note: This is not exactly the same as the LeCaR implementation from the paper which relies on a single
cache instance for the entire model's accesses to different pages of memory. We adapt this policy to our
KV cache eviction by keeping a single cache for each layer for accesses to token positions on a single request.

Data structures needed:
- history of evictions for each of the units under the LRU policy (HLRU)
- history of evictions each of the units under the LFU policy (HLFU)
- w_LRU and w_LFU (must add to 1)
- counts of selections for each token for each unit within this layer

************************************

Algorithm (from the paper https://files.usenix.org/s3fs-public/cdn/hotstorage18-paper-vietri.pdf):

    LeCaR(LRU,LFU)
        Input: requested page q
        if q is in C then                  
            C.UPDATEDATASTRUCTURE(q)                        // q already in cache, update LRU and LFU information
        else
            if q is in HLRU then                            
                HLRU.DELETE(q)                              // we need q but HLRU last evicted it, we will add q back to C so we remove it from eviction history
            else if q is in HLFU then
                HLFU.DELETE(q)                              // we need q but HLFU last evicted it, we will add q back to C so we remove it from eviction history
            UPDATEWEIGHT(q,λ,d)                             // update w_LRU and w_LFU
            if (Cache C is full) then                       // cache is full, we need to evict
                action = (LRU, LFU) w/ prob (wLRU,wLFU)     // randomly choose which policy we want
                if (action == LRU) then               
                    if HLRU is full then                    // use LRU to perform eviction
                        HLRU.DELETE(LRU(HLRU))              // remove the oldest history entry if history becomes too full
                    HLRU.ADD(LRU(C))                        // add LRU(C) to the eviction history
                    C.DELETE(LRU(C))                        // remove LRU(C) from cache
                else
                    if HLFU is full then                    // similar logic for LFU
                        HLFU.DELETE(LRU(HLFU))
                    HLFU.ADD(LFU(C))
                    C.DELETE(LFU(C))
            C.ADD(q)
            
            
    UpdateWeight(q, lambda, d)
        Input: page q, learning rate λ, discount rate d
        t := time spent by page q in History
        r := d^t
        if q is in HLRU then
            wLFU := wLFU * e^(λ*r) // increase wLFU
        else if q is in HLFU then
            wLRU := wLRU * e^(λ*r) // increase wLRU
        wLRU := wLRU/(wLRU +wLFU) // normalize
        wLFU := 1−wLRU
'''

import numpy as np

from hisim import PriorityCache, register

@register("LeCar")
class LeCar(PriorityCache):
    """Choose LRU or LFU once per decode-step eviction batch."""

    learning_rate = 0.45
    log_discount_base = np.log(0.005)

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)
        self.rng = np.random.default_rng(self.seed)
        self.count = np.zeros(n_units, dtype=np.float64)
        self.evicted_at = np.full((2, n_units), -1, dtype=np.int32)
        self.history = [np.empty(0, dtype=np.intp) for _ in range(2)]
        self.log_odds = 0.0  # log(w_LRU / w_LFU), initially equal weights
        self.log_discount = self.log_discount_base / max(1, self.capacity)

    def access(self, t, sel, hit, new_unit, scores):
        # Learn from current misses before PriorityCache chooses any victims.
        self._learn(t, sel[~hit])
        super().access(t, sel, hit, new_unit, scores)

    def _learn(self, t, missed):
        # Boost the other strategy by exp(learning_rate * discount ** age).
        # Normalization cancels in the ratio, so these boosts add in log space.
        evicted = self.evicted_at[:, missed]
        lru_steps = evicted[0, evicted[0] >= 0]
        lfu_steps = evicted[1, evicted[1] >= 0]
        if lru_steps.size or lfu_steps.size:
            lru_regret = np.exp(self.log_discount * (t - lru_steps)).sum()
            lfu_regret = np.exp(self.log_discount * (t - lfu_steps)).sum()
            self.log_odds += self.learning_rate * (lfu_regret - lru_regret)
            self.evicted_at[:, missed] = -1

    def victim_priority(self, t, units):
        w_lru = np.exp(-np.logaddexp(0.0, -self.log_odds))
        self.strategy = int(self.rng.random() >= w_lru)
        recency = self.prio[units]
        if self.strategy == 1:
            return self.count[units] + recency / (self.T + 1)
        return recency

    def evicted(self, t, units):
        strategy = self.strategy
        eviction_steps = self.evicted_at[strategy]
        history = self.history[strategy]
        history = np.concatenate((history[eviction_steps[history] >= 0], units))
        eviction_steps[units] = t
        overflow = len(history) - self.capacity
        if overflow > 0:
            eviction_steps[history[:overflow]] = -1
            history = history[overflow:]
        self.history[strategy] = history

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        self.count[sel] += 1
        self.prio[sel] = t
        if new_inserted:
            self.prio[new_unit] = t
            self.evicted_at[:, new_unit] = -1
