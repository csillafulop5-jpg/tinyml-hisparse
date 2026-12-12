"""lecar-shadow: the lecar-all idea with an exact learning signal.

lecar-all-v2 learns from would-evict guesses made on the *real* cache. That signal barely
separates the good experts (they'd mostly evict the same tokens) and moved weight away from
attention-recency even though it is the best expert alone. Here each expert instead runs its
own full shadow cache next to the real one (same selections, its own contents, its own
evictions), so its actual miss count at every step is known.

Per step t (per layer):
  1. Expert j's loss is a discounted miss rate: L_j <- gamma * L_j + misses_j(t) / |sel(t)|,
     updated after the step, so step t's decision only uses steps < t.
  2. The real cache evicts with weights w = softmax(-eta * L):
       mode "pick": draw one expert from w (eta = inf: the expert with the lowest loss,
                    i.e. "follow the leader") and use its victim_priority on the real
                    candidates;
       mode "vote": every expert ranks the candidates (rank / n in [0, 1)), and the real
                    cache evicts the lowest sum_j w_j * rank_j: a weighted vote that can
                    produce orderings no single expert would.
       mode "approval": every expert votes for the n tokens it would evict (n = this
                    step's number of evictions); the tokens with the most weighted votes
                    are evicted, ties broken by the rank vote above (lecar-vote).
Experts must be PriorityCache policies whose victim_priority reads per-token state only
(attention-recency and its variants, lru-*, lfu): they are asked to rank tokens of the real
cache, which their shadow cache may not hold.

Cost: one extra full cache simulation per expert.
"""

import numpy as np

from hisim import PriorityCache, make_policy, register


class LeCarShadow(PriorityCache):
    experts = ()
    mode = "pick"          # "pick", "vote" or "approval"
    eta = np.inf           # inverse temperature on the losses (inf = follow the leader)
    gamma = 0.99           # loss memory per step (1 = no forgetting)
    needs_scores = True

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)
        self.names = list(self.experts)
        self.ex = []
        for n in self.names:
            e = make_policy(n, seed=self.seed)
            if not isinstance(e, PriorityCache):
                raise TypeError(f"expert {n!r} is not a PriorityCache")
            e.setup(n_units, self.capacity, stream, new_units, scores)
            self.ex.append(e)
        N = len(self.ex)
        self.loss = np.zeros(N)
        self.rng = np.random.default_rng(self.seed)
        T = len(stream)
        self._choices = np.full(T, -1, dtype=np.int16)
        self._weights = np.zeros((T, N), dtype=np.float32)
        self._expert_miss = np.zeros((T, N), dtype=np.float32)
        if not hasattr(self, "log"):
            self.log = []
        self.log.append({"experts": self.names, "choices": self._choices, "weights": self._weights,
                         "expert_miss": self._expert_miss})

    def weights(self):
        if np.isinf(self.eta):
            w = (self.loss == self.loss.min()).astype(np.float64)
        else:
            z = -self.eta * (self.loss - self.loss.min())
            w = np.exp(z)
        return w / w.sum()

    def access(self, t, sel, hit, new_unit, scores):
        self._w = self.weights()
        self._weights[t] = self._w
        self.choice = -1
        if self.mode == "approval":
            # how many tokens PriorityCache.access will evict (same arithmetic)
            incoming = int((~self.resident[sel]).sum())
            extra = int(new_unit >= 0 and not self.resident[new_unit] and not (sel == new_unit).any())
            self._n_evict = max(0, incoming + extra - (self.capacity - self.size))
        super().access(t, sel, hit, new_unit, scores)
        self._choices[t] = self.choice
        # run every expert's own cache on this step and score it
        for i, e in enumerate(self.ex):
            h = e.resident[sel]
            if new_unit >= 0 and not e.resident[new_unit]:
                h[sel == new_unit] = True          # generated on the GPU, not a miss
            m = (len(sel) - int(h.sum())) / max(len(sel), 1)
            self._expert_miss[t, i] = m
            e.access(t, sel, h, new_unit, scores)
            self.loss[i] = self.gamma * self.loss[i] + m

    def victim_priority(self, t, units):
        w = self._w
        if self.mode == "pick":
            if np.isinf(self.eta):
                ties = np.flatnonzero(w > 0)
                self.choice = int(ties[0]) if len(ties) == 1 else int(self.rng.choice(ties))
            else:
                self.choice = int(self.rng.choice(len(w), p=w))
            return self.ex[self.choice].victim_priority(t, units)
        n = len(units)
        score = np.zeros(n)
        votes = np.zeros(n)
        k = min(max(getattr(self, "_n_evict", 0), 1), n)
        for wi, e in zip(w, self.ex):
            if wi < 1e-6:
                continue
            order = np.argsort(e.victim_priority(t, units), kind="stable")
            r = np.empty(n)
            r[order] = np.arange(n) / n
            score += wi * r
            if self.mode == "approval":
                votes[order[:k]] += wi
        if self.mode == "approval":
            return -votes + 1e-3 * score   # most votes first; rank vote breaks ties
        return score

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        pass  # the experts update in their own access()


def variant(name, experts, mode="pick", eta=np.inf, gamma=0.99):
    cls = type("LeCarShadow_" + name.replace("-", "_"), (LeCarShadow,),
               dict(experts=tuple(experts), mode=mode, eta=eta, gamma=gamma))
    return register(name)(cls)


AR = ("ar-a50-d99-t100", "ar-a75-d99-t50", "ar-a75-d99-t20", "attention-recency")
AR_LRU = AR + ("lru-2", "lru-hisparse")

# Chosen on 6 layers (0, 6, ..., 30) of the three 100k traces at 2xK (dev set), gap closed:
#   best single expert (ar-a50-d99-t100) 17.3%; best expert per (trace, layer) in hindsight 18.7%
#   leader, AR pool:  gamma 0.9 18.6, 0.97 18.8, 0.99 18.7, 0.999 18.4; + lru-2/lru-hisparse 18.5
#   vote, AR pool:          eta 5 18.4, 20 18.7, 50 18.7, 200 18.7
#   vote, AR + LRU pool:    eta 5 18.8, 20 19.0, 50 18.8, 200 18.6
#   adding tier3-streaks / tier3-bonus experts: 18.5-19.1 (no gain)
variant("lecar-all-v3", AR, mode="pick", eta=np.inf, gamma=0.97)
variant("lecar-all-v3-vote", AR_LRU, mode="vote", eta=20.0, gamma=0.99)


# lecar-vote: the best policies of each family vote on which tokens to evict. Left out:
# policies worse than lru-hisparse alone (lfu, fifo, random, lru, lru-2-crp, lru-3-crp,
# attention-aware). Votes are weighted by each expert's recent misses in its own cache.
TOP = AR + ("LeCar", "arc-prio", "lru-2")
variant("lecar-vote", TOP, mode="approval", eta=20.0, gamma=0.99)
variant("lecar-vote-equal", TOP, mode="approval", eta=0.0)       # one expert, one vote
variant("lecar-vote-rank", TOP, mode="vote", eta=20.0, gamma=0.99)  # rank-sum vote

# Same, but one attention-recency (its best setting) next to the other families, plus
# s3-fifo (best policy without scores: 9.0% gap closed). Without s3-fifo (full run, 2xK):
# approval 17.935%, rank 17.908%.
TOP1 = ("ar-a50-d99-t100", "LeCar", "arc-prio", "lru-2", "s3-fifo")
variant("lecar-vote-1ar", TOP1, mode="approval", eta=20.0, gamma=0.99)
variant("lecar-vote-rank-1ar", TOP1, mode="vote", eta=20.0, gamma=0.99)

# lecar-vote with S3-FIFO (my_policies/s3_fifo.py) as one more expert.
TOP_S3 = TOP + ("s3-fifo",)
variant("lecar-vote-s3fifo", TOP_S3, mode="approval", eta=20.0, gamma=0.99)

# CASHS: one exact (default) version of each policy family votes. Bélády is left out: it is
# offline (reads the future), so as an expert it would leak the future into an online policy.
CASHS = ("attention-recency", "LeCar", "lru-hisparse", "lfu", "lru-2", "s3-fifo", "arc-prio")
variant("CASHS", CASHS, mode="approval", eta=20.0, gamma=0.99) # every expert votes for a set of tokens to evict from cache
variant("CASHS-rank", CASHS, mode="vote", eta=20.0, gamma=0.99) # every expert gives a full ranking of tokens to evict - evict token with lowest total ranking
