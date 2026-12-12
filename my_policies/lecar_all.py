"""LeCaR over every policy we have ("lecar-all").

Same framework as LeCar (my_policies/lecar.py), generalised from 2 experts (LRU, LFU) to N:

  * Each online registered policy (LeCar included, Bélády excluded) runs as an "expert". All
    experts see every step (``update`` with the real ``sel`` / ``hit``), so each keeps its
    own priorities for the tokens in the one real cache. Policies that use attention
    scores (attention-aware, attention-recency) are experts only in lecar-all-v2, the one
    variant with ``needs_scores = True``.
  * At each step that has to evict, one expert is drawn with probability w_j and picks the
    whole batch of victims with its own ``victim_priority``.
  * Each expert has an eviction history: the tokens it evicted, at most ``capacity`` of
    them, oldest dropped first. When a missed token is in expert j's history, j made a
    mistake: regret r = d^(steps since the eviction), and w_j *= exp(-learning_rate * r).
    With 2 experts this is LeCar's rule ("boost the other one by exp(lambda * r)"), since
    only the ratio of the weights matters after normalising.
  * The weights are kept as log-weights; the regrets of a step are summed, as in LeCar.

How each expert is told about evictions it didn't choose:
  * Most experts (lru, lfu, fifo, lru-k, ...) don't track evictions at all.
  * ``arc-prio`` (ARC) tracks which list each resident token is in, so it is told about every real
    eviction (whoever chose it); otherwise its T1/T2 sizes drift from the real cache.
  * ``LeCar`` learns from its own evictions only: it is told about a batch only when it
    picked it (its LRU/LFU coin was flipped for that batch). Its per-step learning
    (``_learn``, normally run in its ``access``) is called here before each step.
An expert that overrides ``access`` and isn't handled above raises an error, so a new
policy can't be silently mis-driven.

Two changes to the learning, each a switch (see the variants at the bottom):
  * ``mean_regret``: divide a step's regret by the number of tokens selected at that step,
    so one step moves a log-weight by at most ``learning_rate``. Summing (as LeCar does)
    over hundreds of misses sends nearly all the weight to one expert every step.
  * ``blame_all``: at each eviction, every expert also ranks the candidates and names the
    tokens it would have evicted (as many as were actually evicted). Each expert's history
    holds its own would-evict tokens, whether or not the real cache evicted them, and any
    later selection of one of them (a miss if it was really evicted, a hit if it wasn't)
    blames that expert with d^age. Without this, only the drawn expert can be blamed, so
    idle experts look good just for being idle and the experts take turns.
    (A first version blamed only tokens the real cache had evicted. That favoured experts
    that disagree with the others, such as fifo and random, because their would-evict
    tokens were rarely really evicted, so they were rarely blamed.)

LeCar must be one of the experts (an error is raised if my_policies/lecar.py isn't loaded).

Diagnostics: after a run, ``self.log`` holds one entry per (layer, group) cache with the
expert chosen at each step (-1 = no eviction) and the weights after each step.
"""

import numpy as np

from hisim import POLICIES, PriorityCache, make_policy, register

# experts that are told about every real eviction / only about the ones they chose
NOTIFY_OWN_ONLY = {"LeCar"}
# experts whose access() does extra work before the step; called here instead
PRE_STEP = {"LeCar": lambda e, t, sel, hit: e._learn(t, sel[~hit])}


@register("lecar-all")
class LeCarAll(PriorityCache):
    learning_rate = 0.45
    log_discount_base = np.log(0.005)
    # The 10 online policies that existed when lecar-all was written. Fixed, so adding a
    # policy file doesn't change lecar-all's results. None = every online registered policy.
    experts = ("LeCar", "arc-prio", "fifo", "lfu", "lru", "lru-2", "lru-2-crp", "lru-3-crp",
               "lru-hisparse", "random")
    mean_regret = False
    blame_all = False
    required = ("LeCar",)
    # Starting weights: {expert name: weight}; experts not listed start at prior_rest.
    # None = uniform. Weights only change by multiplication, so an expert that starts at
    # exactly 0 is never picked.
    prior = None
    prior_rest = 0.0

    def expert_names(self):
        if self.experts is not None:
            return list(self.experts)
        # attention-score experts only when this policy gets scores (needs_scores = True)
        return sorted(n for n, cls in POLICIES.items()
                      if not cls.offline and not issubclass(cls, LeCarAll)
                      and (self.needs_scores or not cls.needs_scores))

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)
        self.names = self.expert_names()
        missing = [n for n in self.required if n not in self.names]
        if missing:
            raise KeyError(f"lecar-all needs the expert(s) {missing}; is my_policies/lecar.py loaded?")
        self.ex = []
        for n in self.names:
            e = make_policy(n, seed=self.seed)
            if not isinstance(e, PriorityCache):
                raise TypeError(f"expert {n!r} is not a PriorityCache")
            if type(e).access is not PriorityCache.access and n not in PRE_STEP:
                raise TypeError(f"expert {n!r} overrides access(); add it to PRE_STEP")
            e.setup(n_units, self.capacity, stream, new_units, scores)
            self.ex.append(e)
        N = len(self.ex)
        self.rng = np.random.default_rng(self.seed)
        if self.prior is None:
            self.logw = np.zeros(N)
        else:
            unknown = set(self.prior) - set(self.names)
            if unknown:
                raise KeyError(f"prior names unknown experts {sorted(unknown)}")
            w0 = np.array([self.prior.get(n, self.prior_rest) for n in self.names], dtype=np.float64)
            with np.errstate(divide="ignore"):
                self.logw = np.log(w0 / w0.sum())
            self.logw -= self.logw.max()
        self.evicted_at = np.full((N, n_units), -1, dtype=np.int32)
        self.hist = [np.empty(0, dtype=np.int64) for _ in range(N)]
        self.log_discount = self.log_discount_base / max(1, self.capacity)
        self.choice = -1
        T = len(stream)
        self._choices = np.full(T, -1, dtype=np.int16)
        self._weights = np.zeros((T, N), dtype=np.float32)
        if not hasattr(self, "log"):
            self.log = []
        self.log.append({"experts": self.names, "choices": self._choices, "weights": self._weights})

    def weights(self):
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    # ------------------------------------------------------------ before the step
    def access(self, t, sel, hit, new_unit, scores):
        # Selected tokens that are in an expert's history blame that expert. Without
        # blame_all the histories hold only really evicted tokens, so these are all misses.
        ev = self.evicted_at[:, sel]             # [N, len(sel)]
        mask = ev >= 0
        if mask.any():
            regret = np.where(mask, np.exp(self.log_discount * (t - ev)), 0.0).sum(1)
            if self.mean_regret:
                regret /= len(sel)
            self.logw -= self.learning_rate * regret
            self.logw -= self.logw.max()         # keep the numbers bounded
            self.evicted_at[:, sel] = -1
        for n, e in zip(self.names, self.ex):
            if n in PRE_STEP:
                PRE_STEP[n](e, t, sel, hit)
        self.choice = -1
        super().access(t, sel, hit, new_unit, scores)
        self._choices[t] = self.choice
        self._weights[t] = self.weights()

    # ------------------------------------------------------------ eviction
    def victim_priority(self, t, units):
        self.choice = int(self.rng.choice(len(self.ex), p=self.weights()))
        if not self.blame_all:
            return self.ex[self.choice].victim_priority(t, units)
        # every expert ranks the candidates (LeCar flips its own coin here, as it would if
        # it were drawn; it is only told about the batch if it was)
        self._cand = units
        self._prios = [e.victim_priority(t, units) for e in self.ex]
        return self._prios[self.choice]

    def _record(self, j, t, units):
        """Add tokens (really or would-be) evicted at step t to expert j's history, dropping
        entries cleared by a selection and old copies of the same tokens."""
        h = self.hist[j]
        h = h[(self.evicted_at[j, h] >= 0) & ~np.isin(h, units)]
        self.evicted_at[j, units] = t
        h = np.concatenate((h, units))
        overflow = len(h) - self.capacity
        if overflow > 0:
            self.evicted_at[j, h[:overflow]] = -1
            h = h[overflow:]
        self.hist[j] = h

    def evicted(self, t, units):
        j = self.choice
        if not self.blame_all:
            self._record(j, t, units)
        else:
            n, cand = len(units), self._cand
            for i, pr in enumerate(self._prios):
                if i == j:
                    would = units
                elif n < len(cand):
                    would = cand[np.argpartition(pr, n - 1)[:n]]
                else:
                    would = units
                self._record(i, t, would)
            self._cand = self._prios = None
        for i, (n, e) in enumerate(zip(self.names, self.ex)):
            if i == j or n not in NOTIFY_OWN_ONLY:
                e.evicted(t, units)

    # ------------------------------------------------------------ after the step
    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        for e in self.ex:
            e.update(t, sel, hit, new_unit, new_inserted, scores)


@register("lecar-all-mean")
class LeCarAllMean(LeCarAll):
    mean_regret = True


@register("lecar-all-blame")
class LeCarAllBlame(LeCarAll):
    blame_all = True


@register("lecar-all-v2-noattn")
class LeCarAllV2NoAttn(LeCarAll):
    """Both changes: per-step mean regret and would-evict histories for every expert.
    The mean regret is ~2048x smaller than the summed one, so the learning rate is larger
    (best of 2, 10, 50, 200, 1000 on 6 layers of the idx0 trace at 2xK).
    Experts: the policies that don't use attention scores. (This was lecar-all-v2 before
    the attention experts were added.)"""
    learning_rate = 10.0
    mean_regret = True
    blame_all = True


@register("lecar-all-v2")
class LeCarAllV2(LeCarAllV2NoAttn):
    """lecar-all-v2-noattn plus the attention-score policies (attention-aware,
    attention-recency) as experts. Needs a trace recorded with --record-scores."""
    experts = tuple(sorted(LeCarAll.experts + ("attention-aware", "attention-recency")))  # same order as before (affects the draws)
    needs_scores = True


class _V2FromAttentionRecency(LeCarAllV2):
    """lecar-all-v2 that starts with all the weight on attention-recency (weight 1) and
    prior_rest on every other expert (before normalising)."""
    prior = {"attention-recency": 1.0}


@register("lecar-all-v2-ar")
class LeCarAllV2AR(_V2FromAttentionRecency):
    """Other experts start at exactly 0 and can never be picked: same as attention-recency."""
    prior_rest = 0.0


@register("lecar-all-v2-ar-1e-2")
class LeCarAllV2AR_1em2(_V2FromAttentionRecency):
    prior_rest = 1e-2


@register("lecar-all-v2-ar-1e-4")
class LeCarAllV2AR_1em4(_V2FromAttentionRecency):
    prior_rest = 1e-4


@register("lecar-all-v2-ar-1e-8")
class LeCarAllV2AR_1em8(_V2FromAttentionRecency):
    prior_rest = 1e-8
