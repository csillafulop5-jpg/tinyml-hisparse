"""attention-recency (my_policies/attention_recency.py) with fixed hyperparameters, so several
settings can be benchmarked side by side and used as lecar experts. The defaults of
attention-recency itself (alpha 0.5, decay 0.99, tau 50) come from environment variables.

Settings from Sarah's sweep (results/attention_sweep_* on the attention-aware branch):
  ar-a50-d99-t100   best at 2xK
  ar-a75-d99-t50    best gap closed at 2xK among alpha 0.75
  ar-a75-d99-t100   best at 4xK
  ar-a75-d99-t20
"""

from hisim import POLICIES, register

AttentionRecency = POLICIES["attention-recency"]  # loaded first (files load in name order)


def _variant(name, alpha, decay, tau):
    class V(AttentionRecency):
        def reset(self, n_units, stream, new_units, scores):
            super().reset(n_units, stream, new_units, scores)
            self.alpha, self.decay, self.tau = alpha, decay, tau

    V.__name__ = V.__qualname__ = "AR_" + name.replace("-", "_")
    V.params = dict(alpha=alpha, decay=decay, tau=tau)
    return register(name)(V)


_variant("ar-a50-d99-t100", 0.5, 0.99, 100.0)
_variant("ar-a75-d99-t50", 0.75, 0.99, 50.0)
_variant("ar-a75-d99-t100", 0.75, 0.99, 100.0)
_variant("ar-a75-d99-t20", 0.75, 0.99, 20.0)

