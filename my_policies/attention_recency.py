
"""Cache replacement combining attention importance and recency."""

import os

import numpy as np

from hisim import PriorityCache, register


@register("attention-recency")
class AttentionRecency(PriorityCache):
    """
    Attention + recency cache replacement.

    For each selected token i at step t:

        A_i(t) = decay^(t - t_i) * A_i(t_i)
                 + (1 - decay) * s_hat_i(t)

    where s_hat_i(t) is rank-normalized attention in (0, 1].

    For all tokens, recency is:

        R_i(t) = exp(-(t - last_access_i) / tau)

    Combined eviction priority:

        P_i(t) = alpha * A_i(t) + (1 - alpha) * R_i(t)

    Evict the eligible token with the LOWEST priority.

    Hyperparameters:
        ATTENTION_DECAY (default 0.99)
        ATTENTION_ALPHA (default 0.5)
        RECENCY_TAU    (default 50)
    """

    needs_scores = True

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)

        # Tunable hyperparameters.
        self.decay = float(os.getenv("ATTENTION_DECAY", "0.99"))
        self.alpha = float(os.getenv("ATTENTION_ALPHA", "0.5"))
        self.tau = float(os.getenv("RECENCY_TAU", "50"))

        if not 0 <= self.decay <= 1:
            raise ValueError("ATTENTION_DECAY must be in [0, 1]")

        if not 0 <= self.alpha <= 1:
            raise ValueError("ATTENTION_ALPHA must be in [0, 1]")

        if self.tau <= 0:
            raise ValueError("RECENCY_TAU must be positive")

        # Per-token attention importance.
        self.importance = np.zeros(n_units, dtype=np.float64)

        # Last time attention importance was updated.
        self.last_update = np.zeros(n_units, dtype=np.int64)

        # Last time token was selected or inserted.
        self.last_access = np.zeros(n_units, dtype=np.int64)

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        sel = np.asarray(sel, dtype=np.int64)

        if len(sel):
            scores = np.asarray(scores, dtype=np.float64)

            # Rank-normalize attention scores to (0, 1].
            order = np.argsort(-scores)

            weights = np.empty(len(sel), dtype=np.float64)
            weights[order] = (
                (len(sel) - np.arange(len(sel))) / len(sel)
            )

            # Lazily decay historical attention.
            elapsed = t - self.last_update[sel]
            self.importance[sel] *= self.decay ** elapsed

            # Add current normalized attention contribution.
            self.importance[sel] += (
                (1 - self.decay) * weights
            )

            # Record attention update and access time.
            self.last_update[sel] = t
            self.last_access[sel] = t

        # Initialize newly generated tokens.
        if new_inserted and new_unit >= 0:
            if new_unit not in sel:
                self.importance[new_unit] = 0.0
                self.last_update[new_unit] = t

            # A newly generated token is maximally recent.
            self.last_access[new_unit] = t

    def victim_priority(self, t, units):
        units = np.asarray(units, dtype=np.int64)

        # Attention importance decayed to current time.
        attention_age = t - self.last_update[units]
        attention = (
            self.importance[units]
            * (self.decay ** attention_age)
        )

        # Normalized exponential recency.
        recency_age = t - self.last_access[units]
        recency = np.exp(-recency_age / self.tau)

        # Combined priority: lower means evict sooner.
        return (
            self.alpha * attention
            + (1 - self.alpha) * recency
        )


@register("attention-recency-tau100")
class AttentionRecencyTau100(AttentionRecency):
    """Explicit sweep configuration: alpha=0.5, decay=0.99, tau=100.

    Separate name preserves the identity of existing attention-recency results.
    These parameters are fixed, independent of valid environment overrides.
    """

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)
        self.alpha = 0.5
        self.decay = 0.99
        self.tau = 100.0


@register("attention-recency-tau50")
class AttentionRecencyTau50(AttentionRecencyTau100):
    """Fixed comparison configuration: alpha=0.5, decay=0.99, tau=50."""

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)
        self.tau = 50.0
