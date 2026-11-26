
"""Attention-only cache replacement with exponential decay."""

import os

import numpy as np

from hisim import PriorityCache, register


@register("attention-aware")
class AttentionAware(PriorityCache):
    """
    Exponentially decayed attention-aware cache replacement.

    For each selected token i at step t:

        A_i(t) = decay^(t - t_i) * A_i(t_i) + s_hat_i(t)

    where:
        t_i        = last attention update step
        s_hat_i(t) = rank-normalized attention score in (0, 1]

    Unselected tokens receive no new attention contribution.

    Eviction priority:
        P_i(t) = decay^(t - t_i) * A_i(t_i)

    Evict the eligible token with the LOWEST priority.

    Hyperparameter:
        ATTENTION_DECAY (default 0.99)
    """

    needs_scores = True

    def reset(self, n_units, stream, new_units, scores):
        super().reset(n_units, stream, new_units, scores)

        self.decay = float(os.getenv("ATTENTION_DECAY", "0.99"))

        if not 0 <= self.decay <= 1:
            raise ValueError("ATTENTION_DECAY must be in [0, 1]")

        self.importance = np.zeros(n_units, dtype=np.float64)
        self.last_update = np.zeros(n_units, dtype=np.int64)

    def update(self, t, sel, hit, new_unit, new_inserted, scores):
        sel = np.asarray(sel, dtype=np.int64)

        if len(sel):
            scores = np.asarray(scores, dtype=np.float64)

            # Rank-normalize attention scores.
            # Highest score gets weight 1; lowest gets 1/K.
            order = np.argsort(-scores)
            weights = np.empty(len(sel), dtype=np.float64)
            weights[order] = (
                (len(sel) - np.arange(len(sel))) / len(sel)
            )

            # Lazily decay previous importance.
            elapsed = t - self.last_update[sel]
            self.importance[sel] *= self.decay ** elapsed

            # Add current attention contribution.
            self.importance[sel] += weights
            self.last_update[sel] = t

        # Initialize newly generated tokens.
        # Do not overwrite attention if the new token
        # was also selected at this step.
        if new_inserted and new_unit >= 0:
            if new_unit not in sel:
                self.importance[new_unit] = 1.0
                self.last_update[new_unit] = t

    def victim_priority(self, t, units):
        units = np.asarray(units, dtype=np.int64)

        # Compute importance decayed to current step.
        elapsed = t - self.last_update[units]

        return self.importance[units] * (self.decay ** elapsed)
