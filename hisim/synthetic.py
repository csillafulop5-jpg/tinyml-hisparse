"""Synthetic Top-K traces with tunable temporal locality.

Useful for unit tests and for developing policies before real traces exist. Real
traces (scripts/collect_traces.py) should be used for any reported number.
"""

from __future__ import annotations

import numpy as np

from .trace import Trace


def make_synthetic_trace(steps=200, layers=4, k=256, prompt_len=8192, keep=0.8,
                         hot_frac=0.05, sink=4, recent=32, seed=0) -> Trace:
    """Each step keeps ~``keep`` of the previous selection (temporal locality) and
    refills the rest from a skewed distribution over the prompt with a persistent hot
    set, plus attention sinks and the most recent tokens."""
    rng = np.random.default_rng(seed)
    sel = np.full((steps, layers, 1, k), -1, dtype=np.int32)
    for l in range(layers):
        hot = rng.choice(prompt_len, size=max(1, int(hot_frac * prompt_len)), replace=False)
        prev = np.array([], dtype=np.int64)
        for t in range(steps):
            ctx = prompt_len + t + 1
            fixed = np.unique(np.concatenate([np.arange(sink), np.arange(ctx - recent, ctx)]))
            kept = prev[rng.random(len(prev)) < keep] if len(prev) else prev
            cur = np.unique(np.concatenate([fixed, kept]))
            while len(cur) < k:
                n = k - len(cur)
                from_hot = rng.choice(hot, size=n)
                from_any = rng.integers(0, ctx, size=n)
                pick = np.where(rng.random(n) < 0.6, from_hot, from_any)
                cur = np.unique(np.concatenate([cur, pick]))
            cur = cur[:k] if len(cur) > k else cur
            sel[t, l, 0, : len(cur)] = cur
            prev = cur
    return Trace(sel, prompt_len=prompt_len, unit_size=1,
                 meta={"model": "synthetic", "method": "synthetic", "seed": seed})
