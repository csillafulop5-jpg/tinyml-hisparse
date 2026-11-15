"""Trace format for Top-K sparse-attention selections.

A trace records, for every decode step ``t``, layer ``l`` and selection group ``h``,
which KV *units* were selected. A unit is a single token (``unit_size == 1``,
like DSA / oracle token-level Top-K) or a page of ``unit_size`` tokens (Quest).

``h`` is the "selection group". With ``--share-across-heads`` (the default, which
mirrors DSA where one indexer selection is shared by all heads of a layer) there is
one group per layer (H == 1). Otherwise there is one group per KV head.

Layout::

    selected : int32   [T, L, H, K]   unit ids, -1 padded (early steps may select < K)
    scores   : float32 [T, L, H, K]   optional selection scores, same order as `selected`
    meta     : dict                   prompt_len, unit_size, model, method, ...

The query token at decode step ``t`` sits at absolute position ``prompt_len + t``,
so the unit that is being *written* at step t is ``(prompt_len + t) // unit_size``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Trace:
    selected: np.ndarray
    prompt_len: int
    unit_size: int = 1
    scores: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.selected.ndim == 3:  # [T, L, K] -> [T, L, 1, K]
            self.selected = self.selected[:, :, None, :]
            if self.scores is not None and self.scores.ndim == 3:
                self.scores = self.scores[:, :, None, :]
        assert self.selected.ndim == 4, "selected must be [T, L, H, K]"
        self.selected = self.selected.astype(np.int32, copy=False)

    # ---- shape helpers -------------------------------------------------
    @property
    def num_steps(self) -> int:
        return self.selected.shape[0]

    @property
    def num_layers(self) -> int:
        return self.selected.shape[1]

    @property
    def num_groups(self) -> int:
        return self.selected.shape[2]

    @property
    def k(self) -> int:
        """Top-K budget in units (the trailing dimension)."""
        return self.selected.shape[3]

    @property
    def num_units(self) -> int:
        """Upper bound on unit ids that can appear in this trace."""
        return (self.prompt_len + self.num_steps) // self.unit_size + 1

    def new_unit(self, t: int) -> int:
        """Unit that receives the KV of the token generated/processed at step t."""
        return (self.prompt_len + t) // self.unit_size

    @property
    def first_generated_unit(self) -> int:
        return self.prompt_len // self.unit_size

    # ---- I/O -----------------------------------------------------------
    def save(self, path: str | Path) -> None:
        meta = dict(self.meta, prompt_len=int(self.prompt_len), unit_size=int(self.unit_size))
        arrays = {"selected": self.selected, "meta": np.array(json.dumps(meta))}
        if self.scores is not None:
            # float32: attention probs near the Top-K cutoff are ~1e-6, below fp16's normal range
            arrays["scores"] = self.scores.astype(np.float32)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path, with_scores: bool = True) -> "Trace":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        scores = z["scores"] if (with_scores and "scores" in z.files) else None
        return cls(
            selected=z["selected"],
            prompt_len=meta["prompt_len"],
            unit_size=meta.get("unit_size", 1),
            scores=scores,
            meta=meta,
        )

    def slice_steps(self, start: int = 0, stop: int | None = None) -> "Trace":
        """Keep decode steps [start, stop). The query positions shift accordingly."""
        stop = self.num_steps if stop is None else min(stop, self.num_steps)
        sc = None if self.scores is None else self.scores[start:stop]
        return Trace(self.selected[start:stop], self.prompt_len + start, self.unit_size, sc, dict(self.meta))

    def summary(self) -> str:
        m = self.meta
        return (
            f"Trace(model={m.get('model', '?')}, method={m.get('method', '?')}, "
            f"steps={self.num_steps}, layers={self.num_layers}, groups/layer={self.num_groups}, "
            f"K={self.k} units, unit_size={self.unit_size}, prompt_len={self.prompt_len})"
        )
