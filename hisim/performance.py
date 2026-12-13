"""Per-step accounting of retained NumPy policy buffers and CPU access time."""

import csv
from pathlib import Path

import numpy as np

from .cache import Cache

MEMORY_FIELDS = ("residency_bytes", "priority_bytes", "expert_weight_bytes", "other_bytes")
FIELDS = ("trace", "policy", "capacity", "topk", "step", "access_ns", *MEMORY_FIELDS)

_CATEGORIES = {
    **dict.fromkeys(("resident", "slots", "slot_of", "_protected"), 0),
    **dict.fromkeys(("prio", "queue", "order", "ghost_order", "credit", "hist",
                     "count", "where", "last", "importance", "last_update", "last_access"), 1),
    **dict.fromkeys(("loss", "logw", "_w"), 2),
}
_DIAGNOSTICS = {"log", "_choices", "_weights", "_expert_miss"}


def metadata_bytes(cache, input_buffers=()):
    """Count unique backing arrays, including those owned by nested expert caches."""
    totals = [0] * len(MEMORY_FIELDS)
    seen = set(input_buffers)

    def visit(value, category):
        if isinstance(value, np.ndarray):
            while isinstance(value.base, np.ndarray):
                value = value.base
        identity = id(value)
        if identity in seen:
            return
        seen.add(identity)
        if isinstance(value, np.ndarray):
            totals[category] += value.nbytes
        elif isinstance(value, Cache):
            for name, item in vars(value).items():
                if name not in _DIAGNOSTICS:
                    visit(item, _CATEGORIES.get(name, 3))
        elif isinstance(value, dict):
            for item in value.values():
                visit(item, category)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item, category)

    visit(cache, 3)
    return totals


def input_buffer_ids(stream, new_units, scores):
    """Exclude borrowed trace data, even when a policy stores views of it."""
    ids = set()
    for array in (*stream, new_units, *(scores or ())):
        while isinstance(array.base, np.ndarray):
            array = array.base
        ids.add(id(array))
    return ids


def performance_rows(result, trace, topk):
    """Convert a profiled simulation to CSV rows (one per decode step)."""
    for step, metrics in enumerate(result.performance):
        yield (str(trace), result.policy, result.capacity, topk, step, *metrics.tolist())


def write_performance(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        writer.writerows(rows)
