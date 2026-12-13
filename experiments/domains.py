"""The domain (code / icl / multidoc) of a trace file.

Traces sorted into domain folders (TRACE_ROOT/icl/...) use the folder name. Traces in one flat
folder (traces/, as scripts/collect_batch.py writes them) are looked up by their LongBench-v2
index in longbench_100k_order.tsv.
"""

import csv
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHORT = {"Code Repository Understanding": "code", "Long In-context Learning": "icl",
         "Multi-Document QA": "multidoc"}


@lru_cache(maxsize=1)
def _manifest():
    with open(ROOT / "longbench_100k_order.tsv", encoding="utf-8-sig", newline="") as f:
        return {row["index"]: SHORT.get(row["domain"], row["domain"]) for row in csv.DictReader(f, delimiter="\t")}


def domain_of(path):
    path = Path(path)
    if path.parent.name in SHORT.values():
        return path.parent.name
    m = re.search(r"_idx(\d+)\.npz$", path.name)
    if m and m[1] in _manifest():
        return _manifest()[m[1]]
    return path.parent.name


def find_trace(trace_root, domain, name):
    """TRACE_ROOT/<domain>/<name> if it exists, else TRACE_ROOT/<name>."""
    p = Path(trace_root) / domain / name
    return p if p.exists() else Path(trace_root) / name
