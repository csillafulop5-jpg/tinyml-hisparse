#!/usr/bin/env python
"""Write a synthetic trace (for testing the simulator without running a model)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hisim.synthetic import make_synthetic_trace  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--steps", type=int, default=500)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--k", type=int, default=2048)
ap.add_argument("--prompt-len", type=int, default=32768)
ap.add_argument("--keep", type=float, default=0.8, help="fraction of last step's selection kept")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
tr = make_synthetic_trace(a.steps, a.layers, a.k, a.prompt_len, keep=a.keep, seed=a.seed)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
tr.save(a.out)
print("wrote", a.out, tr.summary())
