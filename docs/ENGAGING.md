# Collecting traces on MIT Engaging

These are copy-paste commands for collecting 100k-context traces on the Engaging cluster. Commands run on Engaging unless marked **(Mac)**.

## 0. Copy the repo to Engaging (Mac)

Re-run this whenever you change code locally:

```bash
rsync -av --exclude .venv --exclude traces --exclude __pycache__ \
  /Users/csillafulop/MIT/Fall2026/6.5940/hisparse-sim/ csilla@orcd-login.mit.edu:~/hisparse-sim/
```

## 1. One-time setup (login node)

```bash
cd ~/hisparse-sim
module load miniforge/26.7.2-0
python --version                       # needs 3.10+
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt        # a few minutes; torch includes CUDA
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
```

Pre-download the model and dataset on the login node, so GPU time isn't spent downloading:

```bash
df -h ~                                # check available cache space
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B-Thinking-2507')"
python -c "from datasets import load_dataset; load_dataset('THUDM/LongBench-v2', split='train')"
mkdir -p logs traces results
```

## 2. Submit a trace collection job

Use the [trace collection guide](TRACE_COLLECTION.md) for the Engaging pilot,
Slurm submission, and historical batch arguments. The job collects trace
files. Replay them with `python scripts/bench.py` after collection.

## 4. Copy traces back (Mac)

```bash
rsync -av csilla@orcd-login.mit.edu:~/hisparse-sim/traces/ \
  /Users/csillafulop/MIT/Fall2026/6.5940/hisparse-sim/traces/
```

Then benchmark locally with `python scripts/bench.py` (see the README). Note that traces on Engaging made before the naming change still have `_noyarn` in their names; locally they were renamed without it. Only `_yarn` marks YaRN traces now.

## Troubleshooting

* **Stuck in `PD` for a long time:** check `squeue` and change the GPU request with `sbatch --gres` if needed.
* **`python: command not found`:** load the Python module and set `TRACE_PYTHON` to the virtual environment's Python.
