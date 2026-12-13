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

Pre-download the model and dataset on the login node (about 4 GB), so GPU time isn't spent downloading:

```bash
df -h ~                                # check there is room for ~4 GB
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B')"
python -c "from datasets import load_dataset; load_dataset('THUDM/LongBench-v2', split='train')"
mkdir -p logs traces results
```

## 2. Quick GPU test (~5 min, optional but recommended)

```bash
salloc -p mit_normal_gpu --gres=gpu:l40s:1 -t 00:30:00 --mem=32G --cpus-per-task=4
```

Wait for "Granted job allocation", then:

```bash
cd ~/hisparse-sim
module load miniforge/26.7.2-0
source .venv/bin/activate
nvidia-smi                             # should show an NVIDIA L40S
python -m pytest -q                    # expect: 14 passed
python scripts/collect_traces.py --model Qwen/Qwen3-1.7B --longbench-v2 --target-len 16384 \
    --steps 50 --method oracle --k 2048 --out traces/test.npz    # expect device=cuda ... wrote traces/test.npz
exit                                   # release the GPU
```

## 3. Submit the 100k trace job

```bash
cd ~/hisparse-sim
sbatch scripts/engaging_collect.sbatch                 # LongBench-v2 example 0, Qwen3-1.7B
squeue -u $USER                                        # PD = waiting, R = running
tail -f logs/hisparse-trace-*.out                      # Ctrl-C stops watching, not the job
```

The job writes `traces/qwen3-1.7b_oracle_k2048_100k_idx0.npz` and ends by printing the miss-rate table. Results are also appended to `results/engaging.csv`.

More prompts or a bigger model:

```bash
IDX=1 sbatch --export=ALL scripts/engaging_collect.sbatch
IDX=0 MODEL=Qwen/Qwen3-4B sbatch --export=ALL scripts/engaging_collect.sbatch    # pre-download it first
LEN=32000 sbatch --export=ALL scripts/engaging_collect.sbatch                    # other context length (YaRN only if > 39k)
LEN=32000 YARN=on sbatch --export=ALL scripts/engaging_collect.sbatch            # force YaRN on (or YARN=off)
```

Other useful commands:

```bash
scancel <jobid>                        # cancel a job
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS    # what happened to a finished job
```

## 3b. Experiment grid (Qwen3-4B-Thinking-2507, native 256k context, no YaRN)

Download the model once on the login node (about 8 GB):

```bash
cd ~/hisparse-sim && module load miniforge/26.7.2-0 && source .venv/bin/activate
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B-Thinking-2507')"
```

Submit (one Slurm job per trace, each about 10–30 min on an L40S):

```bash
bash scripts/engaging_sweep.sh main      # E1: 100k, LongBench-v2 examples 0, 2, 7          (3 jobs)
bash scripts/engaging_sweep.sh length    # E2: example 0 at 16k / 32k / 64k / 128k           (4 jobs)
bash scripts/engaging_sweep.sh yarn      # E3: old Qwen3-1.7B at 32k with YaRN forced on    (1 job)
```

| Exp | Question | Look at |
|---|---|---|
| E1 | Do the paper's numbers hold on an open, natively long-context model? How much do they vary across prompts (translation / gov. multi-doc QA / code repo)? | "removes" columns vs the paper's 55% / 73%; spread across the 3 prompts |
| E2 | How does locality change with context length, without YaRN confounding it? | Smooth trend 16k → 128k, or flat? |
| E3 | Was the old 1.7B jump at 64k caused by YaRN? | 32k + YaRN near ~28% (YaRN) or near ~16% (length) at LRU 2× |

When the jobs finish:

```bash
python scripts/summarize.py results/engaging.csv
```

This prints one row per trace next to the paper's numbers. "LRU removes" and "Bel removes" are the fraction of the 1×K misses each policy eliminates at 2×K. That normalization is the fairest comparison across models; absolute miss rates depend on the model's attention.

## Collect the LongBench 100k cohorts

From the checkout root, use the Python environment set up above. The batch
runner uses Qwen3-4B-Thinking-2507 with native RoPE, oracle Top-K, recorded
scores, and 1,000 decode steps by default.

| Preset | Prompts | Collection K | Traces |
| --- | --- | --- | --- |
| `longbench-40` | First 40 per domain for ICL, code, and multi-document QA | 2048 | 120 |
| `longbench-30` | First 30 per domain for ICL and code | 512, 1024, 4096 | 180 |

The [frozen prompt order](longbench_100k_order.tsv) supplies the dataset row
indices and stable IDs. The K=2048 preset matches the three saved archives.
The K sweep follows the recorded 30-per-domain recipe. Its original trace
files need to be checked against the manifest.

Preview the exact rows and output names without a GPU:

```bash
python scripts/collect_batch.py longbench-40 --dry-run
python scripts/collect_batch.py longbench-30 --dry-run
```

Run a small pilot on Engaging with one prompt and 10 decode steps:

```bash
mkdir -p logs
TRACE_PYTHON="$PWD/.venv/bin/python" sbatch --partition=mit_normal_gpu \
  --gres=gpu:l40s:1 --time=01:00:00 --output=logs/%x-%j.out \
  scripts/collect_traces.sbatch longbench-30 --domains code --count 1 \
  --k 4096 --steps 10 --out-dir traces/pilot
```

For a full Engaging run, use the same submission with your chosen preset and
omit the pilot overrides. Adjust the wall time to the number of traces.
Use `--domains`, `--count`, `--offset`, and `--k` to split long runs into
nonoverlapping submissions. Count and offset are applied separately per
domain. Completed outputs are skipped on reruns. The job log prints the Git
commit and every planned trace. Load your site's Python module before
submitting if your virtual environment depends on it.

On a machine with a GPU outside Slurm, call the runner directly:

```bash
python scripts/collect_batch.py longbench-30 --domains code --count 1 \
  --k 4096 --steps 10 --out-dir traces/pilot
```

To prepare a new 100k cohort, run
`python scripts/prepare_longbench_manifest.py --out new_order.tsv` and pass
`--manifest new_order.tsv` to the batch runner. The generator tokenizes each
candidate with the collector's prompt formatting and retains prompts that
reach at least 90,000 tokens after preparation. Use
`--prior-order docs/longbench_100k_order.tsv` to keep the published rows first
within each domain when preparing an expanded manifest.

## 4. Copy traces back (Mac)

```bash
rsync -av csilla@orcd-login.mit.edu:~/hisparse-sim/traces/ \
  /Users/csillafulop/MIT/Fall2026/6.5940/hisparse-sim/traces/
```

Then benchmark locally with `python scripts/bench.py` (see the README). Note that traces on Engaging made before the naming change still have `_noyarn` in their names; locally they were renamed without it. Only `_yarn` marks YaRN traces now.

## Troubleshooting

* **Stuck in `PD` for a long time:** in `scripts/engaging_collect.sbatch`, change `--gres=gpu:l40s:1` to `gpu:h200:1` or `gpu:h100:1`. Or switch the partition to `mit_preemptable` and add the line `#SBATCH --requeue`.
* **CUDA out of memory during prefill:** in the sbatch file, change `--prefill-chunk 4096` to `2048`.
* **`python: command not found`:** you forgot `module load miniforge/26.7.2-0`.
