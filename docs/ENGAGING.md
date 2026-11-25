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
bash scripts/engaging_sweep.sh steps     # E4: E1's 3 prompts with 5,000 decode steps        (3 jobs)
STEPS=2500 bash scripts/engaging_sweep.sh steps   # E4 with another step count
```

| Exp | Question | Look at |
|---|---|---|
| E1 | Do the paper's numbers hold on an open, natively long-context model? How much do they vary across prompts (translation / gov. multi-doc QA / code repo)? | "removes" columns vs the paper's 55% / 73%; spread across the 3 prompts |
| E2 | How does locality change with context length, without YaRN confounding it? | Smooth trend 16k → 128k, or flat? |
| E3 | Was the old 1.7B jump at 64k caused by YaRN? | 32k + YaRN near ~28% (YaRN) or near ~16% (length) at LRU 2× |
| E4 | Do the policy rankings hold over a longer generation, with less cold-start effect? | `python scripts/bench.py --suite long`; compare with the 1,000-step numbers |

E4 traces are named `..._100k_s5000_idx0.npz`. At 100k, decoding takes ~0.16 s per step and the files take ~0.43 MB per
step (5,000 steps: ~13 min of decoding, ~2.2 GB per trace), so check `df -h ~` first. `bench.py --suite small` and
`--suite all` skip `_s<STEPS>` traces, so they never mix with the 1,000-step averages; use `--suite long` for them.

When the jobs finish:

```bash
python scripts/summarize.py results/engaging.csv
```

This prints one row per trace next to the paper's numbers. "LRU removes" and "Bel removes" are the fraction of the 1×K misses each policy eliminates at 2×K. That normalization is the fairest comparison across models; absolute miss rates depend on the model's attention.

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
