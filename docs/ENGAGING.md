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

## Ordered LongBench-v2 batches

From the project checkout on Engaging, finish the virtual environment setup above
and cache Qwen3-4B-Thinking-2507 and the LongBench-v2 training split. The checkout
includes the shared `longbench_100k_order.tsv`, the full three-domain index
list, and the `long` shortlist. Teammates can use the checked-in order directly.
To build a different order, use a CPU allocation. A 32 GB allocation worked
for dataset preparation.

```bash
module load miniforge/26.7.2-0
source .venv/bin/activate
mkdir -p logs traces results
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-4B-Thinking-2507")'
python scripts/list_longbench_indices.py > longbench_indices.tsv
python scripts/inventory_longbench.py
python scripts/order_longbench_prompts.py --seed 0 --out longbench_100k_custom_order.tsv
```

Run the inventory where the existing traces are stored if those traces should
come first in the order. The inventory applies the collector's 90,000-token
minimum for the 100k target. The ordering script puts completed prompts first,
then shuffles the remaining eligible prompts per domain. **Use the same order
file for all teammates' assignments.** Generating a new order with a different
set of completed traces can change which rows an offset selects. To use a
custom order, set `MANIFEST` to its path before invoking the sweep or `sbatch`.

From the project root, preview the assignment and then submit it:

```bash
MANIFEST=longbench_100k_order.tsv bash scripts/engaging_sweep.sh longbench 5 code --offset=20 --dry-run
sbatch --gres=gpu:l40s:1 --cpus-per-task=4 --mem=64G --time=06:00:00 \
  scripts/engaging_collect.sbatch longbench 5 code --offset=20
```

The example selects code prompts at positions 21–25. Domain aliases are
`icl`, `code`, and `multidoc`. The count and offset apply separately to each
domain listed. Give teammates disjoint position ranges for the same collection
settings. Each submission uses one GPU and runs its prompts sequentially.
Matching completed files in that checkout's `traces/` are skipped. The log is
`logs/hisparse-trace-<JOB_ID>.out`. The default configuration is a 100k prompt
target, K=2048, and 1,000 decode steps with native RoPE.

For several K or generation-length settings in one job, edit `GRID_K` and
`GRID_STEPS` in the batch script, then replace `longbench` with
`longbench-grid` after the script filename. The wall-time limit applies to the
entire batch. Benchmark saved traces on CPU to vary cache capacity.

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
