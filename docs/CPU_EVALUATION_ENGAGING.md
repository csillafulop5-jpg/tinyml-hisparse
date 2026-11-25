# CPU evaluation on Engaging

Evaluation replays existing traces with NumPy; it needs no GPU or model download.
The CPU partition is `mit_normal`; see the official
[scheduler guide](https://orcd-docs.mit.edu/running-jobs/overview/).

## Copy code from local PowerShell

Use your own account and substitute your repository location on Engaging if needed.
The new evaluation scripts must be copied explicitly if they are not committed.
Do not copy the Windows virtual environment to Linux.

```powershell
ssh YOUR_USERNAME@orcd-login.mit.edu "mkdir -p ~/hisparse-sim"
scp -r hisim my_policies scripts YOUR_USERNAME@orcd-login.mit.edu:~/hisparse-sim/
ssh YOUR_USERNAME@orcd-login.mit.edu
```

## One-time setup on the login node

```bash
cd ~/hisparse-sim
module avail miniforge
module load miniforge/26.7.2-0
python -m venv .venv-eval
source .venv-eval/bin/activate
python -m pip install 'numpy>=1.26'
mkdir -p logs results
ls traces/*.npz
```

The module name above comes from this repository's existing Engaging setup. If
`module avail` lists a different version, load that and set `export EVAL_MODULE=...`
before submitting. The wrapper inherits this override. Use `EVAL_VENV=.venv` to
select an existing compatible Linux environment instead.

All seven trace files used by the experiments must be present in `traces/`.
If they already exist in a teammate's collection directory, point `--traces` at
those paths or copy them into the repository. Code transfer does not transfer traces.

## Submit the three experiments as four CPU jobs

Run these on the login node from the repository root. Use a fresh run directory;
the evaluator refuses to overwrite an existing output directory.

```bash
RUN=results/cpu_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN" logs

# Capacity sweep; also supplies K=2048 and the 100k context point.
sbatch scripts/engaging_evaluate.sbatch \
  --policies lru-2 attention-recency --ratios 1 1.5 2 3 4 \
  --out "$RUN/capacity"

sbatch scripts/engaging_evaluate.sbatch \
  --policies lru-2 attention-recency --topk 512 --ratios 1 2 4 \
  --out "$RUN/k512"

sbatch scripts/engaging_evaluate.sbatch \
  --policies lru-2 attention-recency --topk 1024 --ratios 1 2 4 \
  --out "$RUN/k1024"

sbatch scripts/engaging_evaluate.sbatch \
  --traces 'traces/*_k2048_16k_idx0.npz' 'traces/*_k2048_32k_idx0.npz' \
           'traces/*_k2048_64k_idx0.npz' 'traces/*_k2048_128k_idx0.npz' \
  --policies lru-2 attention-recency --ratios 2 --out "$RUN/context"

echo "Keep this run path for analysis: $RUN"
```

LRU-HiSparse and Bélády are always added. With the current seven files, this runs
148 full policy/trace/ratio combinations. No policy parameters are tuned. Unset
`ATTENTION_ALPHA`, `ATTENTION_DECAY`, and `RECENCY_TAU` if you previously set them
and want the defaults (0.5, 0.99, 50).

The wrapper requests one core, 16 GB RAM, and four hours per job. This is a
starting allocation for the existing 1,000-step traces, not a runtime guarantee.
More cores do not parallelize this evaluator. Submit independent jobs for parallel
work. Longer traces may need more RAM/time, for example:

```bash
sbatch --mem=64G --time=08:00:00 scripts/engaging_evaluate.sbatch \
  --traces '/path/to/long/*.npz' --policies lru-2 attention-recency \
  --ratios 2 --out results/long_cpu_run
```

## Monitor and retrieve results

```bash
squeue -u "$USER"
tail -f logs/hisparse-eval-JOBID.out
sacct -j JOBID --format=JobID,State,Elapsed,MaxRSS
# Only if you want to cancel:
# scancel JOBID
```

`sbatch` returns a job ID; a queued job is not yet running. Closing SSH does not
cancel submitted batch jobs. Ctrl-C exits `tail` without cancelling the job.

After all four jobs complete, activate the evaluation environment and run the
lightweight summary command on the login node (no model replay):

```bash
source .venv-eval/bin/activate
# If you reconnected, set RUN to the path printed during submission.
python scripts/summarize_focused.py \
  --capacity "$RUN/capacity" --k512 "$RUN/k512" --k1024 "$RUN/k1024" \
  --context "$RUN/context" --out "$RUN/summary"
```

This focused summary expects exactly the current three 100k examples and four
additional index-0 context traces, all with 1,000 steps and default attention
parameters. For different trace sets, use the evaluator's per-run reports instead.

From local PowerShell, copy back the chosen run folder (substitute its actual name):

```powershell
scp -r YOUR_USERNAME@orcd-login.mit.edu:~/hisparse-sim/results/cpu_TIMESTAMP ./results/
```

Open `summary/REPORT.md` or a run's `report.html`. Each run also contains CSVs,
raw per-step arrays, and a provenance manifest. Failed runs have no complete
report; inspect the log and rerun into a new output directory.
