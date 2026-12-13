# Running the paper experiments (`scripts/run_all.sh`)

Run the main experiment workflow from the repository root with
`bash scripts/run_all.sh`, or use `bash scripts/run_all.sh --engaging` on MIT
Engaging. Set up the Python environment below and install Matplotlib for plotting
before running it. The script collects the 40 code traces and collects idx0 if
needed, benchmarks both CASHS variants and their component policies on the 100K
traces, then generates the idx0 access-time and metadata figure. On Engaging, it
waits for each Slurm collection job to finish before continuing.

For a shorter run, use `bash scripts/run_all.sh --idx-only`. This collects and
benchmarks only the three 100K traces idx0, idx2, and idx7, reusing any that are
already present. Combine it with `--engaging` to collect through Slurm.
If you already have the traces in `traces/`, add `--skip-collection` to go
straight to benchmarking and plotting:

```sh
bash scripts/run_all.sh --idx-only --skip-collection
```

## Policy capacity, K, and tau experiments


For the paper's cross-domain policy comparisons and hyperparameter sensitivity,
use the config-driven CPU evaluator. It works locally without a GPU or Engaging:

```bash
python -m pip install -r requirements.txt
python scripts/evaluate.py run --config configs/capacity.json --trace-root traces --out results/capacity_run --workers 1
```

On a system with Bash, the shared runner can select these experiments:

```bash
bash scripts/run_all.sh --experiment capacity --trace-root traces --out results/capacity_run
bash scripts/run_all.sh --experiment k-sweep --trace-root traces --out results/k_run
bash scripts/run_all.sh --experiment tau --trace-root traces --out results/tau_run
```

These commands use existing traces and generate reports after local execution.
Forward `--workers N`, `--resume`, or `--dry-run` as needed. For CPU Slurm jobs,
add `--submit --cluster-config configs/engaging.json`; generate the report after
all jobs finish with `python scripts/evaluate.py report --input OUTPUT_DIR`.
`--engaging` remains specific to GPU collection in the default workflow.
Paths are relative to the repository root; `PYTHON` can override `python3` in
experiment mode. The direct Python command above also works without Bash.

The [evaluation guide](PAPER_EVALUATION.md) describes the required trace layout,
configs for capacity, collected K=512/1024/2048/4096, and tau=50/100, and the CSV,
Markdown and plot outputs. Use `--dry-run` to validate inputs or `--resume` to
continue an interrupted run. [Slurm submission](SLURM_EVALUATION.md) is optional.
This complements the collection/CASHS workflow above and uses the same simulator.
The capacity and K configs compare the eight individual policies; CASHS remains
in the existing run-all workflow.

