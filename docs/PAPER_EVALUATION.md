# hisparse-sim

CPU-based evaluation of KV-cache replacement policies for Top-K sparse attention, developed for MIT 6.5940. Replay recorded token selections to compare cache miss rates without running the language model. No GPU or MIT Engaging account is required for evaluation.

Each layer has an independent cache. Selected tokens are protected during the current step; policies choose which other tokens to evict. Cache capacity is expressed as a multiple of the selection budget K. The baselines are LRU-HiSparse and offline Belady.

## Install

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then:

```bash
python -m pip install -r requirements.txt
```

The shared requirements file also installs dependencies for GPU trace collection.
CPU evaluation itself only needs NumPy and Matplotlib; no GPU is required.

## Prepare traces

Traces are stored separately from Git. **A public download link is not yet documented**; obtain the original archives from the project authors. Expected layout under your trace root:

```text
traces/
  longbench-100k-k2048-1000steps-code/code/*.npz
  longbench-100k-k2048-1000steps-icl/icl/*.npz
  longbench-100k-k2048-1000steps-multidoc/multidoc/*.npz
  code-k512/traces/*.npz
  code-k1024/traces/*.npz
  code-k2048/traces/*.npz
  code-k4096/traces/*.npz
  ... same K folders for icl and multidoc
```

Each NPZ contains `selected` token IDs of shape `[steps, layers, groups, K]`, optional `scores` of the same shape (required by attention policies), and JSON `meta`. Our main traces use Qwen3-4B-Thinking-2507, target 100k context, 1000 decoding steps, 36 layers and oracle selections recorded during dense generation. Replay measures cache behavior, not generation quality or GPU speedup.

## Run experiments

The supplied configs describe experimental settings used in our paper. The interface uses the current shared simulator and policy implementations. Saved reports retain the original run provenance; the integrated simulator is checked against regression tests rather than claimed to be a new full-trace rerun.

| Configuration | Experiment |
|---|---|
| [capacity.json](../configs/capacity.json) | Eight policies; K=2048; 40 prompts per domain; capacities 1, 1.5, 2, 3 and 4 times K. Attention-Recency uses tau=50. |
| [k-sweep.json](../configs/k-sweep.json) | Collected K=512, 1024, 2048 and 4096; 30 matched prompts per domain/K; the same policies and capacities. |
| [tau-sensitivity.json](../configs/tau-sensitivity.json) | Hyperparameter sensitivity on the original K=2048 cohort: tau=50 versus tau=100, with alpha=0.5 and attention decay=0.99 fixed. |

Run locally, automatically generating a report afterward:

```bash
python scripts/evaluate.py run --config configs/capacity.json --trace-root traces --out results/capacity_run --workers 1
```

Replace the config path to select another experiment. Copy and edit a config to change policies, trace groups or cache ratios. `expected_k` checks the collected K; it does not truncate traces. All decoding steps are evaluated.

Add `--dry-run` to validate inputs without running simulations. Add `--resume` to continue an interrupted run with the same config, inputs and code. Completed tasks are checked and skipped. Start with one worker; more workers use more memory and CPU. Use a fresh output folder for a different experiment.

**Matched K-sweep inputs:** populate each domain/K folder with the same 30 prompt IDs across all four K values. In particular, use the matched 30-prompt subset of the original 40 K=2048 traces. The capacity config still uses all 40 original traces per domain. You can change a group's `pattern` to point to an existing folder instead of renaming or copying files. Renaming a folder does not change the collected K.

**Current paper-reproduction limits:** exact prompt-ID filtering and combined paper plotting are still to be consolidated. Counts/K/steps are checked, but prompt identities and archive checksums are not yet enforced. Use the original cohorts, not arbitrary replacement traces.

## Outputs

```text
results/capacity_run/
  experiment.json       # settings, trace inventory and source hashes
  task_0000/            # per-trace attempts, logs, metrics and completion marker
  ...
  averages.csv          # domain/K/policy/capacity means
  REPORT.md             # tables and figures
  miss_rate_0.png        # domain/K plots, also saved as PDF
  ...
```

Regenerate reports from completed outputs without rerunning simulations:

```bash
python scripts/evaluate.py report --input results/capacity_run
```

Reporting requires all planned tasks to be complete. Miss rates average steps, layers and prompts; gap closed is `100 * (LRU - policy) / (LRU - Belady)` using domain means. It is undefined when the baseline gap is zero. Tau-only runs report miss rates without baseline-relative metrics.

Saved paper results: [capacity comparison](../results/integrated_capacity/REPORT.md), [matched K comparison](../results/k_capacity_summary/REPORT.md), and [tau sensitivity](../results/tau_comparison/REPORT.md). These retain the original paper-specific aggregation and figures; the generic interface currently produces domain/K miss-rate plots.

## Further documentation

- [Slurm and MIT Engaging execution](SLURM_EVALUATION.md): optional cluster submission using the same experiment configs.
- [Interface reference](EXPERIMENT_INTERFACE.md): resume rules, parameters and existing figure-generation commands.
- [Policy development](../README.md#write-a-policy) and [imported policy provenance](IMPORTED_POLICIES.md).
- [GPU trace collection](ENGAGING.md): needed only to collect new traces.

Tests: install `pytest`, then run `python -m pytest -q`. Historical scripts and exploratory analyses remain on this branch for provenance; the commands above are the supported starting point.
