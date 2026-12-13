# hisparse-sim

CPU-based trace replay for comparing KV-cache replacement policies in Top-K sparse attention. Developed for MIT 6.5940. Evaluation needs recorded traces, not a GPU or access to MIT Engaging.

At each decoding step, a selector requests K context tokens. The simulator counts requests missing from a simulated GPU cache. Currently selected tokens are protected from eviction; the newly generated token is inserted for free. Each layer has its own cache. Policies choose which other resident tokens to evict.

## Start here

Create a Python environment (Python 3.10 or newer):

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux/macOS, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then:

```bash
python -m pip install -r requirements-eval.txt
python scripts/evaluate.py demo --out results/demo
```

The demo generates a small synthetic trace, runs three policies with the existing simulator, and writes `results/demo/evaluation/REPORT.md`, CSV averages, and PNG/PDF plots. **Demo numbers are not paper results.** Use a new output directory when repeating the demo.

## One evaluation interface

Run commands from the repository root. Existing commands without a subcommand remain supported.

| Command | Purpose |
|---|---|
| `run` | Execute CPU simulations on the current computer, then produce a report. |
| `submit` | Submit the same tasks to a Slurm cluster. Optional; not needed for local use. |
| `report` | Validate a completed run and regenerate its summary and figures. |
| `demo` | Check installation with a small synthetic example. |

### Run a capacity comparison

```bash
python scripts/evaluate.py run --config configs/capacity.json --trace-root traces --out results/capacity_run --dry-run
python scripts/evaluate.py run --config configs/capacity.json --trace-root traces --out results/capacity_run --workers 1
```

The dry run checks counts, collected K, step counts, and score availability without loading full selection arrays or running simulations. The default is one worker. Each additional worker loads another trace and increases CPU and memory use.

The [capacity config](configs/capacity.json) evaluates eight policies at cache capacities of 1, 1.5, 2, 3 and 4 times K, using 40 traces per domain at K=2048. Attention-Recency explicitly uses alpha=0.5, decay=0.99, tau=50. Named tau50/tau100 variants retain their fixed parameters. Numerical-library threads are limited to one per task.

To select fewer policies or different ratios, copy and edit the JSON config. The supported keys are illustrated by the supplied configs; unknown fields are rejected. `policy_parameters` currently supports only `attention-recency`. Other policies retain their implementation defaults, recorded through source hashes and the evaluation seed. Baselines must be explicitly included in the config to obtain improvement and gap-closed columns.

`expected_k` validates the K recorded in the trace; it does not truncate selections. `expected_steps` validates the trace length; the evaluator uses every step.

### Resume a local run

```bash
python scripts/evaluate.py run --config configs/capacity.json --trace-root traces --out results/capacity_run --workers 1 --resume
```

Resume requires the same resolved config, trace paths/size/modification time, and Python source hashes. Completed tasks are checked and skipped; unfinished tasks use fresh attempt directories. Do not run two launchers against the same output directory concurrently. A damaged completion marker or missing completed metrics produces an error rather than silently reporting success.

### K sweep

```bash
python scripts/evaluate.py run --config configs/k-sweep.json --trace-root traces --out results/k_sweep --workers 1
```

This config covers collected K=512, 1024 and 4096 traces, 30 per domain/K. K=2048 is covered by the separate capacity config (40 prompts per domain). The generic report summarizes each domain/K separately; it does not silently combine the 40-prompt cohort with the matched 30-prompt paper comparison.

### Reports and saved results

```bash
python scripts/evaluate.py report --input results/capacity_run
```

A run contains `experiment.json` (resolved settings, task inventory and source hashes), per-task logs and metrics, `averages.csv`, `REPORT.md`, and domain/K miss-rate plots. Reporting requires complete coverage of all planned policies, ratios and layers. It reads outputs without requiring the original trace files. Partial reports are deliberately unsupported.

Miss rate averages per-step misses/requests within layers, then layers within prompts, then prompts within a domain/K group. Improvement is LRU-HiSparse minus policy miss rate, in percentage points. Gap closed is `100 * (LRU - policy) / (LRU - Belady)` using domain means; it is undefined when the denominator is zero. A negative value means worse than LRU.

Previously audited paper summaries are committed:

- [Original K=2048 policy comparison](results/integrated_capacity/REPORT.md)
- [Matched-prompt K comparison](results/k_capacity_summary/REPORT.md)
- [Tau parameter comparison](results/tau_comparison/REPORT.md)

These reports retain their historical aggregation and figures. The new interface reuses the same simulator and policies; its generic report does not yet replace every paper-specific plotting script. To redraw the two enlarged gap figures from committed CSVs:

```bash
python scripts/plot_integrated_gap.py
python scripts/plot_cross_gap.py
```

Those commands redraw saved measurements; they do not rerun experiments.

## Trace inputs

**Traces are not included in Git, and a public download URL is not yet documented.** The demo and committed result figures work without them. Full experiment execution requires obtaining the trace archives from the project authors; public hosting and checksums remain a release prerequisite.

Expected layout under `--trace-root`:

```text
traces/
  longbench-100k-k2048-1000steps-code/code/*.npz
  longbench-100k-k2048-1000steps-icl/icl/*.npz
  longbench-100k-k2048-1000steps-multidoc/multidoc/*.npz
  code-k512/traces/*.npz
  code-k1024/traces/*.npz
  code-k4096/traces/*.npz
  ... same three K folders for icl and multidoc
```

Paths are configurable. Relative trace roots are resolved from the current working directory. Counts/K/steps are validated, but these configs do not yet enforce an exact prompt-ID whitelist or file checksums. Use the original archives for paper comparisons.

Each compressed NPZ contains `selected` token IDs, optional `scores`, and JSON `meta`. The primary study uses Qwen3-4B-Thinking-2507, oracle Top-K, target 100k context, 1000 decoding steps and 36 layers. These are dense-generation traces recording sparse selections: cache replay does not establish model quality or end-to-end GPU speedup. Historical YaRN traces in `traces_old` should not be mixed into these comparisons.

## Optional Slurm / MIT Engaging

We used Engaging for parallel execution, but it is not required. Clone/upload the repository and traces to a shared filesystem on your cluster. Install `requirements-eval.txt` in a cluster Python environment. The [Engaging config](configs/engaging.json) records our partition, resource limits, module setup and Python path; edit it for another cluster.

From the repository root on the login node:

```bash
python scripts/evaluate.py submit --config configs/capacity.json --trace-root /path/to/traces --out /shared/results/capacity_run --cluster-config configs/engaging.json
```

This submits one array task per trace, with the configured concurrency limit, one CPU per task and all configured policies/ratios in each task. The setup field is trusted shell code; review cluster configs before running them. Paths and the repository must be accessible on compute nodes. Submission does not wait for completion or automatically launch aggregation. After all tasks finish:

```bash
python scripts/evaluate.py report --input /shared/results/capacity_run
```

Use `--resume` with `submit` to submit a new array whose already-completed tasks exit after validation. Ensure the earlier array has stopped first. A time limit is not a runtime estimate. Do not run the full local `run` command on a cluster login node.

## Development and collection

- [Policy development](docs/POLICY_DEVELOPMENT.md): policy interface and online-information restrictions.
- [Imported policies](docs/IMPORTED_POLICIES.md): ARC, S3-FIFO and LeCaR provenance.
- [Trace collection on Engaging](docs/ENGAGING.md): GPU collection workflow. Collection dependencies are in `requirements.txt`; CPU evaluation dependencies are separate.
- [Historical evaluation details](docs/EVALUATION.md): older commands remain available. One-off collection/submission scripts and non-paper analyses are retained for provenance.

Run tests with `python -m pip install pytest` followed by `python -m pytest -q`. No full-trace simulations are required for tests.
