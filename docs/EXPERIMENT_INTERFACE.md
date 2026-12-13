# Evaluation interface reference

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

The [capacity config](../configs/capacity.json) evaluates eight policies at cache capacities of 1, 1.5, 2, 3 and 4 times K, using 40 traces per domain at K=2048. Attention-Recency explicitly uses alpha=0.5, decay=0.99, tau=50. Named tau50/tau100 variants retain their fixed parameters. Numerical-library threads are limited to one per task.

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

This config covers collected K=512, 1024, 2048 and 4096 traces, 30 per domain/K, using folders such as `code-k2048/traces/*.npz`. File names can remain unchanged. Alternatively, edit each group's `pattern` to use your existing directories. The evaluator checks K from the stored array shape, not the folder name.

For the paper comparison, use the same 30 prompt IDs within each domain across all four K values. The original K=2048 collection has 40 prompts per domain; select the matched 30 before running this config. The interface checks counts but does not yet enforce matching prompt IDs. The separate capacity config retains all 40 prompts. Generic reports summarize each domain/K separately.

### Tau hyperparameter sensitivity

```bash
python scripts/evaluate.py run --config configs/tau-sensitivity.json --trace-root traces --out results/tau_sensitivity --workers 1
```

The [tau config](../configs/tau-sensitivity.json) compares tau=50 and tau=100 on the original K=2048 cohort (40 prompts per domain), at all five cache ratios. Both named policies fix alpha=0.5 and attention decay=0.99. This isolates the recency time constant; it does not rerun the earlier alpha/decay sweep or the other collected K values. Since this config includes only the two tau variants, its report contains miss rates, without LRU-relative improvement or gap closed.

Use the same config with `submit` for cluster execution; see the [Slurm guide](SLURM_EVALUATION.md).

### Reports and saved results

```bash
python scripts/evaluate.py report --input results/capacity_run
```

A run contains `experiment.json` (resolved settings, task inventory and source hashes), per-task logs and metrics, `averages.csv`, `REPORT.md`, and domain/K miss-rate plots. Reporting requires complete coverage of all planned policies, ratios and layers. It reads outputs without requiring the original trace files. Partial reports are deliberately unsupported.

Miss rate averages per-step misses/requests within layers, then layers within prompts, then prompts within a domain/K group. Improvement is LRU-HiSparse minus policy miss rate, in percentage points. Gap closed is `100 * (LRU - policy) / (LRU - Belady)` using domain means; it is undefined when the denominator is zero. A negative value means worse than LRU.

Previously audited paper summaries are committed:

- [Original K=2048 policy comparison](../results/integrated_capacity/REPORT.md)
- [Matched-prompt K comparison](../results/k_capacity_summary/REPORT.md)
- [Tau parameter comparison](../results/tau_comparison/REPORT.md)

These reports retain their historical aggregation and figures. The new interface reuses the same simulator and policies; its generic report does not yet replace every paper-specific plotting script. To redraw the two enlarged gap figures from committed CSVs:

```bash
python scripts/plot_integrated_gap.py
python scripts/plot_cross_gap.py
```

Those commands redraw saved measurements; they do not rerun experiments.
