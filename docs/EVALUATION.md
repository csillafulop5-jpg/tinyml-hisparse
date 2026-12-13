# Common evaluation and analysis pipeline

This is an additive workflow. The existing benchmark, simulator, policies, and
collection scripts are unchanged. Run commands from the repository root using
the existing Python environment; only NumPy is needed for evaluation/reporting.

## Run the existing traces

```bash
python scripts/evaluate.py --out results/evaluation_existing
```

By default this selects the three 100k-context K=2048 traces, evaluates every
registered policy at 1x/2x/4x K, and includes LRU-HiSparse and Bélády. It uses every
decode step, with no truncation or warmup removal. New policy modules in
`my_policies/` are automatically discovered using the existing benchmark loader.
The output directory must not already exist, preventing accidental overwrites.
Evaluation is sequential to limit memory usage with larger traces.

Choose a subset of policies or load teammates' additional files:

```bash
python scripts/evaluate.py --policies attention-aware attention-recency --out results/evaluation_attention
python scripts/evaluate.py --policy-file path/to/custom.py --policies custom-name --out results/evaluation_custom
```

For new traces, select an explicit glob or list; every supplied pattern must match:

```bash
python scripts/evaluate.py --traces "traces/new_collection/*.npz" --out results/evaluation_new
python scripts/evaluate.py --traces "traces/*_k2048_*.npz" --out results/evaluation_all_lengths
```

Optional flags: `--ratios 1 2 4`, `--topk 1024` (cannot exceed collected K),
`--seed 0`, `--window 100`, `--prefix 128`, `--recent 2048`.
Ratios change simulated capacity; topk truncates score-ordered selections on
the recorded trajectory, not the generating model. Keep ratio 2 for headline
heatmaps. Policy environment variables should be fixed before launching.

## Outputs and reuse

- `manifest.json`: arguments, software versions, source hashes, commit, trace
  metadata/paths/size/mtime, policy list, and attention/recency environment overrides.
  Trace contents are not hashed. Source hashes detect changes but do not archive
  code; retain the corresponding checkout and custom policy configuration.
- Raw `.npz` results: miss/count arrays for each trace, policy and ratio. Filenames
  encode trace ID, policy index in the manifest, and ratio.
- `metrics.csv`: full-trace and window metrics for each layer.
- `access.csv`: per-layer access diagnostics, computed once per trace.
- `paired.csv`: full-trace/window comparisons against matching baselines.
- `summary.csv`: equal-trace averages, per-domain results, ranges and win counts.
- `layers.csv`: per-layer policy gains joined to access diagnostics.
- `report.html`: standalone report with tables, layer heatmaps, stability plots,
  and expandable decoding-window tables. Open directly in a browser.

Regenerate analysis without replaying policies:

```bash
python scripts/analyze_evaluation.py results/evaluation_existing
```

Evaluation saves intermediate CSVs but marks a run complete only when all
simulations finish. Analysis refuses incomplete runs. There is no automatic resume;
after a failed run, use a new output directory. Analysis overwrites only derived
reports within its specified run directory.

## Interpretation

Rates and gap closed are fractions; improvement is in percentage points:
`100 * (LRU - policy)`. Positive means better. Gap closed uses the ratio of
cohort-mean differences, not an average of per-trace ratios, and is blank if the
LRU–Bélády gap is zero. Wins/ties count traces. No independence assumption or
confidence interval is made for layers/steps. Repeated seeds or repeated source
documents are still separate traces: select a balanced evaluation set yourself.

Comparison groups separate model, selector, requested context length (actual
prompt length if unavailable), decode steps, K, layer/group count, unit size,
sparse generation, and YaRN settings. They do not automatically separate dataset
revisions or every generation setting: inspect the manifest and explicitly select
compatible traces. Domain is taken from trace metadata. There is no automatic
tuning or train/test split; freeze parameters before running held-out prompts.

Caches persist across reporting windows. Window indices are zero-based with an
exclusive stop; `start=-1` denotes the full trace. Full-trace rates include cold
start. Partial final windows are included in miss-rate tables.

Diagnostics:

- Adjacent overlap: fraction of current selections present in the previous step,
  averaged over nonempty steps/groups, excluding step zero.
- Observed reuse gap: steps since the previous access, pooled over repeat accesses.
  First observations and future returns beyond the trace are excluded (censored).
- Working set: distinct selected units within complete nonoverlapping windows;
  partial final windows are excluded to preserve comparability.
- Prefix/recent fractions: shares of selected units in the first `prefix` tokens
  or last `recent` positions including the current generated token. These regions
  can overlap; page traces use page start positions.

These describe associations, not causal explanations. Bélády is optimized over
the whole replay, so per-window/layer comparisons should not be interpreted as
independently optimized bounds. Miss rates do not measure wall-clock inference
speed or generation quality.

## Checks

```bash
python -m pytest -q tests/test_evaluation_pipeline.py
```

Tests cover known overlap/reuse patterns, cache persistence across windows,
paired averaging, cohort separation, zero-gap handling, and incomplete runs.
