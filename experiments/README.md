# Additional experiments

Everything here uses the repo's `hisim/` and `my_policies/`, so the numbers match `scripts/bench.py`.
The traces are not in git (see `docs/TRACE_COLLECTION.md`); the scripts expect them in folders named
by domain (`code/`, `icl/`, `multidoc/`), 40 traces each.

| Folder | Paper section | What it does |
|---|---|---|
| `cashs/` | CASHS results, *Effect of Context Length* | CASHS / CASHS-rank and the individual policies per trace, CASHS expert weights, the per-context-length tables and plots |
| `decode_steps/` | *Performance Over Decode Steps* | per-(step, layer) miss rates and working set sizes, the decode-step and working-set plots |
| `long_decode/` | *Performance Over Decode Steps* (why 1,000 steps) | the generated text of a 5,000-step trace, with where the model wanted to stop; the plots come from `scripts/per_step.py` |

`bash scripts/run_all.sh` runs everything and writes the paper figures to `results/figures/`
(Phases 4-6: `example_ws10_2xK.png`, `miss_vs_ws10_2xK_side.png`, `weights_CASHS-rank_2xK.png`,
`context_2xK.png`). Traces can be in one flat folder (as `scripts/collect_batch.py` writes them) or
in domain folders; `domains.py` looks the domain up in `longbench_100k_order.tsv`.

The per-trace scripts are CPU-only and were run as Slurm arrays on MIT Engaging (`job.sbatch` in each
folder, one task per trace); they also run locally (`--jobs N`). Plotting needs matplotlib.

Related scripts in `scripts/`:
* `per_step.py`: miss rate and working set over the decode steps of the long (`_s5000_`) traces
  (`python scripts/per_step.py traces/*_s5000_*.npz` writes the per-step and working-set plots).
* `shared_misses.py`: which avoidable misses every policy shares (per-step oracle over the experts).
* `collect_traces.py` records, for every decode step, the probability that the model would have
  ended its response (`eos_prob`, `eos_top1_steps`) and the step where thinking ends
  (`think_end_step`), and writes the generated text next to the trace as `.txt`.
