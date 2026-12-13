# CPU evaluation on Slurm / MIT Engaging


We used Engaging for parallel execution, but it is not required. Clone/upload the repository and traces to a shared filesystem on your cluster. Install `requirements.txt` in a cluster Python environment. The [Engaging config](../configs/engaging.json) records our partition, resource limits, module setup and Python path; edit it for another cluster.

From the repository root on the login node:

```bash
python scripts/evaluate.py submit --config configs/capacity.json --trace-root /path/to/traces --out /shared/results/capacity_run --cluster-config configs/engaging.json
```

Equivalently, use the shared runner:

```bash
bash scripts/run_all.sh --experiment capacity --trace-root /path/to/traces --out /shared/results/capacity_run --submit --cluster-config configs/engaging.json
```

Choose `k-sweep` or `tau` for the other experiment configs. `--submit` selects CPU
evaluation; the runner's `--engaging` flag is only for GPU trace collection.

This submits one array task per trace, with the configured concurrency limit, one CPU per task and all configured policies/ratios in each task. The setup field is trusted shell code; review cluster configs before running them. Paths and the repository must be accessible on compute nodes. Submission does not wait for completion or automatically launch aggregation. After all tasks finish:

```bash
python scripts/evaluate.py report --input /shared/results/capacity_run
```

Use `--resume` with `submit` to submit a new array whose already-completed tasks exit after validation. Ensure the earlier array has stopped first. A time limit is not a runtime estimate. Do not run the full local `run` command on a cluster login node.
