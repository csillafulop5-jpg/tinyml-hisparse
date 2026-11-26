# Engaging batch updates v1

Once the [project environment](../docs/ENGAGING.md#1-one-time-setup-login-node) is ready and
Qwen3-4B-Thinking-2507 and LongBench-v2 are cached, run these from the repo root
on Engaging. The checkout already includes the shared `longbench_100k_order.tsv`.

```bash
mkdir -p logs
sbatch --gres=gpu:l40s:1 --time=06:00:00 scripts/engaging_collect.sbatch longbench 2 code --offset=20
```

This submits one GPU job for code prompts **21–22**. Use `icl` for in-context
learning, `code` for code-repository QA, or `multidoc` for multi-document QA.
The count applies to each domain you list. Omit `--offset` to start at the
first prompt. The defaults are a 100k context target, K=2048, and 1,000 decode
steps. Matching completed traces are skipped.

To vary K or generation length, edit `GRID_K` and `GRID_STEPS` near the top of
`scripts/engaging_collect.sbatch` and use `longbench-grid` in the same command.
The job runs every K and step-count combination sequentially, so the time
limit covers the entire batch. Check `squeue --me` for status,
`logs/hisparse-trace-<JOB_ID>.out` for progress, and `traces/` for finished files.
