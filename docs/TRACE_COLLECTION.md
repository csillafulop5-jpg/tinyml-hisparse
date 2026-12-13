# LongBench-v2 trace collection

Run these commands from the repository root in an environment with the
dependencies in `requirements.txt`. Collection needs a GPU. A dry run only
reads the manifest and prints the planned outputs.

```bash
python scripts/collect_batch.py --dry-run
python scripts/collect_batch.py
```

By default this collects three traces, one prompt from each domain.

| Argument | Default | Meaning |
| --- | --- | --- |
| `--index` | Unset | Collect one dataset row instead of selecting by domain, count, and offset. |
| `--domains` | `icl code multidoc` | Domains to include: long in-context learning, code repository understanding, and multi-document QA. |
| `--count` | `1` | Number of prompts to collect per domain. |
| `--offset` | `0` | Number of prompts to skip at the start of each domain. |
| `--k` | `2048` | Top-K values to collect. Each value produces a separate trace for every prompt. |
| `--steps` | `1000` | Number of decode steps per trace. |
| `--target-len` | `100000` | Target input length in tokens before decoding. |
| `--manifest` | `docs/longbench_100k_order.tsv` | Ordered prompt rows with stable dataset IDs. |
| `--out-dir` | `traces/`, or `traces/pilot/` for fewer than 1,000 steps | Override the output directory. Non-default step counts appear in filenames as `_steps<STEPS>`. |
| `--dry-run` | Off | Print prompt IDs and output paths without starting collection. |

Completed output files are skipped on reruns. Count and offset apply
independently to every selected domain. To collect a specific dataset row,
use `python scripts/collect_batch.py --index 0`. Rows listed in the manifest
also have their stable IDs checked during collection.

## Previous collections

Pass these arguments to `python scripts/collect_batch.py` or after
`scripts/collect_traces.sbatch` in an `sbatch` submission.

| Collection | Arguments |
| --- | --- |
| K=2048 archives | `--domains icl code multidoc --count 40 --k 2048` |
| K sweep | `--domains icl code --count 30 --k 512 1024 4096` |

Both rows use 1,000 decode steps and the default offset. All three local
K=2048 archives match the first 40 rows per domain in the previous branch's
ordered manifest. The K sweep arguments reflect the reported run settings
and the old selector's default offset. The original sweep archives still
need to be checked against the manifest.

## Engaging pilot

Activate the environment as described in the [Engaging setup guide](ENGAGING.md).
This pilot runs one prompt at K=4096 for 10 decode steps.

```bash
mkdir -p logs
TRACE_PYTHON="$PWD/.venv/bin/python" sbatch --partition=mit_normal_gpu \
  --gres=gpu:l40s:1 --time=01:00:00 --output=logs/%x-%j.out \
  scripts/collect_traces.sbatch --domains code --k 4096 --steps 10
```

The wrapper passes arguments to the Python runner and logs the source commit.
For longer collections, adjust the wall time or split the work by domain,
offset, and K.

## Prepare a new prompt order

```bash
python scripts/prepare_longbench_manifest.py --out new_order.tsv
```

The generator keeps prompts whose prepared input reaches at least 90,000
tokens. Pass `--prior-order docs/longbench_100k_order.tsv` to retain the
published rows first within each domain. To collect from the new order, pass
`--manifest new_order.tsv` to the batch runner.
