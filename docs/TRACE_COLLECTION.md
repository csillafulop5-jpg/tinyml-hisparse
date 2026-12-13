# Trace collection

## 1. Overview

Collect batches of LongBench-v2 traces with `scripts/collect_batch.py`. By
default it selects dataset row indices in the order listed in
[`longbench_100k_order.tsv`](../longbench_100k_order.tsv), the prompt manifest
used for the paper. To collect a different set of prompts, build a manifest
as described in [Section 4](#4-preparing-a-new-prompt-manifest).

Run from the repository root with the dependencies in `requirements.txt`
installed. This example collects 40 code prompts at K=2048:

```bash
python scripts/collect_batch.py --domains code --count 40 --k 2048
```

Count is **per domain**. With no `--domains` argument, the same count collects
40 prompts from each of the three default domains, for 120 traces total.

On MIT Engaging, follow the [environment setup](ENGAGING.md), then submit the
same collection arguments through Slurm:

```bash
mkdir -p logs
TRACE_PYTHON="$PWD/.venv/bin/python" sbatch --partition=mit_normal_gpu \
  --gres=gpu:l40s:1 --output=logs/%x-%j.out \
  scripts/collect_traces.sbatch --domains code --count 40 --k 2048
```

Append `--dry-run` to the Python command to preview the selected indices and
exact output paths without requesting a GPU or writing traces. For a Slurm
pilot, use `--count 1 --steps 10`. For longer collections, adjust the wall
time or split the work by domain, count, offset, or K. Reruns skip nonempty
files at the planned output paths.

## 2. Paper trace parameters

Both collections targeted 100,000 input tokens, used 1,000 decode steps, and
started at offset 0. Pass the arguments below to the Python runner or after
the Slurm script filename.

| Collection | Arguments | Planned traces |
| --- | --- | ---: |
| K=2048 archives | `--domains icl code multidoc --count 40 --k 2048` | 120 |
| K sweep | `--domains icl code --count 30 --k 512 1024 4096` | 180 |

The three local K=2048 archives match the first 40 rows per domain in the
manifest. The K sweep uses the reported settings and the historical
selector's default offset. Its original archives still need to be checked
against the manifest.

## 3. Collection parameters

| Argument | Default | Meaning |
| --- | --- | --- |
| `--domains` | `icl code multidoc` | Long in-context learning, code repository understanding, and multi-document QA. |
| `--count` | `1` | Number of prompts to collect per domain. |
| `--offset` | `0` | Number of prompts to skip at the start of each domain. |
| `--k` | `2048` | Top-K values to collect. Each value produces a separate trace for every prompt. |
| `--steps` | `1000` | Number of decode steps per trace. |
| `--target-len` | `100000` | Target input length in tokens before decoding. |
| `--manifest` | [`longbench_100k_order.tsv`](../longbench_100k_order.tsv) | TSV with dataset row indices, stable IDs, domains, and ranks. |
| `--out-dir` | `traces/`, or `traces/pilot/` for fewer than 1,000 steps | Output directory. Non-default step counts appear in filenames as `_steps<STEPS>`. |
| `--dry-run` | Off | Preview prompt indices and output paths without starting collection. |

## 4. Preparing a new prompt manifest

```bash
python scripts/prepare_longbench_manifest.py --out new_order.tsv
python scripts/collect_batch.py --manifest new_order.tsv --dry-run
```

The preparation script formats and tokenizes LongBench-v2 prompts from the
three supported domains using the same prompt preparation as collection.
It targets 100,000 input tokens, keeps prompts that reach at least 90,000
after preparation, and assigns a seeded rank within each domain. It writes
a TSV containing the row index, stable ID, domain, and rank. It does not
generate traces or require a GPU.

| Argument | Meaning |
| --- | --- |
| `--out` | Required path for the new TSV. It must not already exist. |
| `--seed` | Seed for ordering prompts within each domain. Defaults to `0`. |
| `--prior-order` | Optional existing TSV. Its still-eligible prompts keep their relative order at the front of each domain. |

The 100k target, 90% eligibility cutoff, and three domains are fixed in this
preparation script. To recheck eligibility while preserving the paper order,
use `--prior-order longbench_100k_order.tsv` and write to a separate TSV.
Without that option, the script generates a fresh seeded order.
