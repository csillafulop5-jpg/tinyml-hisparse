# Trace collection

## 1. Overview

From the repository root, collect 40 traces for code domain at K=2048 using the paper's
[prompt manifest](../longbench_100k_order.tsv):

```bash
python scripts/collect_batch.py --domains code --count 40 --k 2048
```

An equivalent command to submit as a slurm job on MIT [Engaging](ENGAGING.md) can be run as follows (after activating the python environment):

```bash
sbatch --partition=mit_normal_gpu --gres=gpu:l40s:1 \
  scripts/collect_traces.sbatch --domains code --count 40 --k 2048
```

Add `--dry-run` to the Python command to preview indices and output paths.
See [Section 4](#4-preparing-a-new-prompt-manifest) to use your own prompts.

By default, collection skips a trace if a nonempty file with the expected
filename already exists in the output directory. The skip check uses the
filename and file size. It does not inspect the file contents.

### Collect one trace by index

Use `collect_traces.py` with a LongBench-v2 dataset row index. This reads
the row directly from the dataset without using the prompt manifest.

```bash
python scripts/collect_traces.py --index 260
```

This uses K=2048, a 100,000-token target, and 1,000 decode steps. You can pass
`--out` to specify an output path.

## 2. Paper trace parameters

Pass the arguments below to the Python runner or after the Slurm script filename for the paper's trace collection parameters.

| Collection | Arguments |
| --- | --- |
| K=2048 archives | `--domains icl code multidoc --count 40 --k 2048` |
| K sweep (beyond K = 2048)      | `--domains icl code multidoc --count 30 --k 512 1024 4096` |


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
| `--out-dir` | `traces/` | Output directory. Non-default step counts appear in filenames as `_steps<STEPS>`. |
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

## 5. Trace file format

Each collected `.npz` trace contains:

| Field | Format | Contents |
| --- | --- | --- |
| `selected` | `int32[T, L, 1, K]` | Selected token IDs for each decode step and layer. Unused entries are padded with `-1`. |
| `scores` | `float32[T, L, 1, K]` | Selection scores in the same order as the token IDs. |
| `meta` | JSON string | Actual prompt length, dataset row and stable ID, model, and collection settings. |

`T` is the number of decode steps, `L` is the number of layers, and the
singleton dimension is the selection group shared across attention heads.
Decode step `t` corresponds to token position `prompt_len + t`.
Load a trace with `hisim.Trace.load(path)`.
