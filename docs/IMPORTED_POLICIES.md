# Imported cache policies

The evaluation CLI auto-loads these policies from [my_policies](../my_policies).
Policy names are case-sensitive:

| Policy | CLI name | Source branch and revision |
|---|---|---|
| LFU | `lfu` | Existing built-in; unchanged |
| ARC | `arc` | `arc-cache`, `5ecc82b236b79c41e344a5e9ee032ef81e2ad100` |
| S3-FIFO | `s3-fifo` | `codex/s3-fifo`, `6f60c944d7628263b8e68f051c421641b5f5fd6f` |
| LeCaR | `LeCar` | `lecar-all`, `fcfa2c03224d48f5ac88eedcb7cecee38da9f629` |

The policy files are copied from these revisions. ARC is the base batched ARC
implementation, without additional variants from arc-all. LeCaR chooses LRU or
LFU once per eviction batch, not per individual token; its randomness uses the
evaluation seed. These are adaptations for batched sparse-attention requests.

The imported [cache interface](../hisim/cache.py) comes from the S3-FIFO revision.
[The replay adapter](../hisim/cache_replay.py) uses that branch's full-cache
replay function. The existing simulator dispatches only Cache subclasses through
this adapter. Existing priority policies, including both baselines and the
attention policies, retain their original execution path. Tests compare the two
interfaces for LRU-HiSparse, LFU, and Belady and check policy invariants.

For a capacity sweep, pass these arguments to the existing evaluation job:

```bash
--policies lfu arc s3-fifo LeCar --ratios 1 1.5 2 3 4
```

Both baselines are included automatically. Add `lru-2 attention-recency` to the
policy list if you want all policies in the same run. Specify a trace glob and
a fresh output directory as usual. No new full-trace experiments were run as
part of importing these policies.
