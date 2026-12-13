# Why the traces have 1,000 decode steps

We first collected traces with 5,000 decode steps. After about 2,000 steps the model finishes
its reasoning, gives its answer and tries to end the response. Because end-of-sequence is
blocked during collection, it then keeps repeating its answer, which is not realistic decoding.
So the paper uses 1,000 steps.

`idx0_s5000_generated_text.txt` is the model's output for LongBench-v2 index 0 over 5,000 steps, in
blocks of 250 steps. Each block header gives the highest end-of-sequence probability in the block
and how often end-of-sequence was the most likely token. Thinking ends (`</think>`) at step 2,181.

To regenerate it (needs a GPU, see [docs/TRACE_COLLECTION.md](../../docs/TRACE_COLLECTION.md)):

```bash
python scripts/collect_traces.py --index 0 --steps 5000
```

This writes the trace (`traces/qwen3-4b-thinking-2507_oracle_k2048_100k_steps5000_idx0.npz`) and the
text next to it (same name, `.txt`). The end-of-sequence probabilities and the step where thinking
ends are also stored in the trace's metadata (`eos_prob`, `eos_top1_steps`, `think_end_step`).
