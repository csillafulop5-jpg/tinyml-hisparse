from hisim import Trace
tr = Trace.load("traces/qwen3-4b-thinking-2507_oracle_k2048_100k_idx0.npz", with_scores=True)
print(tr.selected.shape, tr.prompt_len)
print(tr.selected[0, 10, 0, :10])
print(tr.scores[0, 10, 0, :10])
print(tr.meta["generated_text_head"][:500])
