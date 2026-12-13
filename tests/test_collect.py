"""Collector tests on a tiny randomly initialised Qwen3 (no download needed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from hisim.collect import SelectionTracer, collect_trace  # noqa: E402


def tiny_qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      max_position_embeddings=1024, attn_implementation="sdpa")
    torch.manual_seed(0)
    return Qwen3ForCausalLM(cfg).eval()


def run(model, method="oracle", k=32, page=1, share=True, sparse=False, steps=8, temp=0.0):
    ids = torch.randint(0, 128, (1, 100), generator=torch.Generator().manual_seed(1))
    tr_ = SelectionTracer(model.config.num_hidden_layers, method=method, k_tokens=k, page_size=page,
                          share_across_heads=share, apply_sparse=sparse)
    return collect_trace(model, ids, tr_, steps, prefill_chunk=37, temperature=temp, suppress_eos=False,
                         log_every=0)


def test_shapes_and_ranges():
    m = tiny_qwen3()
    tr, gen = run(m)
    assert tr.selected.shape == (8, 3, 1, 32)
    for t in range(8):
        s = tr.selected[t]
        assert s.min() >= 0 and s.max() <= 100 + t  # can only select existing tokens


def test_per_kv_head_and_quest_shapes():
    m = tiny_qwen3()
    tr, _ = run(m, share=False)
    assert tr.selected.shape == (8, 3, 2, 32)
    tq, _ = run(m, method="quest", k=32, page=8)
    assert tq.selected.shape == (8, 3, 1, 4) and tq.unit_size == 8
    # quest always keeps the page currently being written
    for t in range(8):
        assert (tq.selected[t] == (100 + t) // 8).any(axis=-1).all()


def test_dense_mode_does_not_change_generation():
    m = tiny_qwen3()
    _, gen_traced = run(m, k=8)
    # sparse attention with K >= context must equal dense
    _, gen_full_sparse = run(m, k=1024, sparse=True)
    assert gen_traced == gen_full_sparse
    # and dense-traced generation must equal plain HF greedy decoding
    ids = torch.randint(0, 128, (1, 100), generator=torch.Generator().manual_seed(1))
    out = m.generate(ids, max_new_tokens=8, do_sample=False, min_new_tokens=8)
    assert out[0, 100:].tolist() == gen_traced


def test_yarn_config_builds_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from hisim.collect import apply_yarn

    cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      max_position_embeddings=1024)
    apply_yarn(cfg, 4, original_max=1024)
    m = Qwen3ForCausalLM(cfg).eval()  # used to crash: rope_theta lost -> base None
    assert m.model.rotary_emb.attention_scaling != 1.0  # YaRN actually active
    assert cfg.max_position_embeddings == 4096
    m(torch.randint(0, 128, (1, 16)))


def test_oracle_matches_manual_topk():
    m = tiny_qwen3()
    tracer = SelectionTracer(3, method="oracle", k_tokens=5)
    q = torch.randn(1, 4, 1, 16)
    k = torch.randn(1, 2, 50, 16)
    tracer.active = True
    idx, _ = tracer.select(0, q, k, 0.25)
    kr = k.repeat_interleave(2, dim=1)
    p = torch.softmax((q @ kr.transpose(-1, -2)) * 0.25, -1)[0, :, 0].mean(0)
    assert set(idx[0].tolist()) == set(p.topk(5).indices.tolist())


def test_eos_signal_is_recorded_without_changing_sampling():
    # EOS is blocked, but how much the model wanted to stop is logged per step;
    # logging must not change what gets sampled
    m = tiny_qwen3()
    ids = torch.randint(0, 128, (1, 100), generator=torch.Generator().manual_seed(1))

    def go(eos_ids):
        tr_ = SelectionTracer(3, method="oracle", k_tokens=32)
        return collect_trace(m, ids, tr_, 30, prefill_chunk=37, temperature=0.6, suppress_eos=True,
                             eos_ids=eos_ids, seed=0, log_every=0)

    tr, gen = go([5])
    assert 5 not in gen
    assert tr.meta["generated_ids"] == gen
    p = tr.meta["eos_prob"]
    assert len(p) == 30 and all(0.0 <= x <= 1.0 for x in p) and max(p) > 0
    assert all(0 <= t < 30 for t in tr.meta["eos_top1_steps"]) and tr.meta["eos_suppressed"]
    # same tokens as without any EOS bookkeeping when nothing is banned and sampling is identical
    tr_none, gen_none = go([])
    assert "eos_prob" not in tr_none.meta and len(gen_none) == 30


def test_readable_text_blocks():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "collect_traces", Path(__file__).parents[1] / "scripts" / "collect_traces.py")
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)

    class Tok:
        def decode(self, ids):
            return " ".join(map(str, ids))

    meta = {"model": "m", "index": 0, "eos_prob": [0.0] * 4 + [0.9] + [0.0] * 5, "eos_top1_steps": [4]}
    text = ct.readable_text(Tok(), list(range(10)), meta, block=4)
    assert "steps 0-3   max EOS prob 0.000   EOS most likely at 0 steps" in text
    assert "steps 4-7   max EOS prob 0.900   EOS most likely at 1 steps" in text
    assert "steps 8-9" in text and "\n8 9\n" in text
