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
