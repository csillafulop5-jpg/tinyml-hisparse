"""Collect Top-K selection traces from a HuggingFace decoder (tested with Qwen3).

How it works: we wrap the model's SDPA attention function. During prefill (q_len > 1)
it behaves exactly like SDPA. On every decode step (q_len == 1) it

  1. scores every KV unit with either
       * ``oracle``: true attention probabilities softmax(q.k / sqrt(d)), or
       * ``quest`` : Quest's per-page upper bound sum_d max(q_d*kmax_d, q_d*kmin_d);
  2. aggregates the scores over the heads that share a selection (all heads of the
     layer by default, like DSA; or the query heads of each KV head with
     ``share_across_heads=False``);
  3. takes the Top-K units and records them;
  4. computes attention -- dense by default (outputs identical to the unmodified model),
     or restricted to the selected units with ``apply_sparse=True``.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .trace import Trace


def apply_yarn(config, factor, original_max=32768):
    """Enable YaRN context extension (Qwen3's recommended way to go beyond 32k).
    transformers >= 5 stores RoPE settings in `rope_parameters` (which must keep
    rope_theta); older versions use `rope_scaling`."""
    yarn = {"rope_type": "yarn", "factor": float(factor), "original_max_position_embeddings": original_max}
    params = getattr(config, "rope_parameters", None)
    if isinstance(params, dict):
        config.rope_parameters = {**params, **yarn}
    else:
        config.rope_scaling = yarn
    config.max_position_embeddings = max(config.max_position_embeddings, int(original_max * factor))


class SelectionTracer:
    def __init__(self, num_layers: int, method: str = "oracle", k_tokens: int = 2048,
                 page_size: int = 1, share_across_heads: bool = True,
                 apply_sparse: bool = False, record_scores: bool = False,
                 force_last_unit: bool | None = None):
        assert method in ("oracle", "quest")
        if method == "quest" and page_size == 1:
            raise ValueError("quest needs page_size > 1 (e.g. 16)")
        self.num_layers = num_layers
        self.method = method
        self.page_size = page_size
        self.k_units = max(1, k_tokens // page_size)
        self.share = share_across_heads
        self.apply_sparse = apply_sparse
        self.record_scores = record_scores
        # Quest always keeps the page currently being written
        self.force_last_unit = (method == "quest") if force_last_unit is None else force_last_unit
        self.active = False
        self._step_sel: list = [None] * num_layers
        self._step_scores: list = [None] * num_layers
        self.selected: list[np.ndarray] = []  # per step: [L, H, K]
        self.scores: list[np.ndarray] = []

    # ---------------------------------------------------------------- scoring
    @torch.no_grad()
    def _unit_scores(self, query, key, scaling):
        """query [1, nq, 1, d], key [1, nkv, S, d] -> scores [G, n_units] (G groups)."""
        nq, nkv, d = query.shape[1], key.shape[1], query.shape[-1]
        g = nq // nkv
        S = key.shape[2]
        P = self.page_size
        q = query[0, :, 0, :].float().view(nkv, g, d)
        k = key[0].float()  # [nkv, S, d]

        if self.method == "oracle":
            probs = torch.softmax(torch.einsum("hgd,hsd->hgs", q, k) * scaling, dim=-1)
            if P > 1:  # attention mass per page
                pad = (-S) % P
                probs = F.pad(probs, (0, pad)).view(nkv, g, -1, P).sum(-1)
            per_kv = probs.mean(1)  # [nkv, U]
            return per_kv.mean(0, keepdim=True) if self.share else per_kv

        # quest: per-page key min/max -> upper bound of q.k per query head
        n_full = S // P
        kp = k[:, : n_full * P].reshape(nkv, n_full, P, d)
        kmax, kmin = kp.amax(2), kp.amin(2)
        if S > n_full * P:
            tail = k[:, n_full * P:]
            kmax = torch.cat([kmax, tail.amax(1, keepdim=True)], 1)
            kmin = torch.cat([kmin, tail.amin(1, keepdim=True)], 1)
        qe = q.unsqueeze(2)  # [nkv, g, 1, d]
        ub = torch.maximum(qe * kmax.unsqueeze(1), qe * kmin.unsqueeze(1)).sum(-1)  # [nkv, g, U]
        per_kv = ub.amax(1)
        return per_kv.amax(0, keepdim=True) if self.share else per_kv

    @torch.no_grad()
    def select(self, layer_idx, query, key, scaling):
        sc = self._unit_scores(query, key, scaling)  # [G, U]
        U = sc.shape[-1]
        if self.force_last_unit:
            sc[:, -1] = float("inf")
        kk = min(self.k_units, U)
        vals, idx = sc.topk(kk, dim=-1)
        if self.active:
            self._step_sel[layer_idx] = idx
            if self.record_scores:
                self._step_scores[layer_idx] = vals
        return idx, U

    def end_step(self):
        G = self._step_sel[0].shape[0]
        out = np.full((self.num_layers, G, self.k_units), -1, dtype=np.int32)
        sco = np.zeros((self.num_layers, G, self.k_units), dtype=np.float32) if self.record_scores else None
        for l, idx in enumerate(self._step_sel):
            if idx is None:
                continue
            a = idx.to("cpu", torch.int32).numpy()
            out[l, :, : a.shape[1]] = a
            if sco is not None:
                v = self._step_scores[l].float().cpu().numpy()
                sco[l, :, : v.shape[1]] = v
        self.selected.append(out)
        if sco is not None:
            self.scores.append(sco)
        self._step_sel = [None] * self.num_layers
        self._step_scores = [None] * self.num_layers

    # ------------------------------------------------------------- attention
    def make_attention_fn(self, base_fn):
        tracer = self

        def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
            if query.shape[2] != 1 or not tracer.active:
                return base_fn(module, query, key, value, attention_mask, dropout=dropout,
                               scaling=scaling, **kwargs)
            assert query.shape[0] == 1, "tracing supports batch size 1"
            scaling = scaling if scaling is not None else 1 / math.sqrt(query.shape[-1])
            idx, U = tracer.select(module.layer_idx, query, key, scaling)
            if not tracer.apply_sparse:
                return base_fn(module, query, key, value, attention_mask, dropout=dropout,
                               scaling=scaling, **kwargs)
            # sparse decode: attend only to the selected units
            nq, nkv, S = query.shape[1], key.shape[1], key.shape[2]
            unit_mask = torch.zeros(idx.shape[0], U, dtype=torch.bool, device=key.device)
            unit_mask.scatter_(1, idx, True)
            tok_mask = unit_mask.repeat_interleave(tracer.page_size, dim=1)[:, :S]  # [G, S]
            if tok_mask.shape[0] == 1:
                tok_mask = tok_mask.expand(nq, S)
            else:
                tok_mask = tok_mask.repeat_interleave(nq // nkv, dim=0)
            g = nq // nkv
            k_rep = key.repeat_interleave(g, dim=1)
            v_rep = value.repeat_interleave(g, dim=1)
            out = F.scaled_dot_product_attention(query, k_rep, v_rep, attn_mask=tok_mask[None, :, None, :],
                                                 scale=scaling)
            return out.transpose(1, 2).contiguous(), None

        return attention


def install_tracer(tracer: SelectionTracer) -> None:
    """Route the global 'sdpa' attention implementation through the tracer.
    Load the model with attn_implementation='sdpa'."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    AttentionInterface.register("sdpa", tracer.make_attention_fn(sdpa_attention_forward))


def uninstall_tracer() -> None:
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    AttentionInterface.register("sdpa", sdpa_attention_forward)


@torch.no_grad()
def collect_trace(model, input_ids: torch.Tensor, tracer: SelectionTracer, decode_steps: int,
                  prefill_chunk: int = 2048, temperature: float = 0.6, top_p: float = 0.95,
                  suppress_eos: bool = True, eos_ids=(), seed: int = 0, log_every: int = 100,
                  meta: dict | None = None):
    """Prefill ``input_ids`` (shape [1, P]) in chunks, then decode ``decode_steps`` tokens
    while recording selections. Returns (Trace, generated_token_ids)."""
    from transformers import DynamicCache

    install_tracer(tracer)
    try:
        device = next(model.parameters()).device
        input_ids = input_ids.to(device)
        P = input_ids.shape[1]
        gen = torch.Generator(device="cpu").manual_seed(seed)
        cache = DynamicCache(config=model.config)

        tracer.active = False
        t0 = time.time()
        logits = None
        for s in range(0, P, prefill_chunk):
            out = model(input_ids=input_ids[:, s:s + prefill_chunk], past_key_values=cache,
                        use_cache=True, logits_to_keep=1)
            logits = out.logits[:, -1]
        _sync(device)
        t_prefill = time.time() - t0

        generated = []
        eos = sorted({int(e) for e in eos_ids})
        eos_prob, eos_top1 = [], []  # read-only: how much the model wanted to stop at each step
        tracer.active = True
        t1 = time.time()
        for t in range(decode_steps):
            lg = logits[0].float()
            if eos:  # measured before _sample bans EOS; doesn't touch the sampling RNG
                eos_prob.append(float(torch.softmax(lg / max(temperature, 1e-6), -1)[eos].sum()))
                eos_top1.append(int(lg.argmax()) in eos)
            nxt = _sample(lg, temperature, top_p, eos_ids if suppress_eos else (), gen)
            generated.append(nxt)
            out = model(input_ids=torch.tensor([[nxt]], device=device), past_key_values=cache,
                        use_cache=True)
            logits = out.logits[:, -1]
            tracer.end_step()
            if log_every and (t + 1) % log_every == 0:
                dt = time.time() - t1
                print(f"  decode step {t + 1}/{decode_steps}  ({dt / (t + 1) * 1000:.0f} ms/step)", flush=True)
        tracer.active = False
        t_decode = time.time() - t1
    finally:
        uninstall_tracer()

    selected = np.stack(tracer.selected)  # [T, L, G, K]
    scores = np.stack(tracer.scores) if tracer.scores else None
    meta = dict(meta or {})
    meta.update(method=tracer.method, k_units=tracer.k_units, page_size=tracer.page_size,
                share_across_heads=tracer.share, apply_sparse=tracer.apply_sparse,
                prefill_seconds=round(t_prefill, 2), decode_seconds=round(t_decode, 2))
    meta["generated_ids"] = [int(x) for x in generated]
    if eos:
        # eos_prob[t]: probability (at the sampling temperature, before top-p) that step t's token
        # would have been end-of-sequence; eos_top1_steps: steps where it was the most likely token.
        # With suppress_eos, everything after the first such step is generated past the model's end.
        meta["eos_prob"] = [round(p, 5) for p in eos_prob]
        meta["eos_top1_steps"] = [t for t, top in enumerate(eos_top1) if top]
        meta["eos_suppressed"] = bool(suppress_eos)
    trace = Trace(selected, prompt_len=P, unit_size=tracer.page_size, scores=scores, meta=meta)
    return trace, generated


def _sample(logits, temperature, top_p, banned, gen):
    for b in banned:
        logits[b] = -float("inf")
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, -1).cpu()
    sp, si = probs.sort(descending=True)
    cum = sp.cumsum(0)
    sp[(cum - sp) > top_p] = 0
    sp /= sp.sum()
    return int(si[torch.multinomial(sp, 1, generator=gen)])


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
