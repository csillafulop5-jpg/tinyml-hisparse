#!/usr/bin/env python
"""Collect Top-K selection traces for LongBench-v2 prompts.

Examples
--------
Quick local test (Mac / small GPU), oracle token-level Top-K like DSA:
    python scripts/collect_traces.py --model Qwen/Qwen3-1.7B --longbench-v2 --target-len 16384 \
        --steps 300 --method oracle --k 2048 --out traces/q17b_oracle_16k.npz

Paper-like setting (needs a big CUDA GPU): ~100k prompt, 1000 steps, YaRN x4:
    python scripts/collect_traces.py --model Qwen/Qwen3-1.7B --longbench-v2 --target-len 100000 \
        --yarn 4 --steps 1000 --method oracle --k 2048 --out traces/q17b_oracle_100k.npz

Quest (page-level, 16-token pages, 2048-token budget = 128 pages):
    ... --method quest --page-size 16 --k 2048
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


MIN_PROMPT_FRAC = 0.9
TEMPERATURE = 0.6
TOP_P = 0.95
SEED = 0


def pick_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def longbench_v2_prompt(index):
    from datasets import load_dataset

    ds = load_dataset("THUDM/LongBench-v2", split="train")
    ex = ds[index]
    return format_longbench_prompt(ex), {
        "dataset": "THUDM/LongBench-v2", "index": index, "_id": ex["_id"],
        "domain": ex["domain"], "length": ex["length"],
    }


def format_longbench_prompt(ex):
    return (
        "Please read the following text and answer the question below.\n\n<text>\n"
        f"{ex['context'].strip()}\n</text>\n\n"
        f"What is the correct answer to this question: {ex['question'].strip()}\n"
        f"Choices:\n(A) {ex['choice_A']}\n(B) {ex['choice_B']}\n(C) {ex['choice_C']}\n(D) {ex['choice_D']}\n\n"
        "Think step by step, then format your answer as \"The correct answer is (insert answer here)\"."
    )


def prepare_prompt(tok, text, ids, target_len):
    budget = target_len - 64
    if len(ids) > budget:
        half = budget // 2
        text = tok.decode(ids[:half]) + tok.decode(ids[-half:])
    if tok.chat_template:
        text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--longbench-v2", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--index", type=int, default=0, help="LongBench-v2 example index")
    ap.add_argument("--expected-id", help="verify the stable LongBench-v2 ID at --index")
    ap.add_argument("--target-len", type=int, default=16384,
                    help="truncate the prompt (middle truncation) to this many tokens")
    ap.add_argument("--yarn", type=float, default=0, help="YaRN factor for >32k context (Qwen3: 4)")
    ap.add_argument("--steps", type=int, default=1000, help="decode steps to trace")
    ap.add_argument("--method", choices=["oracle", "quest"], default="oracle")
    ap.add_argument("--k", type=int, default=2048, help="Top-K budget in TOKENS")
    ap.add_argument("--page-size", type=int, default=1, help="1 = token-level; Quest typically 16")
    ap.add_argument("--per-kv-head", action="store_true",
                    help="one selection per KV head instead of one shared per layer")
    ap.add_argument("--apply-sparse", action="store_true",
                    help="actually run sparse attention on the selection (else dense, outputs unchanged)")
    ap.add_argument("--record-scores", action="store_true", help="also store Top-K scores (2x file size)")
    ap.add_argument("--prefill-chunk", type=int, default=2048, help="lower this if prefill OOMs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from hisim.collect import SelectionTracer, apply_yarn, collect_trace

    device = pick_device()
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    print(f"device={device} dtype={dtype}")

    tok = AutoTokenizer.from_pretrained(args.model)
    text, info = longbench_v2_prompt(args.index)
    if args.expected_id is not None and info["_id"] != args.expected_id:
        ap.error(f"LongBench row {args.index} has ID {info['_id']}, expected {args.expected_id}")
    meta = {"model": args.model, **info}

    # middle-truncate the raw text to target length (LongBench convention), then template
    ids = tok(text, add_special_tokens=False).input_ids
    text = prepare_prompt(tok, text, ids, args.target_len)
    input_ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    print(f"prompt tokens: {input_ids.shape[1]}")
    if input_ids.shape[1] < MIN_PROMPT_FRAC * args.target_len:
        sys.exit(f"ERROR: prompt has only {input_ids.shape[1]} tokens, less than "
                 f"{MIN_PROMPT_FRAC:.0%} of --target-len {args.target_len}. Pick a longer example "
                 f"(e.g. LongBench-v2 index 0, 2, 7, 10, 12).")

    config = AutoConfig.from_pretrained(args.model)
    if args.yarn:
        apply_yarn(config, args.yarn)
    elif input_ids.shape[1] + args.steps > getattr(config, "max_position_embeddings", 1 << 30):
        print("WARNING: context exceeds max_position_embeddings; consider --yarn 4")
    model = AutoModelForCausalLM.from_pretrained(args.model, config=config, dtype=dtype,
                                                 attn_implementation="sdpa").to(device).eval()

    tracer = SelectionTracer(config.num_hidden_layers, method=args.method, k_tokens=args.k,
                             page_size=args.page_size, share_across_heads=not args.per_kv_head,
                             apply_sparse=args.apply_sparse, record_scores=args.record_scores)
    eos = {tok.eos_token_id} | set(getattr(model.generation_config, "eos_token_id", None) or [])
    eos = [e for e in eos if e is not None]
    meta["args"] = {**vars(args), "longbench_v2": True, "min_prompt_frac": MIN_PROMPT_FRAC,
                    "no_chat_template": False, "no_thinking": False, "temperature": TEMPERATURE,
                    "top_p": TOP_P, "allow_eos": False, "device": "auto", "dtype": "bfloat16",
                    "seed": SEED}

    trace, gen = collect_trace(model, input_ids, tracer, args.steps, prefill_chunk=args.prefill_chunk,
                               temperature=TEMPERATURE, top_p=TOP_P, suppress_eos=True,
                               eos_ids=eos, seed=SEED, meta=meta)
    trace.meta["generated_text_head"] = tok.decode(gen[:300])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    trace.save(args.out)
    print("wrote", args.out, trace.summary())
    print("generation starts with:", json.dumps(trace.meta["generated_text_head"][:300]))


if __name__ == "__main__":
    main()
