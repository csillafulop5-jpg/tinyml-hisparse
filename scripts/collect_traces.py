#!/usr/bin/env python
"""Collect one LongBench-v2 oracle trace by dataset row index."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


MODEL = "Qwen/Qwen3-4B-Thinking-2507"
DEFAULT_TARGET_LEN = 100000
DEFAULT_STEPS = 1000
DEFAULT_K = 2048
PREFILL_CHUNK = 4096
MIN_PROMPT_FRAC = 0.9
TEMPERATURE = 0.6
TOP_P = 0.95
SEED = 0


def trace_filename(index, target_len, steps, k):
    length_tag = f"{target_len // 1000}k" if target_len % 1000 == 0 else str(target_len)
    step_tag = "" if steps == DEFAULT_STEPS else f"_steps{steps}"
    prefix = MODEL.split("/")[-1].lower()
    return f"{prefix}_oracle_k{k}_{length_tag}{step_tag}_idx{index}.npz"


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
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--expected-id", help="verify the stable dataset ID when supplied")
    ap.add_argument("--target-len", type=int, default=DEFAULT_TARGET_LEN, help="target input length in tokens")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="decode steps per trace")
    ap.add_argument("--k", type=int, default=DEFAULT_K, help="Top-K budget in tokens")
    ap.add_argument("--out", help="output path, otherwise generate a filename under traces/")
    args = ap.parse_args()
    if args.index < 0 or args.target_len <= 64 or args.steps < 1 or args.k < 1:
        ap.error("index must be nonnegative, target length greater than 64, and steps and K positive")

    use_default_out = args.out is None
    if use_default_out:
        out = ROOT / "traces" / trace_filename(args.index, args.target_len, args.steps, args.k)
        if out.is_file() and out.stat().st_size > 0:
            print(f"Skipping existing trace {out}")
            return
        args.out = str(out)
    out = Path(args.out)

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from hisim.collect import SelectionTracer, collect_trace

    device = pick_device()
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    print(f"device={device} dtype={dtype}")

    tok = AutoTokenizer.from_pretrained(MODEL)
    text, info = longbench_v2_prompt(args.index)
    if args.expected_id is not None and info["_id"] != args.expected_id:
        ap.error(f"LongBench row {args.index} has ID {info['_id']}, expected {args.expected_id}")
    meta = {"model": MODEL, **info}

    # middle-truncate the raw text to target length (LongBench convention), then template
    ids = tok(text, add_special_tokens=False).input_ids
    text = prepare_prompt(tok, text, ids, args.target_len)
    input_ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    print(f"prompt tokens: {input_ids.shape[1]}")
    if input_ids.shape[1] < MIN_PROMPT_FRAC * args.target_len:
        sys.exit(f"ERROR: prompt has only {input_ids.shape[1]} tokens, less than "
                 f"{MIN_PROMPT_FRAC:.0%} of --target-len {args.target_len}. Pick a longer example "
                 f"(e.g. LongBench-v2 index 0, 2, 7, 10, 12).")

    config = AutoConfig.from_pretrained(MODEL)
    if input_ids.shape[1] + args.steps > getattr(config, "max_position_embeddings", 1 << 30):
        ap.error("prompt plus decode steps exceeds the model context window")
    model = AutoModelForCausalLM.from_pretrained(MODEL, config=config, dtype=dtype,
                                                 attn_implementation="sdpa").to(device).eval()

    tracer = SelectionTracer(config.num_hidden_layers, method="oracle", k_tokens=args.k,
                             page_size=1, share_across_heads=True, apply_sparse=False,
                             record_scores=True)
    eos = {tok.eos_token_id} | set(getattr(model.generation_config, "eos_token_id", None) or [])
    eos = [e for e in eos if e is not None]
    meta["args"] = {**vars(args), "model": MODEL, "longbench_v2": True, "yarn": 0,
                    "method": "oracle", "page_size": 1, "per_kv_head": False,
                    "apply_sparse": False, "record_scores": True, "prefill_chunk": PREFILL_CHUNK,
                    "min_prompt_frac": MIN_PROMPT_FRAC,
                    "no_chat_template": False, "no_thinking": False, "temperature": TEMPERATURE,
                    "top_p": TOP_P, "allow_eos": False, "device": "auto", "dtype": "bfloat16",
                    "seed": SEED}

    trace, gen = collect_trace(model, input_ids, tracer, args.steps, prefill_chunk=PREFILL_CHUNK,
                               temperature=TEMPERATURE, top_p=TOP_P, suppress_eos=True,
                               eos_ids=eos, seed=SEED, meta=meta)
    trace.meta["generated_text_head"] = tok.decode(gen[:300])
    out.parent.mkdir(parents=True, exist_ok=True)
    if use_default_out:
        with TemporaryDirectory(prefix=".collect-", dir=out.parent) as stage:
            temporary = Path(stage) / out.name
            trace.save(temporary)
            temporary.replace(out)
    else:
        trace.save(out)
    print("wrote", out, trace.summary())
    print("generation starts with:", json.dumps(trace.meta["generated_text_head"][:300]))


if __name__ == "__main__":
    main()
