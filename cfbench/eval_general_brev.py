#!/usr/bin/env python3
"""GSM8K greedy non-regression check for Qwen3-1.7B inside halo:hopper-1.3.0."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _last_number(text: str) -> str | None:
    m = NUMBER_RE.findall(text)
    if not m:
        return None
    return m[-1].replace(",", "").rstrip(".")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--out", default="/data/gsm8k_eval.json")
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{args.n}]")

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    )
    model.eval()

    prompts = []
    golds = []
    for row in ds:
        msgs = [{"role": "user", "content": f"Solve this math problem step by step and end with the final numeric answer.\n\n{row['question']}"}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        gold_str = row["answer"].split("####")[-1].strip()
        golds.append(_last_number(gold_str))

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = getattr(model.generation_config, "eos_token_id", None) or tok.eos_token_id

    preds = []
    for i in range(0, len(prompts), args.batch_size):
        enc = tok(prompts[i : i + args.batch_size], return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to("cuda")
        attn = enc["attention_mask"].to("cuda")
        with torch.inference_mode():
            out = model.generate(
                input_ids,
                attention_mask=attn,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        new_toks = out[:, input_ids.shape[1] :]
        for txt in tok.batch_decode(new_toks, skip_special_tokens=True):
            preds.append(_last_number(txt))

    correct = sum(1 for p, g in zip(preds, golds) if p is not None and g is not None and p == g)
    report = {
        "model": args.model,
        "n": len(golds),
        "correct": correct,
        "accuracy": round(correct / len(golds), 4),
        "eval_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
