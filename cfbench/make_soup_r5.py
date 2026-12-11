#!/usr/bin/env python3
"""Merge two LoRA arms and blend their weights into one checkpoint.

The blend is a plain weighted average of the two fully merged state dicts, so it
needs no extra training. Defaults reproduce the round-5 soup: the all-linear
round-4 epoch-2 SFT arm at 0.65 and the round-5 GRPO arm (on the champion
policy) at 0.35.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def _merged(base: str, adapter: str | None):
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-a", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter-a", default="/data/checkpoints/cfbench-qwen3-1.7b-r4-diverse/checkpoint-94")
    ap.add_argument("--base-b", default="DevGwardo/qwen3-1.7b-cfbench")
    ap.add_argument("--adapter-b", default="/data/checkpoints/cfbench-qwen3-1.7b-r5-grpo/checkpoint-1290")
    ap.add_argument("--weight-a", type=float, default=0.65)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    w_b = 1.0 - args.weight_a
    print(f"merging A={args.base_a}+{args.adapter_a} (w={args.weight_a})", flush=True)
    m_a = _merged(args.base_a, args.adapter_a)
    print(f"merging B={args.base_b}+{args.adapter_b} (w={w_b})", flush=True)
    m_b = _merged(args.base_b, args.adapter_b)

    sd_b = m_b.state_dict()
    with torch.no_grad():
        for k, p in m_a.state_dict().items():
            p.mul_(args.weight_a).add_(sd_b[k], alpha=w_b)
    del m_b, sd_b

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    m_a.save_pretrained(out)
    AutoTokenizer.from_pretrained(args.tokenizer).save_pretrained(out)
    print(f"SAVED {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
