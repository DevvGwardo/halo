#!/usr/bin/env python3
"""Build length-matched on-policy DPO pairs for GSM8K from a policy checkpoint.

Skips the first `--skip-prompts` clean train prompts (already used for SFT) and the
last `--dev` rows (held-out dev split), plus any 13-gram overlap with the test split.
Samples `--k` completions per prompt and emits `(chosen=shortest pass, rejected=fail)`
pairs in Halo DPO JSONL format.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

PROMPT = "Solve this math problem step by step and end with the final numeric answer.\n\n"
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
NGRAM = 13


def _norm(text: str | None) -> str | None:
    if text is None:
        return None
    t = text.replace(",", "").rstrip(".").strip()
    try:
        f = float(t)
    except ValueError:
        return t
    return str(int(f)) if f.is_integer() else repr(f)


def _last_number(text: str) -> str | None:
    m = NUMBER_RE.findall(text)
    return m[-1] if m else None


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def _ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def _sha(text: str) -> str:
    return hashlib.sha1(" ".join(_words(text)).encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/checkpoints/gsm8k-onpolicy-ep1-merged")
    ap.add_argument("--skip-prompts", type=int, default=3500)
    ap.add_argument("--dev", type=int, default=500)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out", default="/data/dpo_gsm8k.jsonl")
    ap.add_argument("--stats-out", default="/data/gsm8k_dpo_stats.json")
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    train = load_dataset("openai/gsm8k", "main", split="train")
    test = load_dataset("openai/gsm8k", "main", split="test")
    n_sft = len(train) - args.dev

    test_hashes = {_sha(q) for q in test["question"]}
    test_ngrams: set[tuple[str, ...]] = set()
    for q in test["question"]:
        test_ngrams |= _ngrams(q)

    clean_items = []
    for i in range(n_sft):
        q = train[i]["question"]
        if _sha(q) in test_hashes or (_ngrams(q) & test_ngrams):
            continue
        gold = _norm(train[i]["answer"].split("####")[-1].strip())
        clean_items.append((q, gold))

    items = clean_items[args.skip_prompts :]
    print(f"Sampling k={args.k} on {len(items)} disjoint GSM8K train prompts for DPO...", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    )
    model.eval()

    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": PROMPT + q}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for q, _ in items
    ]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_raw = getattr(model.generation_config, "eos_token_id", None) or tok.eos_token_id
    eos_ids = [eos_raw] if isinstance(eos_raw, int) else [int(e) for e in eos_raw]

    t0 = time.time()
    pairs = []
    stats = {"prompts": len(items), "k": args.k, "pairs": 0, "all_pass": 0, "all_fail": 0}

    for i in range(0, len(prompts), args.batch_size):
        chunk = prompts[i : i + args.batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to("cuda")
        attn = enc["attention_mask"].to("cuda")
        passing_by_j: list[list[tuple[int, str]]] = [[] for _ in range(len(chunk))]
        failing_by_j: list[list[tuple[int, str]]] = [[] for _ in range(len(chunk))]
        for sample in range(args.k):
            torch.manual_seed(args.seed + sample)
            with torch.inference_mode():
                out = model.generate(
                    input_ids,
                    attention_mask=attn,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=pad_id,
                    eos_token_id=eos_ids,
                )
            new_toks = out[:, input_ids.shape[1] :]
            texts = tok.batch_decode(new_toks, skip_special_tokens=True)
            for j, (seq, txt) in enumerate(zip(new_toks.tolist(), texts)):
                _, gold = items[i + j]
                n_toks = sum(1 for t in seq if int(t) not in eos_ids)
                if _norm(_last_number(txt)) == gold:
                    passing_by_j[j].append((n_toks, txt))
                elif _last_number(txt) is not None:
                    failing_by_j[j].append((n_toks, txt))

        for j in range(len(chunk)):
            passes = passing_by_j[j]
            fails = failing_by_j[j]
            if passes and fails:
                passes.sort(key=lambda x: x[0])
                chosen_len, chosen_txt = passes[0]
                # Pick failing response closest in length to chosen
                fails.sort(key=lambda x: abs(x[0] - chosen_len))
                rejected_txt = fails[0][1]
                q, _ = items[i + j]
                pairs.append(
                    {
                        "prompt": [{"role": "user", "content": PROMPT + q}],
                        "chosen": [{"role": "assistant", "content": chosen_txt}],
                        "rejected": [{"role": "assistant", "content": rejected_txt}],
                    }
                )
                stats["pairs"] += 1
            elif passes:
                stats["all_pass"] += 1
            else:
                stats["all_fail"] += 1
        print(
            f"{min(i + len(chunk), len(prompts))}/{len(prompts)} prompts | pairs={stats['pairs']} | {time.time() - t0:.0f}s",
            flush=True,
        )

    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pairs), encoding="utf-8")
    stats["seconds"] = round(time.time() - t0, 1)
    Path(args.stats_out).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
