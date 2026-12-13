#!/usr/bin/env python3
"""Build on-policy Goldilocks STaR SFT data for GSM8K from `Qwen/Qwen3-1.7B`.

Reads the clean train questions from `openai/gsm8k` (excluding the last `--dev` rows
and any 13-gram overlap with the test split), samples `--k` completions per prompt
on-policy, and keeps the shortest passing completion for problems where the model
succeeded on some but not all samples (plus a fraction of all-pass problems for
stability).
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
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--max-prompts", type=int, default=3000)
    ap.add_argument("--dev", type=int, default=500)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--out", default="/data/sft_gsm8k_onpolicy.jsonl")
    ap.add_argument("--stats-out", default="/data/gsm8k_onpolicy_stats.json")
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

    items = []
    for i in range(n_sft):
        q = train[i]["question"]
        if _sha(q) in test_hashes or (_ngrams(q) & test_ngrams):
            continue
        gold = _norm(train[i]["answer"].split("####")[-1].strip())
        items.append((q, gold))
        if args.max_prompts > 0 and len(items) >= args.max_prompts:
            break

    print(f"Sampling k={args.k} on {len(items)} clean GSM8K train prompts...", flush=True)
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
    goldilocks, all_pass_rows = [], []
    stats = {"prompts": len(items), "k": args.k, "with_pass": 0, "goldilocks": 0, "all_pass": 0, "all_fail": 0}

    for i in range(0, len(prompts), args.batch_size):
        chunk = prompts[i : i + args.batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to("cuda")
        attn = enc["attention_mask"].to("cuda")
        passing_by_j: list[list[tuple[int, str]]] = [[] for _ in range(len(chunk))]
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
                if _norm(_last_number(txt)) == gold:
                    n_toks = sum(1 for t in seq if int(t) not in eos_ids)
                    passing_by_j[j].append((n_toks, txt))

        for j, passes in enumerate(passing_by_j):
            q, _ = items[i + j]
            if not passes:
                stats["all_fail"] += 1
                continue
            stats["with_pass"] += 1
            passes.sort(key=lambda x: x[0])
            row = {"messages": [{"role": "user", "content": PROMPT + q}, {"role": "assistant", "content": passes[0][1]}]}
            if len(passes) < args.k:
                stats["goldilocks"] += 1
                goldilocks.append(row)
            else:
                stats["all_pass"] += 1
                all_pass_rows.append(row)
        print(
            f"{min(i + len(chunk), len(prompts))}/{len(prompts)} prompts | "
            f"goldilocks={stats['goldilocks']} all_pass={stats['all_pass']} fail={stats['all_fail']} | {time.time() - t0:.0f}s",
            flush=True,
        )

    # Keep all Goldilocks rows + 1/3 of all-pass rows for stability
    kept = goldilocks + all_pass_rows[::3]
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    stats["kept"] = len(kept)
    stats["seconds"] = round(time.time() - t0, 1)
    Path(args.stats_out).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
