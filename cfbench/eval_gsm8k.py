#!/usr/bin/env python3
"""GSM8K evaluation for Qwen3-1.7B inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

One command scores any number of models on the same items with the same seeds and
compares each model with the first one on the command line, item by item. It needs
no token and installs nothing (Python stdlib + torch, transformers, datasets).

Items are the `openai/gsm8k` (main) test split, which is disjoint from the train split
the SFT rows come from. A completion counts as correct when its last number equals the
gold answer. A completion with no number is `no_answer`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
PROMPT = "Solve this math problem step by step and end with the final numeric answer.\n\n"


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


def _paired(a: list[float], b: list[float]) -> dict[str, object]:
    """Paired difference b - a on per-item scores in [0, 1]."""
    n = len(a)
    d = [y - x for x, y in zip(a, b)]
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    se = math.sqrt(var / n)
    return {
        "n": n,
        "diff_points": round(100 * mean, 2),
        "ci95_low_points": round(100 * (mean - 1.96 * se), 2),
        "ci95_high_points": round(100 * (mean + 1.96 * se), 2),
        "items_gained": sum(1 for x, y in zip(a, b) if y > x),
        "items_lost": sum(1 for x, y in zip(a, b) if y < x),
    }


def _score_model(model_id: str, items: list[tuple[str, str]], args: argparse.Namespace) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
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
    sample = args.temperature > 0
    gen_kwargs = {
        "do_sample": sample,
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": pad_id,
        "eos_token_id": eos_ids,
    }
    if sample:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["top_p"] = args.top_p

    golds = [_norm(_last_number(a)) for _, a in items]
    per_seed_correct: list[list[int]] = []
    per_seed_no_answer: list[int] = []
    per_seed_truncated: list[int] = []
    per_seed_seconds: list[float] = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        t_seed = time.time()
        correct: list[int] = []
        no_answer = 0
        truncated = 0
        for i in range(0, len(prompts), args.batch_size):
            enc = tok(prompts[i : i + args.batch_size], return_tensors="pt", padding=True)
            input_ids = enc["input_ids"].to("cuda")
            attn = enc["attention_mask"].to("cuda")
            with torch.inference_mode():
                out = model.generate(input_ids, attention_mask=attn, **gen_kwargs)
            new_toks = out[:, input_ids.shape[1] :]
            texts = tok.batch_decode(new_toks, skip_special_tokens=True)
            for seq, txt in zip(new_toks, texts):
                hit_eos = any(int(t) in eos_ids for t in seq.tolist())
                if not hit_eos:
                    truncated += 1
                pred = _norm(_last_number(txt))
                g = golds[len(correct)]
                if pred is None:
                    no_answer += 1
                correct.append(1 if pred is not None and pred == g else 0)
            torch.cuda.empty_cache()
        per_seed_correct.append(correct)
        per_seed_no_answer.append(no_answer)
        per_seed_truncated.append(truncated)
        per_seed_seconds.append(round(time.time() - t_seed, 1))
        acc = sum(correct) / len(correct)
        print(
            f"[{model_id} seed={seed}] accuracy={acc:.4f} ({sum(correct)}/{len(correct)}) "
            f"no_answer={no_answer / len(correct):.4f} truncated={truncated / len(correct):.4f} "
            f"gen={per_seed_seconds[-1]}s",
            flush=True,
        )
    n_items = len(items)
    per_item = [sum(col[j] for col in per_seed_correct) / len(per_seed_correct) for j in range(n_items)]
    seed_accs = [sum(col) / n_items for col in per_seed_correct]
    mean_acc = sum(seed_accs) / len(seed_accs)
    std = (
        math.sqrt(sum((x - mean_acc) ** 2 for x in seed_accs) / len(seed_accs))
        if len(seed_accs) > 1
        else 0.0
    )
    del model
    torch.cuda.empty_cache()
    return {
        "model": model_id,
        "n": n_items,
        "accuracy_pct": round(100 * mean_acc, 2),
        "std_pct": round(100 * std, 2),
        "per_seed_accuracy_pct": [round(100 * a, 2) for a in seed_accs],
        "mean_no_answer_pct": round(100 * sum(per_seed_no_answer) / (len(args.seeds) * n_items), 2),
        "mean_truncated_pct": round(100 * sum(per_seed_truncated) / (len(args.seeds) * n_items), 2),
        "per_item_correct_fraction": [round(x, 4) for x in per_item],
        "eval_seconds": round(time.time() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="GSM8K item-paired evaluation")
    ap.add_argument("--models", nargs="+", required=True, help="first is the reference (base)")
    ap.add_argument("--n", type=int, default=0, help="items from the test split; 0 is all of it")
    ap.add_argument("--split", default="test")
    ap.add_argument("--dev-file", default="", help="score this JSONL (question, answer) instead of the split")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=112)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--out", default="/tmp/gsm8k_eval.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    args.seeds = seeds

    if args.dev_file:
        rows = [json.loads(line) for line in Path(args.dev_file).read_text(encoding="utf-8").splitlines() if line]
        items = [(r["question"], r["answer"]) for r in rows]
        split_name = f"dev:{args.dev_file}"
    else:
        from datasets import load_dataset

        split = f"{args.split}[:{args.n}]" if args.n > 0 else args.split
        ds = load_dataset("openai/gsm8k", "main", split=split)
        items = [(r["question"], r["answer"].split("####")[-1].strip()) for r in ds]
        split_name = f"openai/gsm8k main {split}"

    results = [_score_model(m, items, args) for m in args.models]
    comparisons = []
    for ref, other in zip(results, results[1:]):
        comp = _paired(ref["per_item_correct_fraction"], other["per_item_correct_fraction"])
        comp = {"base": ref["model"], "trained": other["model"], **comp}
        comparisons.append(comp)
        print(
            f"{ref['model']} -> {other['model']}: "
            f"{ref['accuracy_pct']:.2f}% -> {other['accuracy_pct']:.2f}% "
            f"({comp['diff_points']:+.2f} points, 95% CI {comp['ci95_low_points']:+.2f} to "
            f"{comp['ci95_high_points']:+.2f})",
            flush=True,
        )
    report = {
        "data": split_name,
        "n": len(items),
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seeds": seeds,
        "enable_thinking": False,
        "results": results,
        "comparisons": comparisons,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
