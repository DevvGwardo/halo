#!/usr/bin/env python3
"""IFEval evaluation for Qwen3-1.7B inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

One command scores any number of models on the same items with the same seeds, using
the `google/IFEval` prompts and standard-library ports of the official checks
(`cfbench/ifeval_checks.py`), and compares each model with the first one on the
command line, prompt by prompt. It needs no token and installs nothing.

Prompt-level accuracy counts a prompt as followed only when every instruction on it is
followed (`strict`); `loose` also accepts the official lenient response variants.
Prompts carrying an instruction whose official check needs nltk punkt or langdetect
(`length_constraints:number_sentences`, `language:response_language`,
`change_case:english_capital`, `change_case:english_lowercase`) are excluded and
counted, never scored with a different check than the official one.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfbench import ifeval_checks

UNSUPPORTED = {
    "length_constraints:number_sentences",  # official check needs nltk punkt
    "language:response_language",  # needs langdetect + pycountry
    "change_case:english_capital",  # needs langdetect to decide "is English"
    "change_case:english_lowercase",  # same
}


def _portable(row: dict) -> bool:
    """False when a check on this prompt cannot be reproduced with the standard library."""
    if any(i in UNSUPPORTED for i in row["instruction_id_list"]):
        return False
    for iid, kw in zip(row["instruction_id_list"], row["kwargs"]):
        # The official letter-frequency check silently substitutes a random letter when
        # the requested one is not a-z, so that prompt has no reproducible official score.
        if iid == "keywords:letter_frequency" and not str((kw or {}).get("letter", "")).isalpha():
            return False
    return True


def _load_ifeval(limit: int) -> tuple[list[dict], int]:
    from datasets import load_dataset

    ds = load_dataset("google/IFEval", split="train")
    rows, excluded = [], 0
    for r in ds:
        row = {"key": r["key"], "prompt": r["prompt"], "instruction_id_list": list(r["instruction_id_list"]), "kwargs": list(r["kwargs"])}
        if _portable(row):
            rows.append(row)
        else:
            excluded += 1
    if limit > 0:
        rows = rows[:limit]
    return rows, excluded


def _paired(a: list[float], b: list[float]) -> dict[str, object]:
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
        "prompts_gained": sum(1 for x, y in zip(a, b) if y > x),
        "prompts_lost": sum(1 for x, y in zip(a, b) if y < x),
    }


def _loose_variants(response: str) -> list[str]:
    r = response.split("\n")
    first = "\n".join(r[1:]).strip()
    last = "\n".join(r[:-1]).strip()
    both = "\n".join(r[1:-1]).strip()
    return [
        response,
        response.replace("*", ""),
        first,
        last,
        both,
        first.replace("*", ""),
        last.replace("*", ""),
        both.replace("*", ""),
    ]


def _check_prompt(row: dict, response: str, loose: bool) -> tuple[bool, list[bool]]:
    ids = row["instruction_id_list"]
    kwargs = row["kwargs"]
    variants = _loose_variants(response) if loose else [response]
    flags = []
    for n, (iid, kw) in enumerate(zip(ids, kwargs)):
        ok = False
        for v in variants:
            if not v.strip():
                continue
            if "func_name" in row:  # dev rows from allenai/RLVR-IFeval
                passed = ifeval_checks.check_rlvr(row["func_name"], row["ground_truth"], v)
            else:
                passed = ifeval_checks.check_ifeval(iid, kw, v)
            if passed:
                ok = True
                break
        flags.append(ok)
    return all(flags), flags


def _score_model(model_id: str, rows: list[dict], args: argparse.Namespace) -> dict:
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
            [{"role": "user", "content": r["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in rows
    ]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_raw = getattr(model.generation_config, "eos_token_id", None) or tok.eos_token_id
    eos_ids = [eos_raw] if isinstance(eos_raw, int) else [int(e) for e in eos_raw]
    gen_kwargs = {
        "do_sample": args.temperature > 0,
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": pad_id,
        "eos_token_id": eos_ids,
    }
    if args.temperature > 0:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["top_p"] = args.top_p

    per_seed_strict: list[list[int]] = []
    per_seed_loose: list[list[int]] = []
    per_seed_truncated: list[int] = []
    per_seed_seconds: list[float] = []
    responses_seed0: list[str] = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        t_seed = time.time()
        responses: list[str] = []
        truncated = 0
        for i in range(0, len(prompts), args.batch_size):
            enc = tok(prompts[i : i + args.batch_size], return_tensors="pt", padding=True)
            input_ids = enc["input_ids"].to("cuda")
            attn = enc["attention_mask"].to("cuda")
            with torch.inference_mode():
                out = model.generate(input_ids, attention_mask=attn, **gen_kwargs)
            new_toks = out[:, input_ids.shape[1] :]
            for seq in new_toks.tolist():
                if not any(int(t) in eos_ids for t in seq):
                    truncated += 1
            responses += tok.batch_decode(new_toks, skip_special_tokens=True)
            torch.cuda.empty_cache()
        strict = [_check_prompt(r, o, loose=False)[0] for r, o in zip(rows, responses)]
        loose = [_check_prompt(r, o, loose=True)[0] for r, o in zip(rows, responses)]
        per_seed_strict.append([int(x) for x in strict])
        per_seed_loose.append([int(x) for x in loose])
        per_seed_truncated.append(truncated)
        per_seed_seconds.append(round(time.time() - t_seed, 1))
        if not responses_seed0:
            responses_seed0 = responses
            if args.save_responses:
                Path(args.save_responses).write_text(
                    json.dumps([{"key": r["key"], "prompt": r["prompt"], "response": o} for r, o in zip(rows, responses)], ensure_ascii=False, indent=1),
                    encoding="utf-8",
                )
        print(
            f"[{model_id} seed={seed}] strict={sum(strict) / len(strict):.4f} "
            f"loose={sum(loose) / len(loose):.4f} truncated={truncated / len(rows):.4f} "
            f"gen={per_seed_seconds[-1]}s",
            flush=True,
        )
    n_seeds = len(args.seeds)
    per_item = [sum(col[j] for col in per_seed_strict) / n_seeds for j in range(len(rows))]
    strict_accs = [sum(col) / len(rows) for col in per_seed_strict]
    mean_acc = sum(strict_accs) / n_seeds
    std = math.sqrt(sum((x - mean_acc) ** 2 for x in strict_accs) / n_seeds) if n_seeds > 1 else 0.0
    by_type: dict[str, list[int]] = {}
    for r, o in zip(rows, responses_seed0):
        _, flags = _check_prompt(r, o, loose=False)
        for iid, ok in zip(r["instruction_id_list"], flags):
            fam = iid.split(":")[0]
            e = by_type.setdefault(fam, [0, 0])
            e[0] += ok
            e[1] += 1
    del model
    torch.cuda.empty_cache()
    return {
        "model": model_id,
        "n": len(rows),
        "prompt_strict_pct": round(100 * mean_acc, 2),
        "prompt_strict_std_pct": round(100 * std, 2),
        "per_seed_strict_pct": [round(100 * a, 2) for a in strict_accs],
        "per_seed_loose_pct": [round(100 * sum(c) / len(rows), 2) for c in per_seed_loose],
        "mean_truncated_pct": round(100 * sum(per_seed_truncated) / (n_seeds * len(rows)), 2),
        "instruction_by_family_seed0": {
            fam: {"passed": v[0], "n": v[1], "pct": round(100 * v[0] / v[1], 1)} for fam, v in sorted(by_type.items())
        },
        "per_item_strict_fraction": [round(x, 4) for x in per_item],
        "eval_seconds": round(time.time() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="IFEval prompt-level evaluation")
    ap.add_argument("--models", nargs="+", required=True, help="first is the reference (base)")
    ap.add_argument("--limit", type=int, default=0, help="first N prompts; 0 is all")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=56)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--out", default="/tmp/ifeval_eval.json")
    ap.add_argument("--save-responses", default="", help="write the first seed's raw responses to this JSON")
    ap.add_argument("--dev-file", default="", help="score this dev JSONL (allenai/RLVR-IFeval rows) instead of IFEval; used only to pick the epoch")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    args.seeds = seeds

    excluded = 0
    if args.dev_file:
        # Dev rows carry one constraint each; rows our checks cannot score are dropped.
        rows = [
            {"key": i, "prompt": r["prompt"], "instruction_id_list": [r["func_name"]], "kwargs": [r["ground_truth"]], "func_name": r["func_name"], "ground_truth": r["ground_truth"]}
            for i, r in enumerate(json.loads(line) for line in Path(args.dev_file).read_text(encoding="utf-8").splitlines() if line.strip())
            if ifeval_checks.check_rlvr(r["func_name"], r["ground_truth"], "probe text") is not None
        ]
        print(f"dev file {args.dev_file}: {len(rows)} prompts", flush=True)
    else:
        rows, excluded = _load_ifeval(args.limit)
        print(f"google/IFEval: {len(rows)} scored prompts, {excluded} excluded (checks needing nltk punkt or langdetect)", flush=True)

    results = [_score_model(m, rows, args) for m in args.models]
    comparisons = []
    for ref, other in zip(results, results[1:]):
        comp = _paired(ref["per_item_strict_fraction"], other["per_item_strict_fraction"])
        comp = {"base": ref["model"], "trained": other["model"], **comp}
        comparisons.append(comp)
        print(
            f"{ref['model']} -> {other['model']}: {ref['prompt_strict_pct']:.2f}% -> "
            f"{other['prompt_strict_pct']:.2f}% ({comp['diff_points']:+.2f} points, 95% CI "
            f"{comp['ci95_low_points']:+.2f} to {comp['ci95_high_points']:+.2f})",
            flush=True,
        )
    report = {
        "data": "google/IFEval train split (prompt-level, strict and loose)",
        "excluded_ids": sorted(UNSUPPORTED),
        "excluded_prompts": excluded,
        "n": len(rows),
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
