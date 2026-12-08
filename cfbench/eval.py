#!/usr/bin/env python3
"""Self-contained judge-facing Codeforces evaluation script.

Runs cleanly inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with NO tokens
and NO package installs (Python stdlib + torch, transformers, datasets, and
optionally peft when --adapter is provided).

Every conversation is rendered through the release's own harmony chat template, whose
generation prompt appends `<|start|>assistant`; `--reasoning-effort` fills the system turn's
`Reasoning:` line so the base and the trained model are scored under the same rendering.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfbench import verifier

RATING_BANDS: list[tuple[str, int, int]] = [
    ("800-1199", 800, 1199),
    ("1200-1599", 1200, 1599),
    ("1600-1999", 1600, 1999),
    ("2000-2400", 2000, 2400),
]


def _parse_seeds(raw: str) -> list[int]:
    seeds = [int(s.strip()) for s in raw.split(",") if s.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    return seeds


def _render_prompt(tok: Any, messages: list[dict[str, str]], reasoning_effort: str, assistant_turn_prefix: str) -> str:
    """One conversation as the text the model generates from: the template's own render, plus the assistant turn's
    opening marker, which this template leaves to the caller."""
    template_kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **template_kwargs
    ) + assistant_turn_prefix


def _count_gen_tokens(seq: Any, eos_id: int | None, pad_id: int | None) -> int:
    if pad_id is not None and pad_id != eos_id:
        return int((seq != pad_id).sum().item())
    if eos_id is not None:
        eos_pos = (seq == eos_id).nonzero(as_tuple=True)[0]
        return int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else int(seq.numel())
    return int(seq.numel())


def _grade_job(job: tuple[int, str, list[dict[str, str]], float, int]) -> tuple[int, dict[str, Any]]:
    idx, comp, tests, time_limit, max_tests = job
    res = verifier.grade_completion(
        comp,
        tests,
        time_limit=time_limit,
        max_tests=max_tests,
        stop_on_fail=True,
    )
    return idx, res


def main() -> int:
    ap = argparse.ArgumentParser(description="Judge-facing Codeforces evaluation")
    ap.add_argument("--model", default="openai/gpt-oss-20b", help="HF model ID or local path")
    ap.add_argument("--adapter", default="", help="Optional HF repo or local path to LoRA adapter")
    ap.add_argument("--min-rating", type=int, default=800)
    ap.add_argument("--max-rating", type=int, default=2400)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seeds", default="42,43,44", help="Comma-separated random seeds")
    ap.add_argument("--max-tests", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--attn-implementation",
        default="eager",
        help="Transformers refuses sdpa for GptOss in this pin; eager is the stock path it accepts.",
    )
    ap.add_argument(
        "--reasoning-effort",
        default="medium",
        help="Harmony template value for the system turn's Reasoning line; empty keeps the template default.",
    )
    ap.add_argument(
        "--assistant-turn-prefix",
        default="",
        help="Text appended after the rendered conversation; empty keeps the template's own generation prompt.",
    )
    ap.add_argument(
        "--ref-path",
        default="",
        help="Score these problem rows instead of the held-out test split; empty keeps the judged split.",
    )
    ap.add_argument("--out", default="/tmp/cfbench_eval_results.json")
    args = ap.parse_args()

    seeds = _parse_seeds(args.seeds)

    import torch
    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    print("Loading open-r1/codeforces (verifiable, split='test')...", flush=True)
    if args.ref_path:
        # A local split (`val_200`): the same rows in the same shape, so the grader and the bands
        # read them exactly as they read the judged split.
        print(f"Loading reference rows from {args.ref_path}...", flush=True)
        source = [json.loads(line) for line in Path(args.ref_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        source = list(load_dataset("open-r1/codeforces", "verifiable", split="test"))
    rows = [
        dict(row)
        for row in source
        if verifier.is_eligible_row(row, args.min_rating, args.max_rating, min_tests=3)
    ]
    rows.sort(key=lambda r: str(r.get("id", "")))
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise RuntimeError("No eligible Codeforces problems found for the given filters.")
    print(f"Eligible problems: {len(rows)} (rating {args.min_rating}-{args.max_rating})", flush=True)

    prompts = [verifier.build_prompt(r) for r in rows]

    t_load = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    cfg = AutoConfig.from_pretrained(args.model)
    archs = getattr(cfg, "architectures", None) or []
    model_cls = AutoModelForCausalLM
    if any("ConditionalGeneration" in a for a in archs):
        try:
            from transformers import AutoModelForImageTextToText
            model_cls = AutoModelForImageTextToText
        except Exception:
            model_cls = AutoModelForCausalLM

    model = model_cls.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        device_map="cuda",
    )
    if args.adapter:
        from peft import PeftModel

        print(f"Loading and merging LoRA adapter: {args.adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.eval()
    print(f"Model ready ({model_cls.__name__}) in {time.time() - t_load:.1f}s", flush=True)

    prompts = [
        _render_prompt(tok, messages, args.reasoning_effort, args.assistant_turn_prefix) for messages in prompts
    ]
    print(f"Rendered prompt 0 tail: {prompts[0][-160:]!r}", flush=True)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id
    gen_eos = getattr(model.generation_config, "eos_token_id", None) or eos_id

    gen_kwargs: dict[str, Any] = {
        "do_sample": args.temperature > 0,
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": pad_id,
        "eos_token_id": gen_eos,
    }
    if args.temperature > 0:
        gen_kwargs["temperature"] = args.temperature
        if args.top_p > 0:
            gen_kwargs["top_p"] = args.top_p

    per_seed: list[dict[str, Any]] = []
    n_problems = len(rows)

    for seed in seeds:
        t_seed = time.time()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        completions: list[str] = []
        gen_token_counts: list[int] = []

        for i in range(0, n_problems, args.batch_size):
            chunk = prompts[i : i + args.batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True)
            input_ids = enc["input_ids"].to("cuda")
            attn = enc["attention_mask"].to("cuda")
            with torch.inference_mode():
                out = model.generate(input_ids, attention_mask=attn, **gen_kwargs)
            new_toks = out[:, input_ids.shape[1] :]
            for seq in new_toks:
                gen_token_counts.append(_count_gen_tokens(seq, eos_id, tok.pad_token_id))
            completions.extend(tok.batch_decode(new_toks, skip_special_tokens=True))
            torch.cuda.empty_cache()

        gen_s = time.time() - t_seed
        t_grade = time.time()

        jobs = [
            (
                idx,
                completions[idx],
                rows[idx]["official_tests"],
                float(rows[idx].get("time_limit") or 2.0),
                args.max_tests,
            )
            for idx in range(n_problems)
        ]
        results: list[dict[str, Any]] = [{}] * n_problems
        with ThreadPoolExecutor(max_workers=8) as ex:
            for idx, res in ex.map(_grade_job, jobs):
                results[idx] = res

        grade_s = time.time() - t_grade
        passed_count = sum(1 for r in results if r["passed_all"])
        no_code_count = sum(1 for r in results if r["status"] == "no_code")
        pass_rate = passed_count / n_problems
        no_code_rate = no_code_count / n_problems
        mean_gen_tokens = sum(gen_token_counts) / n_problems

        by_band: dict[str, dict[str, Any]] = {}
        for band_name, lo, hi in RATING_BANDS:
            band_indices = [idx for idx, row in enumerate(rows) if lo <= int(row["rating"]) <= hi]
            if band_indices:
                b_passed = sum(1 for idx in band_indices if results[idx]["passed_all"])
                by_band[band_name] = {
                    "n": len(band_indices),
                    "passed": b_passed,
                    "pass_rate": round(b_passed / len(band_indices), 4),
                }
            else:
                by_band[band_name] = {"n": 0, "passed": 0, "pass_rate": None}

        seed_entry = {
            "seed": seed,
            "n_problems": n_problems,
            "passed": passed_count,
            "pass_rate": round(pass_rate, 4),
            "no_code_rate": round(no_code_rate, 4),
            "mean_gen_tokens": round(mean_gen_tokens, 1),
            "by_band": by_band,
            "gen_s": round(gen_s, 1),
            "grade_s": round(grade_s, 1),
        }
        per_seed.append(seed_entry)
        print(
            f"[seed={seed}] pass_rate={pass_rate:.4f} ({passed_count}/{n_problems}) "
            f"no_code={no_code_rate:.4f} mean_toks={mean_gen_tokens:.1f} "
            f"gen={gen_s:.1f}s grade={grade_s:.1f}s",
            flush=True,
        )

    pass_rates = [s["pass_rate"] for s in per_seed]
    no_code_rates = [s["no_code_rate"] for s in per_seed]
    mean_pass_rate = sum(pass_rates) / len(pass_rates)
    std_pass_rate = math.sqrt(sum((x - mean_pass_rate) ** 2 for x in pass_rates) / len(pass_rates))
    mean_no_code_rate = sum(no_code_rates) / len(no_code_rates)

    by_band_mean: dict[str, dict[str, Any]] = {}
    for band_name, _, _ in RATING_BANDS:
        vals = [
            s["by_band"][band_name]["pass_rate"]
            for s in per_seed
            if s["by_band"][band_name]["pass_rate"] is not None
        ]
        if vals:
            b_mean = sum(vals) / len(vals)
            b_std = math.sqrt(sum((v - b_mean) ** 2 for v in vals) / len(vals))
            by_band_mean[band_name] = {
                "n": per_seed[0]["by_band"][band_name]["n"],
                "mean_pass_rate": round(b_mean, 4),
                "std_pass_rate": round(b_std, 4),
            }
        else:
            by_band_mean[band_name] = {"n": 0, "mean_pass_rate": None, "std_pass_rate": None}

    report = {
        "model": args.model,
        "adapter": args.adapter or None,
        "reasoning_effort": args.reasoning_effort or "template-default",
        "assistant_turn_prefix": args.assistant_turn_prefix,
        "attn_implementation": args.attn_implementation,
        "n_problems": n_problems,
        "min_rating": args.min_rating,
        "max_rating": args.max_rating,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tests": args.max_tests,
        "seeds": seeds,
        "mean_pass_rate": round(mean_pass_rate, 4),
        "std_pass_rate": round(std_pass_rate, 4),
        "mean_no_code_rate": round(mean_no_code_rate, 4),
        "by_band_mean": by_band_mean,
        "per_seed": per_seed,
        "eval_s": round(time.time() - t_start, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== Codeforces Eval Summary ===", flush=True)
    print(f"model: {args.model}" + (f" (+ {args.adapter})" if args.adapter else ""), flush=True)
    print(f"problems: {n_problems} | seeds: {seeds}", flush=True)
    print(
        f"mean_pass_rate: {report['mean_pass_rate']:.4f} +/- {report['std_pass_rate']:.4f} | "
        f"mean_no_code_rate: {report['mean_no_code_rate']:.4f}",
        flush=True,
    )
    for band_name, stats in by_band_mean.items():
        if stats["n"] > 0:
            print(
                f"  {band_name} (n={stats['n']}): "
                f"{stats['mean_pass_rate']:.4f} +/- {stats['std_pass_rate']:.4f}",
                flush=True,
            )
    print(f"Saved report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
