#!/usr/bin/env python3
"""Generate and grade on-policy Codeforces rollouts for Qwen3-1.7B inside halo:hopper-1.3.0 on Brev H200."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfbench import verifier


def _parse_bands(spec: str) -> list[tuple[str, int, int, int]]:
    out: list[tuple[str, int, int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        rng, count_s = part.split(":", 1)
        lo_s, hi_s = rng.split("-", 1)
        out.append((f"{lo_s}-{hi_s}", int(lo_s), int(hi_s), int(count_s)))
    return out


def _norm_sha1(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def _prompt_text(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(m.get("content", "") for m in messages if m.get("role") in ("system", "user"))


def _grade_job(job: tuple[int, int, str, list[dict[str, Any]], float, int]) -> tuple[int, int, dict[str, Any]]:
    p_idx, s_idx, comp, tests, time_limit, max_tests = job
    res = verifier.grade_completion(comp, tests, time_limit=time_limit, max_tests=max_tests, stop_on_fail=True)
    return p_idx, s_idx, res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--bands", default="800-1199:200,1200-1499:150,1500-1799:100,1800-2000:50")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tests", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--enable-thinking", default="false", choices=["auto", "true", "false"])
    ap.add_argument("--rollout-hint", default="", help="Optional hint appended to user prompt during generation only")
    ap.add_argument("--exclude-jsonl", default="", help="Optional val_200.jsonl path to exclude")
    ap.add_argument("--out", default="/data/rollouts_qwen3_r1.jsonl")
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    bands = _parse_bands(args.bands)

    excluded_ids: set[str] = set()
    excluded_sha1: set[str] = set()

    # Always exclude held-out test_56
    test_ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    for row in test_ds:
        excluded_ids.add(str(row.get("id", "")))
        excluded_sha1.add(_norm_sha1(_prompt_text(verifier.build_prompt(dict(row)))))

    if args.exclude_jsonl and Path(args.exclude_jsonl).exists():
        for line in Path(args.exclude_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("id"):
                excluded_ids.add(str(obj["id"]))
            msgs = obj.get("messages") or obj.get("prompt") or []
            if isinstance(msgs, list) and msgs:
                excluded_sha1.add(_norm_sha1(_prompt_text(msgs)))
    print(f"Excluded {len(excluded_ids)} ids / {len(excluded_sha1)} prompt hashes", flush=True)

    train_ds = load_dataset("open-r1/codeforces", "verifiable", split="train")
    by_band: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _, _ in bands}
    for row in train_ds:
        r = dict(row)
        pid = str(r.get("id", ""))
        if pid in excluded_ids:
            continue
        for name, lo, hi, _ in bands:
            if verifier.is_eligible_row(r, lo, hi, min_tests=3):
                p_hash = _norm_sha1(_prompt_text(verifier.build_prompt(r)))
                if p_hash not in excluded_sha1:
                    by_band[name].append(r)
                break

    rng = random.Random(args.seed)
    selected: list[tuple[str, dict[str, Any]]] = []
    for name, _, _, count in bands:
        pool = list(by_band[name])
        rng.shuffle(pool)
        take = pool[:count]
        print(f"Band {name}: eligible={len(pool)}, selected={len(take)}", flush=True)
        for r in take:
            selected.append((name, r))

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
    )
    model.eval()

    prompts_msgs = [verifier.build_prompt(r) for _, r in selected]
    gen_msgs = prompts_msgs
    if args.rollout_hint:
        gen_msgs = [
            [{"role": m["role"], "content": m["content"] + "\n\n" + args.rollout_hint} if m["role"] == "user" else m for m in msgs]
            for msgs in prompts_msgs
        ]
    tpl_kwargs: dict[str, Any] = {}
    if args.enable_thinking in ("true", "false"):
        tpl_kwargs["enable_thinking"] = args.enable_thinking == "true"
    rendered = [
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **tpl_kwargs)
        for m in gen_msgs
    ]

    # Expand k times per problem
    flat_prompts: list[str] = []
    flat_meta: list[tuple[int, int]] = []
    for p_idx, txt in enumerate(rendered):
        for s_idx in range(args.k):
            flat_prompts.append(txt)
            flat_meta.append((p_idx, s_idx))

    print(f"Generating {len(flat_prompts)} completions (batch_size={args.batch_size})...", flush=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = getattr(model.generation_config, "eos_token_id", None) or tok.eos_token_id

    completions_by_prob: list[list[str]] = [[""] * args.k for _ in selected]
    for i in range(0, len(flat_prompts), args.batch_size):
        chunk = flat_prompts[i : i + args.batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048)
        input_ids = enc["input_ids"].to("cuda")
        attn = enc["attention_mask"].to("cuda")
        with torch.inference_mode():
            out = model.generate(
                input_ids,
                attention_mask=attn,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        new_toks = out[:, input_ids.shape[1] :]
        texts = tok.batch_decode(new_toks, skip_special_tokens=True)
        for j, txt in enumerate(texts):
            p_idx, s_idx = flat_meta[i + j]
            completions_by_prob[p_idx][s_idx] = txt
        print(f"  generated {min(i + args.batch_size, len(flat_prompts))}/{len(flat_prompts)} in {time.time() - t0:.1f}s", flush=True)

    print("Grading completions...", flush=True)
    jobs = []
    for p_idx, (_, r) in enumerate(selected):
        tests = r["official_tests"]
        tl = float(r.get("time_limit") or 2.0)
        for s_idx in range(args.k):
            jobs.append((p_idx, s_idx, completions_by_prob[p_idx][s_idx], tests, tl, args.max_tests))

    grades: list[list[dict[str, Any]]] = [[{}] * args.k for _ in selected]
    with ThreadPoolExecutor(max_workers=16) as ex:
        for p_idx, s_idx, res in ex.map(_grade_job, jobs):
            grades[p_idx][s_idx] = res

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_pass = 0
    probs_with_pass = 0
    with out_path.open("w", encoding="utf-8") as f:
        for p_idx, (band_name, r) in enumerate(selected):
            n_pass = sum(1 for g in grades[p_idx] if g.get("passed_all"))
            total_pass += n_pass
            if n_pass > 0:
                probs_with_pass += 1
            rec = {
                "id": str(r.get("id", "")),
                "rating": int(r.get("rating") or 0),
                "band": band_name,
                "prompt": prompts_msgs[p_idx],
                "completions": completions_by_prob[p_idx],
                "grades": grades[p_idx],
                "n_pass": n_pass,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"Done in {time.time() - t0:.1f}s: {probs_with_pass}/{len(selected)} problems had >=1 pass, "
        f"{total_pass}/{len(flat_prompts)} total passing completions -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
