#!/usr/bin/env python3
"""Fast general-capability non-regression check (GSM8K) on Modal H200.

Evaluates a model (HF id or local merged checkpoint) on the first `n` problems of
`openai/gsm8k` (`main`, `test` split) with greedy decoding, exact-matches the final
numeric answer, and writes a JSON report to `/mnt/halo/cfbench/<out>`.

    modal run cfbench/eval_general_modal.py
    modal run cfbench/eval_general_modal.py --model /mnt/halo/checkpoints/cfbench-sft-v4-merged
    modal run cfbench/eval_general_modal.py --n 50 --out gsm8k_nonregression.json
"""

from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("halo-cfbench-eval-general")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    timeout=2 * 3600,
)
def evaluate(
    model: str = "google/gemma-4-26B-A4B-it",
    n: int = 50,
    max_new_tokens: int = 512,
    batch_size: int = 16,
    out: str = "gsm8k_nonregression.json",
) -> dict:
    import json
    import re
    import time

    import torch
    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    number_re = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

    def last_number(text: str) -> str | None:
        matches = number_re.findall(text)
        return matches[-1] if matches else None

    def extract_pred(text: str) -> str | None:
        if "####" in text:
            tail = text.rsplit("####", 1)[-1]
            num = last_number(tail)
            if num is not None:
                return num
        return last_number(text)

    def extract_gold(answer: str) -> str | None:
        if "####" in answer:
            return last_number(answer.rsplit("####", 1)[-1])
        return last_number(answer)

    def answers_match(pred: str | None, gold: str | None) -> bool:
        if pred is None or gold is None:
            return False
        p, g = pred.replace(",", ""), gold.replace(",", "")
        try:
            return float(p) == float(g)
        except ValueError:
            return p == g

    t_start = time.time()
    print(f"Loading openai/gsm8k (main, split='test'), first n={n}...", flush=True)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = [dict(r) for r in ds.select(range(min(n, len(ds))))]
    n_problems = len(rows)
    print(f"Problems: {n_problems}", flush=True)

    prompts = [
        [
            {
                "role": "user",
                "content": (
                    "Solve the following grade school math problem step by step. "
                    "End your response with the final answer on a new line as '#### <number>'.\n\n"
                    f"Question: {row['question']}"
                ),
            }
        ]
        for row in rows
    ]

    t_load = time.time()
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    cfg = AutoConfig.from_pretrained(model)
    archs = getattr(cfg, "architectures", None) or []
    model_cls = AutoModelForCausalLM
    if any("ConditionalGeneration" in a for a in archs):
        try:
            from transformers import AutoModelForImageTextToText

            model_cls = AutoModelForImageTextToText
        except Exception:
            model_cls = AutoModelForCausalLM

    model_name = model
    model = model_cls.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
    )
    model.eval()
    print(f"Model ready ({model_cls.__name__}) in {time.time() - t_load:.1f}s", flush=True)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id
    gen_eos = getattr(model.generation_config, "eos_token_id", None) or eos_id

    gen_kwargs = {
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": pad_id,
        "eos_token_id": gen_eos,
    }

    t_gen = time.time()
    completions: list[str] = []
    for i in range(0, n_problems, batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tok.apply_chat_template(
            chunk,
            add_generation_prompt=True,
            return_tensors="pt",
            padding=True,
            return_dict=True,
        )
        input_ids = enc["input_ids"].to("cuda")
        attn = enc["attention_mask"].to("cuda")
        with torch.inference_mode():
            out_ids = model.generate(input_ids, attention_mask=attn, **gen_kwargs)
        new_toks = out_ids[:, input_ids.shape[1] :]
        completions.extend(tok.batch_decode(new_toks, skip_special_tokens=True))
        torch.cuda.empty_cache()
        print(f"  generated {len(completions)}/{n_problems}", flush=True)
    gen_s = time.time() - t_gen

    t_grade = time.time()
    problems: list[dict] = []
    correct = 0
    for idx, row in enumerate(rows):
        gold = extract_gold(row["answer"])
        pred = extract_pred(completions[idx])
        ok = answers_match(pred, gold)
        correct += int(ok)
        problems.append(
            {
                "idx": idx,
                "gold": gold,
                "pred": pred,
                "correct": ok,
            }
        )
    accuracy = correct / n_problems if n_problems else 0.0
    grade_s = time.time() - t_grade

    report = {
        "model": model_name,
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "test",
        "n_problems": n_problems,
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": n_problems,
        "problems": problems,
        "gen_s": round(gen_s, 1),
        "grade_s": round(grade_s, 1),
        "eval_s": round(time.time() - t_start, 1),
    }

    out_path = out if out.startswith("/") else f"/mnt/halo/cfbench/{out}"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    volume.commit()

    summary = {k: v for k, v in report.items() if k != "problems"}
    print("\n=== GSM8K Non-Regression Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved report to {out_path}", flush=True)
    return report
