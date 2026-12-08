#!/usr/bin/env python3
"""Generate Base vs `sft-v8` completions for the interactive writeup, on the exact eval protocol.

One seed (42), all 56 held-out problems, batch size 8, T=0.6, top_p=0.95, 2048 new tokens, full
20-test grading - the same loop as `cfbench/eval.py`, so the per-problem pass count can be checked
against the stored seed-42 result of each model. The saved JSON keeps every completion; the writeup
embeds a curated subset.

    modal run cfbench/gen_writeup_examples_modal.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("halo-cfbench-writeup-examples")

CFBENCH_DIR = Path(__file__).resolve().parent
CFBENCH_CONTAINER = "/root/cfbench"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_dir(str(CFBENCH_DIR), CFBENCH_CONTAINER)
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

BASE_MODEL = "google/gemma-4-26B-A4B-it"
WINNER = "/mnt/halo/checkpoints/cfbench-sft-v8-merged"
SEED = 42
MAX_NEW_TOKENS = 2048
BATCH_SIZE = 8


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=4 * 3600,
)
def generate(out: str = "/mnt/halo/cfbench/writeup_examples_56.json") -> dict:
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, CFBENCH_CONTAINER)
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from cfbench import verifier

    ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    rows = [dict(row) for row in ds if verifier.is_eligible_row(row, 800, 2400, min_tests=3)]
    rows.sort(key=lambda r: str(r.get("id", "")))
    prompts = [verifier.build_prompt(r) for r in rows]

    results: dict = {
        "protocol": {
            "seed": SEED, "temperature": 0.6, "top_p": 0.95,
            "max_new_tokens": MAX_NEW_TOKENS, "batch_size": BATCH_SIZE,
            "n_problems": len(rows),
            "note": "one seed of the official eval.py loop; per-problem completions are illustrative, the pass count is checkable",
        },
        "problems": [{"id": str(r["id"]), "title": r.get("title"), "rating": int(r["rating"]), "prompt": p[0]["content"]} for r, p in zip(rows, prompts, strict=True)],
        "models": {},
    }

    for model_path, label in ((BASE_MODEL, "base"), (WINNER, "sft-v8")):
        tok = AutoTokenizer.from_pretrained(model_path)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
        )
        model.eval()
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        completions: list[str] = []
        token_counts: list[int] = []
        t0 = time.time()
        for i in range(0, len(rows), BATCH_SIZE):
            chunk = prompts[i : i + BATCH_SIZE]
            enc = tok.apply_chat_template(
                chunk, add_generation_prompt=True, return_tensors="pt", padding=True, return_dict=True
            )
            ids = enc["input_ids"].to("cuda")
            attn = enc["attention_mask"].to("cuda")
            with torch.inference_mode():
                output = model.generate(
                    ids, attention_mask=attn, do_sample=True, max_new_tokens=MAX_NEW_TOKENS,
                    temperature=0.6, top_p=0.95, pad_token_id=tok.pad_token_id,
                    eos_token_id=model.generation_config.eos_token_id or tok.eos_token_id,
                )
            new_toks = output[:, ids.shape[1] :]
            for seq in new_toks:
                token_counts.append(int((seq != tok.pad_token_id).sum().item()) if tok.pad_token_id is not None else int(seq.numel()))
            completions.extend(tok.batch_decode(new_toks, skip_special_tokens=True))
            torch.cuda.empty_cache()

        def grade(idx: int) -> tuple[int, dict]:
            return idx, verifier.grade_completion(
                completions[idx], rows[idx]["official_tests"],
                time_limit=float(rows[idx].get("time_limit") or 2.0), max_tests=20, stop_on_fail=True,
            )

        with ThreadPoolExecutor(max_workers=8) as ex:
            grades = dict(ex.map(grade, range(len(rows))))

        per_problem = []
        for idx, row in enumerate(rows):
            per_problem.append({
                "id": str(row["id"]),
                "completion": completions[idx],
                "gen_tokens": token_counts[idx],
                "grade": grades[idx],
            })
        passed = sum(1 for g in grades.values() if g["passed_all"])
        results["models"][label] = {
            "model": model_path,
            "passed": passed,
            "n": len(rows),
            "gen_s": round(time.time() - t0, 1),
            "per_problem": per_problem,
        }
        print(f"[{label}] {passed}/{len(rows)} passed in {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()

    Path(out).write_text(json.dumps(results) + "\n", encoding="utf-8")
    volume.commit()
    summary = {label: f"{m['passed']}/{m['n']}" for label, m in results["models"].items()}
    print(json.dumps({"out": out, "seed42_pass": summary}), flush=True)
    return {"out": out, "seed42_pass": summary}


@app.local_entrypoint()
def main(out: str = "/mnt/halo/cfbench/writeup_examples_56.json") -> None:
    print(json.dumps(generate.remote(out=out), indent=2))
