#!/usr/bin/env python3
"""Stratified 24-problem base-model probe on open-r1/codeforces (verifiable, test split).

Samples 8 problems from each rating band:
  - 1400..1599
  - 1600..1799
  - 1800..2000
Runs google/gemma-4-26B-A4B-it (enable_thinking=False) ONCE on Modal H200:
  - Greedy T=0.0 (n=1)
  - Sampled T=1.0, top_p=0.95 (n=8)
Grades all completions with pure-Python stdlib verifier and reports exact pass@1,
pass@8, and natural GRPO contrast per rating band.

Run:
    modal run cfbench/probe_modal.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
MAX_NEW_TOKENS = 1536
N_SAMPLES = 8
SEED = 20261205

CFBENCH_LOCAL = Path(__file__).resolve().parent
CFBENCH_CONTAINER = "/root/cfbench"

app = modal.App("halo-cfbench-probe")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_dir(str(CFBENCH_LOCAL), CFBENCH_CONTAINER)
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    timeout=3600,
)
def run_probe() -> dict:
    import random

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from cfbench import verifier

    t_start = time.time()
    print("Loading open-r1/codeforces (verifiable, split='test')...", flush=True)
    ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    print(f"Total test rows: {len(ds)}", flush=True)

    # Audit available eligible counts across rating bands
    bands = [
        ("1200-1399", 1200, 1399),
        ("1400-1599", 1400, 1599),
        ("1600-1799", 1600, 1799),
        ("1800-2000", 1800, 2000),
        ("2001-2400", 2001, 2400),
    ]
    by_band: dict[str, list[dict]] = {name: [] for name, _, _ in bands}
    for row in ds:
        for name, lo, hi in bands:
            if verifier.is_eligible_row(row, lo, hi, min_tests=3):
                by_band[name].append(dict(row))
                break

    band_counts = {k: len(v) for k, v in by_band.items()}
    print(f"Eligible test counts by rating band: {json.dumps(band_counts)}", flush=True)

    # Sample 8 per target band (1400-1599, 1600-1799, 1800-2000) -> 24 problems
    rng = random.Random(SEED)
    probe_rows: list[tuple[str, dict]] = []
    for name in ("1400-1599", "1600-1799", "1800-2000"):
        pool = list(by_band[name])
        rng.shuffle(pool)
        for r in pool[:8]:
            probe_rows.append((name, r))
    print(f"Selected {len(probe_rows)} probe problems", flush=True)

    prompts = [verifier.build_prompt(r) for _, r in probe_rows]

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
    )
    model.eval()
    load_s = round(time.time() - t0, 1)
    print(f"Model loaded in {load_s}s", flush=True)

    # Pass 1: Greedy T=0.0 (batched in chunks of 8)
    t1 = time.time()
    greedy_texts: list[str] = []
    for i in range(0, len(prompts), 8):
        chunk = prompts[i : i + 8]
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
            out = model.generate(
                input_ids,
                attention_mask=attn,
                do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        new_toks = out[:, input_ids.shape[1] :]
        greedy_texts.extend(tok.batch_decode(new_toks, skip_special_tokens=True))
        torch.cuda.empty_cache()
    greedy_s = round(time.time() - t1, 1)
    print(f"Greedy pass ({len(greedy_texts)} seqs) done in {greedy_s}s", flush=True)

    # Pass 2: Sampled T=1.0, n=8 (batched in chunks of 4 prompts = 32 seqs)
    t2 = time.time()
    torch.manual_seed(SEED)
    sampled_texts: list[str] = []
    for i in range(0, len(prompts), 4):
        chunk = prompts[i : i + 4]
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
            out = model.generate(
                input_ids,
                attention_mask=attn,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                num_return_sequences=N_SAMPLES,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        new_toks = out[:, input_ids.shape[1] :]
        sampled_texts.extend(tok.batch_decode(new_toks, skip_special_tokens=True))
        torch.cuda.empty_cache()
        print(f"Sampled chunk {i // 4 + 1}/{(len(prompts) + 3) // 4} done", flush=True)
    sampled_s = round(time.time() - t2, 1)
    print(f"Sampled pass ({len(sampled_texts)} seqs) done in {sampled_s}s", flush=True)

    # Grade all completions in parallel (cap at 12 official tests for fast probe)
    t3 = time.time()
    jobs = []
    for idx, (band, row) in enumerate(probe_rows):
        tests = row["official_tests"][:12]
        tl = float(row.get("time_limit") or 2.0)
        jobs.append(("greedy", idx, 0, greedy_texts[idx], tests, tl))
        group = sampled_texts[idx * N_SAMPLES : (idx + 1) * N_SAMPLES]
        for s_idx, comp in enumerate(group):
            jobs.append(("sampled", idx, s_idx, comp, tests, tl))

    def _grade(job):
        kind, idx, s_idx, comp, tests, tl = job
        res = verifier.grade_completion(comp, tests, time_limit=tl, max_tests=12, stop_on_fail=False)
        return kind, idx, s_idx, res

    greedy_res: dict[int, dict] = {}
    sampled_res: dict[int, list[dict]] = {i: [None] * N_SAMPLES for i in range(len(probe_rows))}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for kind, idx, s_idx, res in ex.map(_grade, jobs):
            if kind == "greedy":
                greedy_res[idx] = res
            else:
                sampled_res[idx][s_idx] = res
    grade_s = round(time.time() - t3, 1)
    print(f"Graded {len(jobs)} completions in {grade_s}s", flush=True)

    # Aggregate overall & per-band stats
    per_task = []
    band_stats: dict[str, dict] = {}
    for name in ("1400-1599", "1600-1799", "1800-2000"):
        band_stats[name] = {"n": 0, "t0_pass": 0, "t1_pass_at_8": 0, "t1_passes": 0, "contrast": 0}

    for idx, (band, row) in enumerate(probe_rows):
        g = greedy_res[idx]
        s_list = sampled_res[idx]
        s_passes = sum(1 for x in s_list if x["passed_all"])
        s_rewards = [x["reward"] for x in s_list]
        has_contrast = (0 < s_passes < N_SAMPLES)
        has_reward_var = len(set(s_rewards)) > 1

        bs = band_stats[band]
        bs["n"] += 1
        bs["t0_pass"] += int(g["passed_all"])
        bs["t1_pass_at_8"] += int(s_passes > 0)
        bs["t1_passes"] += s_passes
        bs["contrast"] += int(has_contrast)

        per_task.append(
            {
                "id": row.get("id"),
                "band": band,
                "rating": row.get("rating"),
                "n_tests": len(row["official_tests"][:12]),
                "t0_passed": g["passed_all"],
                "t0_status": g["status"],
                "t0_reward": g["reward"],
                "t1_passed": s_passes,
                "t1_total": N_SAMPLES,
                "t1_mean_reward": round(sum(s_rewards) / N_SAMPLES, 4),
                "contrast_exact": has_contrast,
                "contrast_reward": has_reward_var,
            }
        )

    n = len(probe_rows)
    summary = {
        "model": MODEL_ID,
        "dataset": "open-r1/codeforces:verifiable:test",
        "eligible_test_counts": band_counts,
        "n_tasks": n,
        "t0_pass_rate": round(sum(1 for x in per_task if x["t0_passed"]) / n, 4),
        "t1_pass_at_1": round(sum(x["t1_passed"] for x in per_task) / (n * N_SAMPLES), 4),
        "t1_pass_at_8": round(sum(1 for x in per_task if x["t1_passed"] > 0) / n, 4),
        "natural_contrast_exact": sum(1 for x in per_task if x["contrast_exact"]),
        "natural_contrast_reward": sum(1 for x in per_task if x["contrast_reward"]),
        "by_band": {
            b: {
                "n": v["n"],
                "t0_pass_rate": round(v["t0_pass"] / v["n"], 4) if v["n"] else 0.0,
                "t1_pass_at_1": round(v["t1_passes"] / (v["n"] * N_SAMPLES), 4) if v["n"] else 0.0,
                "t1_pass_at_8": round(v["t1_pass_at_8"] / v["n"], 4) if v["n"] else 0.0,
                "contrast_exact": v["contrast"],
            }
            for b, v in band_stats.items()
        },
        "timing_s": {"load": load_s, "greedy": greedy_s, "sampled": sampled_s, "grade": grade_s, "total": round(time.time() - t_start, 1)},
        "per_task": per_task,
    }

    out_dir = Path("/mnt/halo/cfbench")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main():
    summary = run_probe.remote()
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, indent=2))
