#!/usr/bin/env python3
"""Generate and execution-verify compact-reasoning Python 3 solutions via Mistral API on Modal (CPU-only).

Generates concise, structured reasoning (<= 6 short lines of approach/complexity) followed by
clean runnable Python 3 code for hard open-r1/codeforces train problems (1200-2200),
verified against official tests with cfbench/verifier.py.

Run:
    modal run cfbench/gen_mistral_teacher_modal.py --n-problems 500 --teacher-model mistral-large-4
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal

CFBENCH_LOCAL = Path(__file__).resolve().parent
CFBENCH_CONTAINER = "/root/cfbench"
MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"

SYSTEM_PROMPT = (
    "You are an expert competitive programmer. For each problem, write:\n"
    "1. A brief 'Approach:' section of at most 5 concise bullet points (under 150 words total) "
    "stating the key observation, algorithm, time/space complexity, and critical edge cases.\n"
    "2. Immediately after, ONE complete, self-contained Python 3 solution inside a single "
    "```python fenced code block using only the Python standard library (stdin/stdout). "
    "Do NOT put problem analysis inside docstrings or long comments in the code. "
    "Keep the entire response concise (under 700 words)."
)

app = modal.App("halo-cfbench-mistral-teacher")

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
    .add_local_dir(str(CFBENCH_LOCAL), CFBENCH_CONTAINER)
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _stratified_sample(
    rows: list[dict[str, Any]],
    n_problems: int,
    seed: int,
) -> list[tuple[str, dict[str, Any]]]:
    bands = [
        ("1200-1499", 1200, 1499),
        ("1500-1799", 1500, 1799),
        ("1800-1999", 1800, 1999),
        ("2000-2400", 2000, 2400),
    ]
    by_band: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in bands}
    for row in rows:
        rating = int(row["rating"])
        for name, lo, hi in bands:
            if lo <= rating <= hi:
                by_band[name].append(row)
                break

    rng = random.Random(seed)
    for pool in by_band.values():
        rng.shuffle(pool)

    base_quota = n_problems // len(bands)
    rem = n_problems % len(bands)
    selected: list[tuple[str, dict[str, Any]]] = []
    leftovers: list[tuple[str, dict[str, Any]]] = []

    for idx, (name, _, _) in enumerate(bands):
        quota = base_quota + (1 if idx < rem else 0)
        pool = by_band[name]
        for r in pool[:quota]:
            selected.append((name, r))
        for r in pool[quota:]:
            leftovers.append((name, r))

    if len(selected) < n_problems and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: n_problems - len(selected)])

    return selected


def _call_mistral(
    messages: list[dict[str, str]],
    teacher_model: str,
    api_key: str,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    max_retries: int = 5,
) -> tuple[str | None, str | None]:
    payload = json.dumps(
        {
            "model": teacher_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
    ).encode("utf-8")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err = "unknown_error"
    for attempt in range(max_retries):
        req = urllib.request.Request(MISTRAL_URL, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            if not choices:
                return None, "empty_choices"
            content = (choices[0].get("message") or {}).get("content")
            if isinstance(content, list):
                text_parts = [
                    str(blk.get("text", ""))
                    for blk in content
                    if isinstance(blk, dict) and blk.get("type") == "text"
                ]
                content = "\n".join(p for p in text_parts if p).strip()
            if not content:
                return None, "empty_content"
            return str(content), None
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:250]
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(min(2.0 * (2**attempt) + random.uniform(0.0, 0.5), 25.0))
                continue
            return None, last_err
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt + 1 < max_retries:
                time.sleep(min(2.0 * (2**attempt), 20.0))
                continue
            return None, last_err
    return None, last_err


@app.function(
    image=image,
    cpu=16,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("mistral-secret")],
    timeout=3600,
)
def generate_teacher(
    n_problems: int = 500,
    min_rating: int = 1200,
    max_rating: int = 2200,
    teacher_model: str = "mistral-large-4",
    seed: int = 20261208,
    out_path: str = "/mnt/halo/cfbench/teacher_mistral_compact_train.jsonl",
) -> dict[str, Any]:
    from datasets import load_dataset

    sys.path.insert(0, "/root")
    from cfbench import verifier

    api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("MISTRAL_API_KEY is not set in mistral-secret")

    t_start = time.time()
    print("Loading open-r1/codeforces (verifiable, split='train')...", flush=True)
    ds = load_dataset("open-r1/codeforces", "verifiable", split="train")
    eligible = [dict(r) for r in ds if verifier.is_eligible_row(r, min_rating, max_rating, min_tests=3)]
    print(f"Eligible train rows in [{min_rating}, {max_rating}]: {len(eligible)}", flush=True)

    selected = _stratified_sample(eligible, n_problems=n_problems, seed=seed)
    print(f"Selected {len(selected)} problems for Mistral teacher ({teacher_model}).", flush=True)

    # 1. Generate via Mistral API in parallel
    t_gen0 = time.time()
    completions: list[str | None] = [None] * len(selected)
    api_errors = 0

    def _gen_one(idx: int) -> tuple[int, str | None, str | None]:
        _, row = selected[idx]
        user_msgs = verifier.build_prompt(row)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + user_msgs
        text, err = _call_mistral(msgs, teacher_model=teacher_model, api_key=api_key)
        return idx, text, err

    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_gen_one, i) for i in range(len(selected))]
        done_n = 0
        for fut in as_completed(futs):
            idx, text, err = fut.result()
            completions[idx] = text
            if err:
                api_errors += 1
                if api_errors <= 10:
                    print(f"[warn] API error on idx={idx} id={selected[idx][1].get('id')}: {err}", flush=True)
            done_n += 1
            if done_n % 50 == 0 or done_n == len(selected):
                print(f"Mistral progress: {done_n}/{len(selected)} (errors={api_errors})", flush=True)
    gen_s = round(time.time() - t_gen0, 1)
    print(f"Mistral generation finished in {gen_s}s (api_errors={api_errors}).", flush=True)

    # 2. Grade all completions in parallel
    t_grade0 = time.time()

    def _grade_one(idx: int) -> tuple[int, dict[str, Any]]:
        _, row = selected[idx]
        comp = completions[idx] or ""
        tests = (row.get("official_tests") or [])[:12]
        tl = min(float(row.get("time_limit") or 2.0), 2.0)
        res = verifier.grade_completion(comp, tests, time_limit=tl, max_tests=12, stop_on_fail=True)
        return idx, res

    grades: list[dict[str, Any]] = [{} for _ in range(len(selected))]
    with ThreadPoolExecutor(max_workers=16) as ex:
        for idx, res in ex.map(_grade_one, range(len(selected))):
            grades[idx] = res
    grade_s = round(time.time() - t_grade0, 1)
    print(f"Graded {len(selected)} completions in {grade_s}s.", flush=True)

    # 3. Filter to passing AND concise (<= 4500 chars) and write JSONL
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    by_band: dict[str, dict[str, int]] = {}
    verified_passed = 0
    dropped_too_long = 0

    with out_file.open("w", encoding="utf-8") as f_out:
        for idx, (band, row) in enumerate(selected):
            bs = by_band.setdefault(band, {"attempted": 0, "verified_passed": 0})
            bs["attempted"] += 1
            comp = (completions[idx] or "").strip()
            g = grades[idx]
            if not g.get("passed_all"):
                continue
            if len(comp) > 3600:
                dropped_too_long += 1
                continue
            code = verifier.extract_python(comp)
            if not code:
                continue
            verified_passed += 1
            bs["verified_passed"] += 1
            rec = {
                "id": row.get("id"),
                "rating": int(row["rating"]),
                "band": band,
                "teacher_model": teacher_model,
                "prompt": verifier.build_prompt(row),
                "completion": comp,  # keeps the concise Approach bullets + ```python code!
                "n_tests_passed": int(g["passed"]),
            }
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    volume.commit()
    summary = {
        "attempted": len(selected),
        "verified_passed": verified_passed,
        "pass_rate": round(verified_passed / len(selected), 4) if selected else 0.0,
        "dropped_too_long": dropped_too_long,
        "api_errors": api_errors,
        "by_band": {
            b: {
                "attempted": v["attempted"],
                "verified_passed": v["verified_passed"],
                "pass_rate": round(v["verified_passed"] / v["attempted"], 4) if v["attempted"] else 0.0,
            }
            for b, v in sorted(by_band.items())
        },
        "teacher_model": teacher_model,
        "out_path": out_path,
        "timing_s": {"gen": gen_s, "grade": grade_s, "total": round(time.time() - t_start, 1)},
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    n_problems: int = 500,
    min_rating: int = 1200,
    max_rating: int = 2200,
    teacher_model: str = "mistral-large-4",
    seed: int = 20261208,
    out_path: str = "/mnt/halo/cfbench/teacher_mistral_compact_train.jsonl",
) -> None:
    res = generate_teacher.remote(
        n_problems=n_problems,
        min_rating=min_rating,
        max_rating=max_rating,
        teacher_model=teacher_model,
        seed=seed,
        out_path=out_path,
    )
    print("\n=== MISTRAL TEACHER SUMMARY ===")
    print(json.dumps(res, indent=2))
