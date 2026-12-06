#!/usr/bin/env python3
"""Generate and execution-verify concise Python 3 teacher solutions via OpenRouter on Modal (CPU-only).

Run:
    modal run cfbench/gen_openrouter_teacher_modal.py
    modal run cfbench/gen_openrouter_teacher_modal.py --n-problems 200 --teacher-model google/gemini-2.5-flash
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

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
SYSTEM_PROMPT = (
    "You are an expert competitive programmer. For each problem, write:\n"
    "1. A brief 'Approach:' section of at most 5 concise bullet points (under 150 words total) "
    "stating the key observation, algorithm, time/space complexity, and critical edge cases.\n"
    "2. Immediately after, ONE complete, self-contained Python 3 solution inside a single "
    "```python fenced code block using only the Python standard library (stdin/stdout). "
    "Do NOT put problem analysis inside docstrings or long comments in the code. "
    "Keep the entire response concise (under 700 words)."
)
BANDS: list[tuple[str, int, int]] = [
    ("1600-1799", 1600, 1799),
    ("1800-1999", 1800, 1999),
    ("2000-2400", 2000, 2400),
]

CFBENCH_LOCAL = Path(__file__).resolve().parent
CFBENCH_CONTAINER = "/root/cfbench"

app = modal.App("halo-cfbench-openrouter-teacher")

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


def _band_for_rating(rating: int) -> str:
    for name, lo, hi in BANDS:
        if lo <= rating <= hi:
            return name
    return f"other:{rating}"


def _stratified_sample(
    eligible_rows: list[dict[str, Any]],
    n_problems: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically shuffle and sample n_problems roughly evenly across the 3 rating bands."""
    rng = random.Random(seed)
    by_band: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in BANDS}
    other: list[dict[str, Any]] = []

    for row in eligible_rows:
        r = int(row["rating"])
        placed = False
        for name, lo, hi in BANDS:
            if lo <= r <= hi:
                by_band[name].append(row)
                placed = True
                break
        if not placed:
            other.append(row)

    for pool in by_band.values():
        rng.shuffle(pool)
    rng.shuffle(other)

    active_bands = [name for name, _, _ in BANDS if by_band[name]]
    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    if active_bands:
        base_quota = n_problems // len(active_bands)
        rem = n_problems % len(active_bands)
        leftovers: list[dict[str, Any]] = []
        for idx, name in enumerate(active_bands):
            quota = base_quota + (1 if idx < rem else 0)
            pool = by_band[name]
            take = pool[:quota]
            for row in take:
                selected.append(row)
                used_ids.add(str(row.get("id")))
            leftovers.extend(pool[quota:])
        leftovers.extend(other)
        rng.shuffle(leftovers)
    else:
        leftovers = other

    if len(selected) < n_problems:
        for row in leftovers:
            rid = str(row.get("id"))
            if rid in used_ids:
                continue
            selected.append(row)
            used_ids.add(rid)
            if len(selected) >= n_problems:
                break

    rng.shuffle(selected)
    return selected[:n_problems]


def _call_openrouter(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 1536,
    temperature: float = 0.2,
    max_retries: int = 6,
) -> str:
    """Call OpenRouter chat completions via stdlib urllib.request with exponential backoff on 429/5xx."""
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
    ).encode("utf-8")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(OPENROUTER_URL, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"OpenRouter returned no choices: {data}")
            content = (choices[0].get("message") or {}).get("content") or ""
            return content
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code}: {body}")
            if e.code == 429 or 500 <= e.code < 600:
                delay = min(60.0, (2.0 ** attempt) + random.uniform(0.1, 1.0))
                time.sleep(delay)
                continue
            raise last_err from e
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as e:
            last_err = e
            delay = min(60.0, (2.0 ** attempt) + random.uniform(0.1, 1.0))
            time.sleep(delay)

    raise RuntimeError(f"OpenRouter failed after {max_retries} attempts: {last_err}")


@app.function(
    image=image,
    cpu=16,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("openrouter-secret")],
    timeout=3600,
)
def generate_teacher(
    n_problems: int = 200,
    min_rating: int = 1600,
    max_rating: int = 2400,
    teacher_model: str = "google/gemini-2.5-flash",
    seed: int = 20261206,
    out_path: str = "/mnt/halo/cfbench/teacher_hard_train.jsonl",
) -> dict[str, Any]:
    from datasets import load_dataset

    sys.path.insert(0, "/root")
    from cfbench import verifier

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is missing from environment / openrouter-secret")

    t_start = time.time()

    print("Loading open-r1/codeforces (verifiable, split='train')...", flush=True)
    ds = load_dataset("open-r1/codeforces", "verifiable", split="train")
    print(f"Total train rows: {len(ds)}", flush=True)

    eligible: list[dict[str, Any]] = []
    for row in ds:
        if verifier.is_eligible_row(row, min_rating, max_rating, min_tests=3):
            eligible.append(dict(row))

    print(
        f"Eligible train rows in [{min_rating}, {max_rating}]: {len(eligible)}",
        flush=True,
    )

    selected = _stratified_sample(eligible, n_problems=n_problems, seed=seed)
    attempted = len(selected)
    print(f"Selected {attempted} problems for teacher generation ({teacher_model}).", flush=True)

    # 1. Build prompts and call OpenRouter in parallel (max_workers=12)
    user_prompts: list[list[dict[str, str]]] = [verifier.build_prompt(r) for r in selected]
    completions: list[str] = [""] * attempted
    api_errors = 0

    def _gen_one(idx: int) -> tuple[int, str, str | None]:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + user_prompts[idx]
        try:
            comp = _call_openrouter(
                api_key=api_key,
                model=teacher_model,
                messages=msgs,
                max_tokens=1536,
                temperature=0.2,
            )
            return idx, comp, None
        except Exception as exc:
            return idx, "", str(exc)

    t_gen = time.time()
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(_gen_one, i) for i in range(attempted)]
        done_cnt = 0
        for fut in as_completed(futures):
            idx, comp, err = fut.result()
            completions[idx] = comp
            if err:
                api_errors += 1
                print(f"[warn] API error on idx={idx} id={selected[idx].get('id')}: {err}", flush=True)
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == attempted:
                print(f"OpenRouter progress: {done_cnt}/{attempted} (errors={api_errors})", flush=True)
    print(f"Generation finished in {time.time() - t_gen:.1f}s (api_errors={api_errors}).", flush=True)

    # 2. Grade all teacher completions in parallel (max_workers=16)
    def _grade_one(idx: int) -> tuple[int, dict[str, Any]]:
        row = selected[idx]
        comp = completions[idx]
        tl = min(float(row.get("time_limit") or 2.0), 2.0)
        res = verifier.grade_completion(
            comp,
            row["official_tests"][:12],
            time_limit=tl,
            max_tests=12,
            stop_on_fail=True,
        )
        return idx, res

    t_grade = time.time()
    grades: list[dict[str, Any]] = [{} for _ in range(attempted)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(_grade_one, i) for i in range(attempted)]
        done_cnt = 0
        for fut in as_completed(futures):
            idx, res = fut.result()
            grades[idx] = res
            done_cnt += 1
            if done_cnt % 50 == 0 or done_cnt == attempted:
                print(f"Grading progress: {done_cnt}/{attempted}", flush=True)
    print(f"Grading finished in {time.time() - t_grade:.1f}s.", flush=True)

    # 3. Filter to 100% passing AND concise (len(comp) <= 4500), write JSONL
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    by_band_stats: dict[str, dict[str, Any]] = {}
    verified_rows: list[dict[str, Any]] = []
    dropped_too_long = 0

    for idx, row in enumerate(selected):
        band = _band_for_rating(int(row["rating"]))
        bstat = by_band_stats.setdefault(band, {"attempted": 0, "verified_passed": 0})
        bstat["attempted"] += 1

        comp = completions[idx].strip()
        grade = grades[idx]
        if not grade.get("passed_all"):
            continue
        if len(comp) > 3600:
            dropped_too_long += 1
            continue

        code = verifier.extract_python(comp)
        if not code:
            continue

        bstat["verified_passed"] += 1
        verified_rows.append(
            {
                "id": row.get("id"),
                "rating": int(row["rating"]),
                "teacher_model": teacher_model,
                "prompt": user_prompts[idx],
                "completion": comp,
                "n_tests_passed": int(grade["passed"]),
            }
        )

    with out_file.open("w", encoding="utf-8") as f:
        for item in verified_rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    volume.commit()

    for bstat in by_band_stats.values():
        att = bstat["attempted"]
        pas = bstat["verified_passed"]
        bstat["pass_rate"] = round(pas / att, 4) if att else 0.0

    verified_passed = len(verified_rows)
    elapsed_s = round(time.time() - t_start, 1)
    summary: dict[str, Any] = {
        "attempted": attempted,
        "verified_passed": verified_passed,
        "pass_rate": round(verified_passed / attempted, 4) if attempted else 0.0,
        "dropped_too_long": dropped_too_long,
        "api_errors": api_errors,
        "by_band": by_band_stats,
        "teacher_model": teacher_model,
        "out_path": str(out_file),
        "elapsed_s": elapsed_s,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    n_problems: int = 200,
    min_rating: int = 1600,
    max_rating: int = 2400,
    teacher_model: str = "google/gemini-2.5-flash",
    seed: int = 20261206,
    out_path: str = "/mnt/halo/cfbench/teacher_hard_train.jsonl",
) -> None:
    summary = generate_teacher.remote(
        n_problems=n_problems,
        min_rating=min_rating,
        max_rating=max_rating,
        teacher_model=teacher_model,
        seed=seed,
        out_path=out_path,
    )
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
