#!/usr/bin/env python3
"""Scaled, resumable on-policy rollout fan-out (`r5`) over the unseen `1200-2400` training pool.

Runs `cfbench-sft-v7-merged` on one H200 with vLLM at `k` samples per problem and grades every
completion at full 20-test depth. Problems this project has already generated data for are excluded
by id, together with `val_200` and the 56 held-out test problems, so `r5` can only add problems the
model has never been trained or selected on.

Generation runs in chunks so a killed container keeps what it already graded: each chunk appends to
`rollouts_r5.jsonl`, commits the Volume, and a rerun skips the problems already present.

`cfbench/gen_rollouts_modal.py` stays as it is: it produced `r1-r4` and the manifest names it in
`dataset_code`, so the scaled path lives here instead.

Usage:
    modal run cfbench/gen_rollouts_scale_modal.py
    modal run cfbench/gen_rollouts_scale_modal.py --model-path /mnt/halo/checkpoints/cfbench-sft-v7-merged --n-samples 8
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfbench import verifier

CFBENCH_LOCAL = Path(__file__).resolve().parent

DATASET = "open-r1/codeforces"
CONFIG = "verifiable"
SPLIT = "train"

CFBENCH_DIR = "/mnt/halo/cfbench"
MAX_MODEL_LEN = 12288
MAX_PROMPT_TOKENS = MAX_MODEL_LEN - 2048 - 64
TEMPLATE_TAIL = "<|channel>thought\n<channel|>"

DEFAULT_MODEL_PATH = "/mnt/halo/checkpoints/cfbench-sft-v7-merged"
DEFAULT_TAG = "r5"
BANDS: list[tuple[int, int]] = [(1200, 1599), (1600, 1999), (2000, 2400)]

# Anything matching these already holds problems this project trained or selected on.
EXCLUDE_GLOBS = ("val_200*.jsonl", "sft_sft-*.jsonl", "rollouts_*.jsonl", "grpo_*.jsonl", "teacher_*.jsonl")

app = modal.App("halo-cfbench-rollouts-scale")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        f"ln -sf $(which python3) /usr/local/bin/python && python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets"
    )
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
    .add_local_dir(str(CFBENCH_LOCAL), "/root/cfbench")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _band_of(rating: int) -> str:
    for lo, hi in BANDS:
        if lo <= rating <= hi:
            return f"{lo}-{hi}"
    return "out-of-band"


def _grade_job(job: tuple[int, str, list[dict], float, int]) -> tuple[int, dict]:
    """Grade one completion at full test depth; the index comes back so results stay row-aligned."""
    idx, comp, tests, time_limit, n_tests = job
    return idx, verifier.grade_completion(
        comp, tests, time_limit=time_limit, max_tests=n_tests, stop_on_fail=True
    )


def _done_ids(tag: str) -> set[str]:
    """Problems already written for this tag, so a rerun resumes instead of repeating work."""
    path = Path(CFBENCH_DIR) / f"rollouts_{tag}.jsonl"
    if not path.exists():
        return set()
    done: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            done.add(str(json.loads(line).get("id") or ""))
        except json.JSONDecodeError:
            continue
    return done


@app.function(
    image=image,
    gpu="H200",
    cpu=32,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=6 * 3600,
)
def fan_out(
    model_path: str = DEFAULT_MODEL_PATH,
    tag: str = DEFAULT_TAG,
    n_samples: int = 8,
    temperature: float = 1.0,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    max_tests: int = 20,
    chunk: int = 80,
    seed: int = 20261207,
    grade_workers: int = 64,
    limit: int = 0,
) -> dict:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t_start = time.time()
    volume.reload()
    out_path = Path(CFBENCH_DIR) / f"rollouts_{tag}.jsonl"

    # ---- the unseen pool: eligible 1200-2400 train rows nothing has touched yet -----------------
    used_ids: set[str] = set()
    for pattern in EXCLUDE_GLOBS:
        for path in sorted(Path(CFBENCH_DIR).glob(pattern)):
            if path.name == out_path.name:
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                problem_id = str(row.get("id") or "")
                if problem_id:
                    used_ids.add(problem_id)

    test_ds = load_dataset(DATASET, CONFIG, split="test")
    test_ids = {
        str(r.get("id") or "")
        for r in test_ds
        if verifier.is_eligible_row(r, 800, 2400, min_tests=3)
    }

    train_ds = load_dataset(DATASET, CONFIG, split=SPLIT)
    pool: list[dict] = []
    for row in train_ds:
        rating = row.get("rating")
        if rating is None:
            continue
        try:
            value = int(rating)
        except (TypeError, ValueError):
            continue
        if not any(lo <= value <= hi for lo, hi in BANDS):
            continue
        if not verifier.is_eligible_row(row, 1200, 2400, min_tests=3):
            continue
        problem_id = str(row.get("id") or "")
        if not problem_id or problem_id in used_ids or problem_id in test_ids:
            continue
        pool.append(dict(row))
    pool.sort(key=lambda r: str(r.get("id") or ""))

    done = _done_ids(tag)
    todo = [r for r in pool if str(r.get("id") or "") not in done]
    if limit > 0:
        todo = todo[:limit]
    print(
        f"pool={len(pool)} already_done={len(done)} todo={len(todo)} "
        f"(excluded ids={len(used_ids)}, test ids={len(test_ids)})",
        flush=True,
    )
    if not todo:
        return {"tag": tag, "problems": 0, "completions": 0, "resumed": True}

    # ---- render and length-filter the prompts --------------------------------------------------
    tok = AutoTokenizer.from_pretrained(model_path)
    selected: list[dict] = []
    dropped_long = 0
    for row in todo:
        messages = verifier.build_prompt(row)
        rendered = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        if not rendered.endswith(TEMPLATE_TAIL):
            raise RuntimeError(f"unexpected chat template tail: {rendered[-80:]!r}")
        n_tokens = len(tok.encode(rendered, add_special_tokens=False))
        if n_tokens > MAX_PROMPT_TOKENS:
            dropped_long += 1
            continue
        selected.append({"row": row, "prompt": rendered, "n_prompt_tokens": n_tokens})
    print(f"renderable={len(selected)} dropped_long={dropped_long}", flush=True)

    # ---- vLLM ------------------------------------------------------------------------------------
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.90,
    )
    load_s = round(time.time() - t_start, 1)
    print(f"loaded {model_path} at {load_s}s", flush=True)

    sampling = SamplingParams(
        n=n_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
    )

    totals = {"problems": 0, "completions": 0, "passes": 0, "pass_at_k": 0, "no_code": 0}
    by_band: dict[str, dict[str, int]] = {}
    gen_s = 0.0
    grade_s = 0.0

    with out_path.open("a", encoding="utf-8") as sink:
        for start in range(0, len(selected), chunk):
            batch = selected[start : start + chunk]
            t_gen = time.time()
            outputs = llm.generate([item["prompt"] for item in batch], sampling, use_tqdm=False)
            gen_s += time.time() - t_gen

            jobs: list[tuple[int, str, list[dict], float, int]] = []
            groups: list[list[str]] = []
            for b_idx, (item, request_output) in enumerate(zip(batch, outputs)):
                group = [o.text for o in request_output.outputs]
                groups.append(group)
                row = item["row"]
                tests = (row.get("official_tests") or [])[:max_tests]
                time_limit = min(float(row.get("time_limit") or 2.0), 2.0)
                for comp in group:
                    jobs.append((b_idx, comp, tests, time_limit, max_tests))

            t_grade = time.time()
            graded: list[list[dict]] = [[{}] * len(g) for g in groups]
            filled = [0] * len(batch)
            with ThreadPoolExecutor(max_workers=grade_workers) as ex:
                for b_idx, result in ex.map(_grade_job, jobs):
                    graded[b_idx][filled[b_idx]] = result
                    filled[b_idx] += 1
            grade_s += time.time() - t_grade

            for b_idx, item in enumerate(batch):
                row = item["row"]
                rating = int(row["rating"])
                band = _band_of(rating)
                group = groups[b_idx]
                rewards: list[float] = []
                statuses: list[str] = []
                for comp, res in zip(group, graded[b_idx]):
                    passed = bool(res.get("passed_all"))
                    reward = float(res.get("reward") or 0.0)
                    if passed:
                        reward = 0.92 if len(comp) > 3200 else 1.0
                    rewards.append(reward)
                    statuses.append(str(res.get("status")))
                n_passed = sum(1 for s in statuses if s == "passed")
                sink.write(
                    json.dumps(
                        {
                            "id": row.get("id"),
                            "rating": rating,
                            "band": band,
                            "prompt": verifier.build_prompt(row),
                            "completions": group,
                            "rewards": rewards,
                            "statuses": statuses,
                            "n_prompt_tokens": item["n_prompt_tokens"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                totals["problems"] += 1
                totals["completions"] += len(group)
                totals["passes"] += n_passed
                totals["pass_at_k"] += int(n_passed > 0)
                totals["no_code"] += sum(1 for s in statuses if s == "no_code")
                band_stats = by_band.setdefault(band, {"n": 0, "passes": 0, "pass_at_k": 0})
                band_stats["n"] += 1
                band_stats["passes"] += n_passed
                band_stats["pass_at_k"] += int(n_passed > 0)

            sink.flush()
            volume.commit()
            elapsed = round(time.time() - t_start, 1)
            seen = totals["problems"]
            print(
                f"[{tag}] {seen}/{len(selected)} problems, {totals['completions']} completions, "
                f"pass@1={totals['passes'] / max(totals['completions'], 1):.4f} "
                f"pass@k={totals['pass_at_k'] / max(seen, 1):.4f} "
                f"no_code={totals['no_code'] / max(totals['completions'], 1):.4f} "
                f"gen={gen_s:.0f}s grade={grade_s:.0f}s wall={elapsed:.0f}s",
                flush=True,
            )

    summary = {
        "tag": tag,
        "model_path": model_path,
        "pool": len(pool),
        "resumed_from": len(done),
        "problems": totals["problems"],
        "completions": totals["completions"],
        "pass_at_1": round(totals["passes"] / max(totals["completions"], 1), 4),
        "pass_at_k": round(totals["pass_at_k"] / max(totals["problems"], 1), 4),
        "no_code_rate": round(totals["no_code"] / max(totals["completions"], 1), 4),
        "dropped_long": dropped_long,
        "by_band": {
            band: {
                "n": v["n"],
                "pass_at_1": round(v["passes"] / (v["n"] * n_samples), 4) if v["n"] else 0.0,
                "pass_at_k": round(v["pass_at_k"] / v["n"], 4) if v["n"] else 0.0,
            }
            for band, v in sorted(by_band.items())
        },
        "timing_s": {"gen": round(gen_s, 1), "grade": round(grade_s, 1), "wall": round(time.time() - t_start, 1)},
        "rollouts_path": str(out_path),
    }
    Path(CFBENCH_DIR, f"rollouts_{tag}.summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    model_path: str = DEFAULT_MODEL_PATH,
    tag: str = DEFAULT_TAG,
    n_samples: int = 8,
    temperature: float = 1.0,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    max_tests: int = 20,
    chunk: int = 80,
    seed: int = 20261207,
    grade_workers: int = 64,
    limit: int = 0,
) -> None:
    fan_out.remote(
        model_path=model_path,
        tag=tag,
        n_samples=n_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        max_tests=max_tests,
        chunk=chunk,
        seed=seed,
        grade_workers=grade_workers,
        limit=limit,
    )
