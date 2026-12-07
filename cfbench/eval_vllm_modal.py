#!/usr/bin/env python3
"""vLLM fast-eval helper for checkpoint, learning-rate and soup selection.

`cfbench/eval.py` is the judge-facing scorer: it runs on the stock Halo 1.3.0 image with no token
and no vLLM, and it is what `run.command` in the manifest runs. This file is the selection-time
counterpart — the same rows, prompts, sampling settings and full 20-test grading, generated with
vLLM instead of `model.generate`, so a 3-seed run over `val_200` costs minutes instead of 39.

A parity run against `eval.py` on the 56 held-out problems is the gate that keeps the two honest:
same model, same seeds, mean pass rate inside 3-seed spread.

Writes one report JSON per (model, split) with `eval.py`'s report shape, plus `engine` and timings.

Usage:
    modal run cfbench/eval_vllm_modal.py --models "sft-v7=/mnt/halo/checkpoints/cfbench-sft-v7-merged"
    modal run cfbench/eval_vllm_modal.py --models "sft-v7=...,base=google/gemma-4-26B-A4B-it" --splits val200
"""

from __future__ import annotations

import argparse
import json
import math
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
MIN_RATING = 800
MAX_RATING = 2400
MIN_TESTS = 3

CFBENCH_DIR = "/mnt/halo/cfbench"
DEFAULT_VAL_PATH = f"{CFBENCH_DIR}/val_200.jsonl"
DEFAULT_OUT_DIR = f"{CFBENCH_DIR}/fast_eval"

# The chat-template tail `enable_thinking=False` renders for Gemma 4; a different tail means the
# prompt was rendered in another mode and the eval would not match `eval.py`.
TEMPLATE_TAIL = "<|channel>thought\n<channel|>"

RATING_BANDS: list[tuple[str, int, int]] = [
    ("800-1199", 800, 1199),
    ("1200-1599", 1200, 1599),
    ("1600-1999", 1600, 1999),
    ("2000-2400", 2000, 2400),
]

app = modal.App("halo-cfbench-fast-eval")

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


def _parse_pairs(spec: str) -> list[tuple[str, str]]:
    """`label=path,label=path` into ordered pairs."""
    pairs: list[tuple[str, str]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        label, _, path = part.partition("=")
        if not path:
            raise ValueError(f"expected label=path, got {part!r}")
        pairs.append((label.strip(), path.strip()))
    if not pairs:
        raise ValueError("no models given")
    return pairs


def _load_rows(split: str, val_path: str) -> list[dict]:
    """The rows of a split, filtered and ordered exactly as `cfbench/eval.py` builds its own."""
    if split == "val200":
        path = Path(val_path)
        if not path.exists():
            raise RuntimeError(f"validation split not found: {path}")
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    from datasets import load_dataset

    ds = load_dataset(DATASET, CONFIG, split="test")
    rows = [
        dict(row)
        for row in ds
        if verifier.is_eligible_row(row, MIN_RATING, MAX_RATING, min_tests=MIN_TESTS)
    ]
    rows.sort(key=lambda r: str(r.get("id", "")))
    return rows


def _render_prompts(tok, rows: list[dict]) -> list[str]:
    """Render every prompt with the generation prompt and refuse a template rendered in another mode."""
    rendered: list[str] = []
    tails: set[str] = set()
    for row in rows:
        text = tok.apply_chat_template(
            verifier.build_prompt(row),
            add_generation_prompt=True,
            tokenize=False,
        )
        tails.add(text[-len(TEMPLATE_TAIL) :])
        rendered.append(text)
    if tails != {TEMPLATE_TAIL}:
        raise RuntimeError(
            f"chat template tail is {sorted(tails)!r}, expected {TEMPLATE_TAIL!r}: "
            "this is not the thinking-off Gemma 4 rendering and the eval would not match eval.py"
        )
    return rendered


def _band_stats(rows: list[dict], results: list[dict]) -> dict[str, dict]:
    by_band: dict[str, dict] = {}
    for band_name, lo, hi in RATING_BANDS:
        indices = [idx for idx, row in enumerate(rows) if lo <= int(row["rating"]) <= hi]
        if not indices:
            by_band[band_name] = {"n": 0, "passed": 0, "pass_rate": None}
            continue
        passed = sum(1 for idx in indices if results[idx]["passed_all"])
        by_band[band_name] = {
            "n": len(indices),
            "passed": passed,
            "pass_rate": round(passed / len(indices), 4),
        }
    return by_band


def _grade_job(job: tuple[int, str, list[dict], float, int]) -> tuple[int, dict]:
    """Grade one completion at full test depth; the index comes back so results stay row-aligned."""
    idx, comp, tests, time_limit, n_tests = job
    return idx, verifier.grade_completion(
        comp, tests, time_limit=time_limit, max_tests=n_tests, stop_on_fail=True
    )


def _report(model: str, label: str, split: str, rows: list[dict], per_seed: list[dict], args: argparse.Namespace) -> dict:
    pass_rates = [s["pass_rate"] for s in per_seed]
    no_code_rates = [s["no_code_rate"] for s in per_seed]
    mean_pass = sum(pass_rates) / len(pass_rates)
    std_pass = math.sqrt(sum((x - mean_pass) ** 2 for x in pass_rates) / len(pass_rates))

    by_band_mean: dict[str, dict] = {}
    for band_name, _, _ in RATING_BANDS:
        vals = [s["by_band"][band_name]["pass_rate"] for s in per_seed if s["by_band"][band_name]["pass_rate"] is not None]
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

    return {
        "engine": "vllm",
        "label": label,
        "model": model,
        "split": split,
        "n_problems": len(rows),
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tests": args.max_tests,
        "seeds": args.seeds,
        "mean_pass_rate": round(mean_pass, 4),
        "std_pass_rate": round(std_pass, 4),
        "mean_no_code_rate": round(sum(no_code_rates) / len(no_code_rates), 4),
        "by_band_mean": by_band_mean,
        "per_seed": per_seed,
    }


@app.function(
    image=image,
    gpu="H200",
    cpu=32,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=4 * 3600,
)
def run_suite(
    models: list[list[str]] | None = None,
    splits: list[str] | None = None,
    seeds: list[int] | None = None,
    val_path: str = DEFAULT_VAL_PATH,
    out_dir: str = DEFAULT_OUT_DIR,
    max_new_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_tests: int = 20,
    max_model_len: int = 8192,
    limit: int = 0,
) -> dict:
    sys.path.insert(0, "/root")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from cfbench import verifier

    models = models or [["sft-v7", "/mnt/halo/checkpoints/cfbench-sft-v7-merged"]]
    splits = splits or ["test", "val200"]
    seeds = seeds or [42, 43, 44]
    args = argparse.Namespace(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        max_tests=max_tests,
        seeds=seeds,
    )

    volume.reload()
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    rows_by_split: dict[str, list[dict]] = {}
    for split in splits:
        rows = _load_rows(split, val_path)
        if limit > 0:
            rows = rows[:limit]
        rows_by_split[split] = rows
        print(f"[{split}] {len(rows)} problems", flush=True)

    reports: list[dict] = []
    for label, model_path in models:
        t_load = time.time()
        tok = AutoTokenizer.from_pretrained(model_path)
        prompts_by_split = {split: _render_prompts(tok, rows) for split, rows in rows_by_split.items()}
        llm = LLM(
            model=model_path,
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=0.90,
        )
        load_s = round(time.time() - t_load, 1)
        print(f"[{label}] loaded {model_path} in {load_s}s", flush=True)

        for split, rows in rows_by_split.items():
            t_split = time.time()
            prompts = prompts_by_split[split]
            per_seed: list[dict] = []

            for seed in seeds:
                t_seed = time.time()
                sampling = SamplingParams(
                    n=1,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_new_tokens,
                    seed=seed,
                )
                outputs = llm.generate(prompts, sampling, use_tqdm=False)
                completions = [out.outputs[0].text for out in outputs]
                gen_token_counts = [len(out.outputs[0].token_ids) for out in outputs]
                gen_s = round(time.time() - t_seed, 1)

                t_grade = time.time()
                jobs = [
                    (
                        idx,
                        completions[idx],
                        rows[idx].get("official_tests") or [],
                        float(rows[idx].get("time_limit") or 2.0),
                        max_tests,
                    )
                    for idx in range(len(rows))
                ]

                results: list[dict] = [{}] * len(rows)
                with ThreadPoolExecutor(max_workers=48) as ex:
                    for idx, res in ex.map(_grade_job, jobs):
                        results[idx] = res
                grade_s = round(time.time() - t_grade, 1)

                passed = sum(1 for r in results if r["passed_all"])
                no_code = sum(1 for r in results if r["status"] == "no_code")
                per_seed.append(
                    {
                        "seed": seed,
                        "n_problems": len(rows),
                        "passed": passed,
                        "pass_rate": round(passed / len(rows), 4),
                        "no_code_rate": round(no_code / len(rows), 4),
                        "mean_gen_tokens": round(sum(gen_token_counts) / len(rows), 1),
                        "by_band": _band_stats(rows, results),
                        "gen_s": gen_s,
                        "grade_s": grade_s,
                    }
                )
                print(
                    f"[{label}][{split}][seed={seed}] pass_rate={passed / len(rows):.4f} "
                    f"({passed}/{len(rows)}) no_code={no_code / len(rows):.4f} "
                    f"gen={gen_s}s grade={grade_s}s",
                    flush=True,
                )

            report = _report(model_path, label, split, rows, per_seed, args)
            report["load_s"] = load_s
            report["split_s"] = round(time.time() - t_split, 1)
            out_path = Path(out_dir) / f"{label}_{split}_{max_new_tokens}_fast.json"
            out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            report["report_path"] = str(out_path)
            reports.append(report)
            print(
                f"[{label}][{split}] mean_pass_rate={report['mean_pass_rate']:.4f} "
                f"+/- {report['std_pass_rate']:.4f} no_code={report['mean_no_code_rate']:.4f} "
                f"in {report['split_s']}s -> {out_path}",
                flush=True,
            )

        del llm

    volume.commit()
    return {"reports": reports}


@app.local_entrypoint()
def main(
    models: str = "sft-v7=/mnt/halo/checkpoints/cfbench-sft-v7-merged",
    splits: str = "test,val200",
    seeds: str = "42,43,44",
    val_path: str = DEFAULT_VAL_PATH,
    out_dir: str = DEFAULT_OUT_DIR,
    max_new_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_tests: int = 20,
    max_model_len: int = 8192,
    limit: int = 0,
) -> None:
    result = run_suite.remote(
        models=[list(pair) for pair in _parse_pairs(models)],
        splits=[s.strip() for s in splits.split(",") if s.strip()],
        seeds=[int(s) for s in seeds.split(",") if s.strip()],
        val_path=val_path,
        out_dir=out_dir,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        max_tests=max_tests,
        max_model_len=max_model_len,
        limit=limit,
    )
    print("\n=== FAST EVAL SUMMARY ===")
    for report in result["reports"]:
        print(
            f"{report['label']:>10} {report['split']:>7} {report['n_problems']:>4}p  "
            f"{report['mean_pass_rate'] * 100:6.2f}% +/- {report['std_pass_rate'] * 100:5.2f}  "
            f"no_code {report['mean_no_code_rate'] * 100:6.2f}%  {report['split_s']:>7.1f}s"
        )
        for band, stats in report["by_band_mean"].items():
            if stats["n"]:
                print(
                    f"{'':>18} {band}: {stats['mean_pass_rate'] * 100:6.2f}% "
                    f"+/- {stats['std_pass_rate'] * 100:5.2f} (n={stats['n']})"
                )
