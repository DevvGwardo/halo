#!/usr/bin/env python3
"""On-policy rollouts on `open-r1/codeforces` (verifiable, train): vLLM on one B200, grading on CPU.

`generate_only` samples unseen training problems per rating band, renders each through the
release's harmony chat template at a fixed `Reasoning:` effort, samples `n_samples` completions on
the GPU and writes them with their official tests. `grade_only` then runs the verifier at full
20-test depth in a lean CPU image: each test is a fresh interpreter, and the training images'
site-packages would make every spawn pay their import cost.

A problem is skipped when `val_200` or the held-out `test` split already owns it by id, by
normalized prompt SHA-1, or by 8-gram containment — the same measure `audit_data_modal.py` fails at
Gate 2, imported rather than restated.

    modal run cfbench/gen_rollouts_modal.py --tag r1 --per-band 125 --n-samples 8
"""

from __future__ import annotations

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

MODEL_ID = "openai/gpt-oss-20b"
DATASET = "open-r1/codeforces"
CONFIG = "verifiable"
MIN_TESTS = 3
MAX_MODEL_LEN = 4096
CFBENCH_DIR = "/mnt/halo/cfbench_gptoss"

CFBENCH_LOCAL = Path(__file__).resolve().parent
CFBENCH_CONTAINER = "/root/cfbench"

app = modal.App("halo-cfbench-gptoss-rollouts")

gpu_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "ln -sf $(which python3) /usr/local/bin/python && python3 -m pip install --no-cache-dir datasets grpclib"
    )
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "VLLM_USE_V1": "1",
        }
    )
    .add_local_dir(str(CFBENCH_LOCAL), CFBENCH_CONTAINER)
)

# Grading spawns one interpreter per test; this image carries nothing else to import.
cpu_image = modal.Image.debian_slim(python_version="3.12").add_local_dir(str(CFBENCH_LOCAL), CFBENCH_CONTAINER)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _parse_bands(bands_spec: str) -> list[tuple[str, int, int]]:
    bands: list[tuple[str, int, int]] = []
    for part in bands_spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo_s, hi_s = part.split("-", 1)
        lo, hi = int(lo_s), int(hi_s)
        bands.append((f"{lo}-{hi}", lo, hi))
    if not bands:
        raise ValueError(f"No valid bands parsed from bands_spec={bands_spec!r}")
    return bands


@app.function(
    image=gpu_image,
    gpu="B200",
    cpu=8,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=3600,
)
def generate_only(
    tag: str = "r1",
    per_band: int = 125,
    bands_spec: str = "800-1199,1200-1599,1600-1999,2000-2400",
    n_samples: int = 8,
    temperature: float = 1.0,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    reasoning_effort: str = "low",
    seed: int = 20261207,
    val_path: str = f"{CFBENCH_DIR}/val_200.jsonl",
) -> dict:
    import hashlib

    sys.path.insert(0, "/root")
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from cfbench import verifier
    from cfbench.audit_data_modal import NEAR_DUP_FLAG
    from cfbench.audit_data_modal import _normalize as audit_normalize
    from cfbench.audit_data_modal import _template_grams, _word_ngrams

    t_start = time.time()
    volume.reload()
    bands = _parse_bands(bands_spec)

    def _user_text(prompt: object) -> str:
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, list):
            return "\n\n".join(
                str(m.get("content") or "")
                for m in prompt
                if isinstance(m, dict) and m.get("role") in ("system", "user")
            )
        return ""

    def _sha1(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    test_ds = load_dataset(DATASET, CONFIG, split="test")
    test_rows = [dict(r) for r in test_ds if verifier.is_eligible_row(r, 800, 2400, min_tests=MIN_TESTS)]
    test_rows.sort(key=lambda r: str(r.get("id", "")))
    test_prompts = [verifier.build_prompt(r) for r in test_rows]

    val_rows = [json.loads(line) for line in Path(val_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    val_prompts = [verifier.build_prompt(r) for r in val_rows]

    held_ids = {str(r.get("id") or "") for r in (*test_rows, *val_rows)}
    held_sha1 = {_sha1(audit_normalize(_user_text(p))) for p in (*test_prompts, *val_prompts)}
    held_grams = [_word_ngrams(_user_text(p)) for p in (*test_prompts, *val_prompts)]
    template = _template_grams(held_grams)

    def _max_containment(prompt: object) -> float:
        grams = _word_ngrams(_user_text(prompt)) - template
        if not grams:
            return 0.0
        return max((len(grams & held) / len(grams) for held in held_grams if held), default=0.0)

    print(f"held-out owners: {len(held_ids)} ids, flag threshold {NEAR_DUP_FLAG}", flush=True)

    ds = load_dataset(DATASET, CONFIG, split="train")
    by_band_pool: dict[str, list[dict]] = {name: [] for name, _, _ in bands}
    excluded_id = excluded_sha1 = excluded_near_dup = 0
    for row in ds:
        row = dict(row)
        prompt = verifier.build_prompt(row)
        if str(row.get("id") or "") in held_ids or _sha1(audit_normalize(_user_text(prompt))) in held_sha1:
            excluded_id += 1
            continue
        if _max_containment(prompt) >= NEAR_DUP_FLAG:
            excluded_near_dup += 1
            continue
        for name, lo, hi in bands:
            if verifier.is_eligible_row(row, lo, hi, min_tests=MIN_TESTS):
                by_band_pool[name].append(row)
                break

    print(
        f"excluded {excluded_id} held-out problems (id / prompt SHA-1) and {excluded_near_dup} "
        f"near-duplicates; pools {json.dumps({k: len(v) for k, v in by_band_pool.items()})}",
        flush=True,
    )

    rng = random.Random(seed)
    sampled: list[tuple[str, dict]] = []
    for name, _, _ in bands:
        pool = list(by_band_pool[name])
        rng.shuffle(pool)
        if len(pool) < per_band:
            raise RuntimeError(f"band {name} holds {len(pool)} usable problems, needs {per_band}")
        sampled.extend((name, r) for r in pool[:per_band])

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    selected: list[dict] = []
    for band_name, row in sampled:
        text = tok.apply_chat_template(
            verifier.build_prompt(row),
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        if not text.endswith("<|start|>assistant"):
            raise ValueError(f"unexpected harmony tail: {text[-60:]!r}")
        n_prompt_toks = len(tok.encode(text, add_special_tokens=False))
        if n_prompt_toks > MAX_MODEL_LEN - max_tokens:
            continue
        selected.append({"band": band_name, "row": row, "rendered": text, "n_prompt_toks": n_prompt_toks})

    print(f"selected {len(selected)}/{len(sampled)} problems after prompt-length filtering", flush=True)
    if not selected:
        raise RuntimeError("No eligible problems remained after prompt-length filtering.")

    t_gen0 = time.time()
    llm = LLM(
        model=MODEL_ID,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.90,
        trust_remote_code=False,
    )
    # Markers kept: the dataset builder reads the analysis and final channels off this text.
    sampling_params = SamplingParams(
        n=n_samples, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed, skip_special_tokens=False
    )
    outputs = llm.generate([item["rendered"] for item in selected], sampling_params)
    gen_s = round(time.time() - t_gen0, 1)
    print(f"Generated {len(selected) * n_samples} completions in {gen_s}s", flush=True)

    raw_path = Path(f"{CFBENCH_DIR}/rollouts_{tag}_raw.jsonl")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w", encoding="utf-8") as f:
        for item, out in zip(selected, outputs, strict=True):
            row = item["row"]
            f.write(
                json.dumps(
                    {
                        "id": row.get("id"),
                        "rating": row.get("rating"),
                        "band": item["band"],
                        "n_prompt_toks": item["n_prompt_toks"],
                        "prompt": verifier.build_prompt(row),
                        "completions": [o.text for o in out.outputs],
                        "tests": row["official_tests"][:20],
                        "time_limit": min(float(row.get("time_limit") or 2.0), 2.0),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        "tag": tag,
        "model": MODEL_ID,
        "reasoning_effort": reasoning_effort,
        "n_samples": n_samples,
        "excluded_held_out": excluded_id,
        "excluded_near_duplicates": excluded_near_dup,
        "near_dup_threshold": NEAR_DUP_FLAG,
        "total_problems": len(selected),
        "total_completions": len(selected) * n_samples,
        "gen_s": gen_s,
        "total_s": round(time.time() - t_start, 1),
        "raw_path": str(raw_path),
    }
    Path(f"{CFBENCH_DIR}/rollouts_{tag}_gen_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(image=cpu_image, cpu=32, memory=32768, volumes={"/mnt/halo": volume}, timeout=7200)
def grade_only(tag: str = "r1", max_workers: int = 64) -> dict:
    """Grade every sampled completion at full 20-test depth and write the rollouts file."""
    sys.path.insert(0, "/root")
    from cfbench import verifier

    volume.reload()
    raw_path = Path(f"{CFBENCH_DIR}/rollouts_{tag}_raw.jsonl")
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"grading {sum(len(r['completions']) for r in rows)} completions from {raw_path}", flush=True)

    jobs = [
        (p_idx, s_idx, comp, row["tests"], float(row["time_limit"]))
        for p_idx, row in enumerate(rows)
        for s_idx, comp in enumerate(row["completions"])
    ]

    def _grade(job: tuple[int, int, str, list[dict], float]) -> tuple[int, int, dict]:
        p_idx, s_idx, comp, tests, tl = job
        return p_idx, s_idx, verifier.grade_completion(comp, tests, time_limit=tl, max_tests=20, stop_on_fail=True)

    t0 = time.time()
    graded: dict[tuple[int, int], dict] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for p_idx, s_idx, res in ex.map(_grade, jobs):
            graded[(p_idx, s_idx)] = res
    grade_s = round(time.time() - t0, 1)
    print(f"Graded {len(jobs)} completions in {grade_s}s", flush=True)

    out_path = Path(f"{CFBENCH_DIR}/rollouts_{tag}.jsonl")
    band_stats: dict[str, dict[str, int]] = {}
    total_passes = total_pass_at_k = total_no_code = 0
    bands = sorted({str(r["band"]) for r in rows})
    for band in bands:
        band_stats[band] = {"n": 0, "passes": 0, "pass_at_k": 0}

    with out_path.open("w", encoding="utf-8") as f:
        for p_idx, row in enumerate(rows):
            n = len(row["completions"])
            res_list = [graded[(p_idx, s_idx)] for s_idx in range(n)]
            rewards = [float(r["reward"]) for r in res_list]
            statuses = [str(r["status"]) for r in res_list]
            n_passed = sum(1 for r in res_list if r["passed_all"])
            total_passes += n_passed
            total_pass_at_k += int(n_passed > 0)
            total_no_code += sum(1 for s in statuses if s == "no_code")
            stats = band_stats[str(row["band"])]
            stats["n"] += 1
            stats["passes"] += n_passed
            stats["pass_at_k"] += int(n_passed > 0)
            f.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "rating": row["rating"],
                        "band": row["band"],
                        "n_prompt_toks": row["n_prompt_toks"],
                        "prompt": row["prompt"],
                        "completions": row["completions"],
                        "rewards": rewards,
                        "statuses": statuses,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    n_problems = len(rows)
    n_completions = sum(len(r["completions"]) for r in rows)
    per_problem_samples = len(rows[0]["completions"])
    summary = {
        "tag": tag,
        "total_problems": n_problems,
        "total_completions": n_completions,
        "pass_at_1": round(total_passes / n_completions, 4),
        "pass_at_k": round(total_pass_at_k / n_problems, 4),
        "truncation_no_code_rate": round(total_no_code / n_completions, 4),
        "by_band": {
            b: {
                "n": v["n"],
                "pass_at_1": round(v["passes"] / (v["n"] * per_problem_samples), 4) if v["n"] else 0.0,
                "pass_at_k": round(v["pass_at_k"] / v["n"], 4) if v["n"] else 0.0,
            }
            for b, v in band_stats.items()
        },
        "grade_s": grade_s,
        "rollouts_path": str(out_path),
    }
    Path(f"{CFBENCH_DIR}/rollouts_{tag}_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    tag: str = "r1",
    per_band: int = 125,
    bands_spec: str = "800-1199,1200-1599,1600-1999,2000-2400",
    n_samples: int = 8,
    temperature: float = 1.0,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    reasoning_effort: str = "low",
    seed: int = 20261207,
    grade: bool = True,
) -> None:
    print(
        json.dumps(
            generate_only.remote(
                tag=tag,
                per_band=per_band,
                bands_spec=bands_spec,
                n_samples=n_samples,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                seed=seed,
            ),
            indent=2,
        )
    )
    if grade:
        print(json.dumps(grade_only.remote(tag=tag), indent=2))
