#!/usr/bin/env python3
"""Generate and grade Offline GRPO rollouts on open-r1/codeforces (verifiable, train) using vLLM on Modal H200.

Run:
    modal run cfbench/gen_rollouts_modal.py --tag r1
    modal run cfbench/gen_rollouts_modal.py --tag r2 --adapter-path /mnt/halo/checkpoints/cfbench-r1/final
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
MAX_PROMPT_TOKENS = 1500
MAX_MODEL_LEN = 3840

CFBENCH_LOCAL = Path(__file__).resolve().parent
CFBENCH_CONTAINER = "/root/cfbench"

app = modal.App("halo-cfbench-rollouts")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        f"ln -sf $(which python3) /usr/local/bin/python && python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets"
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_dir(str(CFBENCH_LOCAL), CFBENCH_CONTAINER)
)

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
    image=image,
    gpu="H200",
    cpu=32,
    volumes={"/mnt/halo": volume},
    timeout=7200,
)
def generate_rollouts(
    tag: str = "r1",
    per_band: int = 80,
    bands_spec: str = "800-1199,1200-1399,1400-1699,1700-2000",
    n_samples: int = 8,
    temperature: float = 1.0,
    top_p: float = 0.95,
    max_tokens: int = 1536,
    seed: int = 20261205,
    model_path: str = MODEL_ID,
    adapter_path: str = "",
    keep_all_passing: bool = True,
) -> dict:
    import random

    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    sys.path.insert(0, "/root")
    from cfbench import verifier

    t_start = time.time()
    volume.reload()
    bands = _parse_bands(bands_spec)

    print("Loading open-r1/codeforces (verifiable, split='train')...", flush=True)
    ds = load_dataset("open-r1/codeforces", "verifiable", split="train")
    print(f"Total train rows: {len(ds)}", flush=True)

    # 1. Filter eligible rows per rating band, shuffle deterministically, take per_band
    by_band_pool: dict[str, list[dict]] = {name: [] for name, _, _ in bands}
    for row in ds:
        for name, lo, hi in bands:
            if verifier.is_eligible_row(row, lo, hi, min_tests=3):
                by_band_pool[name].append(dict(row))
                break

    eligible_counts = {k: len(v) for k, v in by_band_pool.items()}
    print(f"Eligible train counts by band: {json.dumps(eligible_counts)}", flush=True)

    rng = random.Random(seed)
    sampled_rows: list[tuple[str, dict]] = []
    for name, _, _ in bands:
        pool = list(by_band_pool[name])
        rng.shuffle(pool)
        for r in pool[:per_band]:
            sampled_rows.append((name, r))

    # 2. Build prompts, render with stock chat template, verify thinking=False tail, filter >1500 tokens
    tok = AutoTokenizer.from_pretrained(model_path)
    selected: list[dict] = []
    filtered_too_long = 0
    for band_name, row in sampled_rows:
        prompt_messages = verifier.build_prompt(row)
        rendered = tok.apply_chat_template(prompt_messages, add_generation_prompt=True, tokenize=False)
        if not rendered.endswith("<|channel>thought\n<channel|>"):
            raise ValueError(
                f"Unexpected chat template tail (expected enable_thinking=False): {rendered[-80:]!r}"
            )
        n_prompt_toks = len(tok.encode(rendered, add_special_tokens=False))
        if n_prompt_toks > MAX_PROMPT_TOKENS:
            filtered_too_long += 1
            continue
        selected.append(
            {
                "band": band_name,
                "row": row,
                "prompt_messages": prompt_messages,
                "rendered": rendered,
                "n_prompt_toks": n_prompt_toks,
            }
        )

    print(
        f"Selected {len(selected)}/{len(sampled_rows)} problems "
        f"(filtered {filtered_too_long} with >{MAX_PROMPT_TOKENS} prompt tokens)",
        flush=True,
    )

    if not selected:
        raise RuntimeError("No eligible problems remained after prompt-length filtering.")

    # 3. Run offline vLLM generation
    t_gen0 = time.time()
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.90,
        enable_lora=bool(adapter_path),
        max_lora_rank=64,
    )
    sampling_params = SamplingParams(
        n=n_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
    )
    lora_req = LoRARequest("r1", 1, adapter_path) if adapter_path else None
    rendered_prompts = [item["rendered"] for item in selected]
    outputs = llm.generate(rendered_prompts, sampling_params, lora_request=lora_req)
    gen_s = round(time.time() - t_gen0, 1)
    print(f"Generated {len(selected) * n_samples} completions in {gen_s}s", flush=True)

    # 4. Grade all completions in parallel
    t_grade0 = time.time()
    jobs: list[tuple[int, int, str, list[dict], float]] = []
    completions_by_prob: list[list[str]] = []
    for p_idx, (item, req_out) in enumerate(zip(selected, outputs)):
        group = [o.text for o in req_out.outputs]
        completions_by_prob.append(group)
        row = item["row"]
        tests = row["official_tests"][:20]
        tl = min(float(row.get("time_limit") or 2.0), 2.0)
        for s_idx, comp in enumerate(group):
            jobs.append((p_idx, s_idx, comp, tests, tl))

    def _grade(job: tuple[int, int, str, list[dict], float]) -> tuple[int, int, dict]:
        p_idx, s_idx, comp, tests, tl = job
        res = verifier.grade_completion(comp, tests, time_limit=tl, max_tests=20, stop_on_fail=True)
        if res["passed_all"]:
            res["reward"] = 0.92 if len(comp) > 3200 else 1.0
        return p_idx, s_idx, res

    graded: list[list[dict]] = [[{} for _ in range(n_samples)] for _ in range(len(selected))]
    with ThreadPoolExecutor(max_workers=48) as ex:
        for p_idx, s_idx, res in ex.map(_grade, jobs):
            graded[p_idx][s_idx] = res
    grade_s = round(time.time() - t_grade0, 1)
    print(f"Graded {len(jobs)} completions in {grade_s}s", flush=True)

    # 5. Write rollouts_{tag}.jsonl and grpo_{tag}.jsonl
    out_dir = Path("/mnt/halo/cfbench")
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = out_dir / f"rollouts_{tag}.jsonl"
    grpo_path = out_dir / f"grpo_{tag}.jsonl"

    band_stats: dict[str, dict[str, int]] = {
        name: {"n": 0, "passes": 0, "pass_at_k": 0, "kept_grpo": 0} for name, _, _ in bands
    }
    total_passes = 0
    total_pass_at_k = 0
    total_no_code = 0
    kept_grpo_groups = 0

    with (
        rollouts_path.open("w", encoding="utf-8") as f_rollouts,
        grpo_path.open("w", encoding="utf-8") as f_grpo,
    ):
        for p_idx, item in enumerate(selected):
            row = item["row"]
            band_name = item["band"]
            prompt_messages = item["prompt_messages"]
            group = completions_by_prob[p_idx]
            res_list = graded[p_idx]

            rewards = [float(r["reward"]) for r in res_list]
            statuses = [str(r["status"]) for r in res_list]
            n_passed = sum(1 for r in res_list if r["passed_all"])
            n_no_code = sum(1 for s in statuses if s == "no_code")

            total_passes += n_passed
            total_pass_at_k += int(n_passed > 0)
            total_no_code += n_no_code

            bs = band_stats[band_name]
            bs["n"] += 1
            bs["passes"] += n_passed
            bs["pass_at_k"] += int(n_passed > 0)

            f_rollouts.write(
                json.dumps(
                    {
                        "id": row.get("id"),
                        "rating": row.get("rating"),
                        "band": band_name,
                        "prompt": prompt_messages,
                        "completions": group,
                        "rewards": rewards,
                        "statuses": statuses,
                    }
                )
                + "\n"
            )

            has_variance = max(rewards) > min(rewards)
            all_passing = keep_all_passing and min(rewards) >= 0.9
            if (has_variance or all_passing) and max(rewards) >= 0.75:
                kept_grpo_groups += 1
                bs["kept_grpo"] += 1
                f_grpo.write(
                    json.dumps(
                        {
                            "prompt": prompt_messages,
                            "completions": [[{"role": "assistant", "content": c}] for c in group],
                            "rewards": rewards,
                        }
                    )
                    + "\n"
                )

    volume.commit()

    total_problems = len(selected)
    total_completions = total_problems * n_samples
    summary = {
        "tag": tag,
        "model": model_path,
        "adapter_path": adapter_path or None,
        "total_problems": total_problems,
        "total_completions": total_completions,
        "pass_at_1": round(total_passes / total_completions, 4),
        "pass_at_k": round(total_pass_at_k / total_problems, 4),
        "truncation_no_code_rate": round(total_no_code / total_completions, 4),
        "kept_grpo_groups": kept_grpo_groups,
        "by_band": {
            b: {
                "n": v["n"],
                "pass_at_1": round(v["passes"] / (v["n"] * n_samples), 4) if v["n"] else 0.0,
                "pass_at_k": round(v["pass_at_k"] / v["n"], 4) if v["n"] else 0.0,
                "kept_grpo_groups": v["kept_grpo"],
            }
            for b, v in band_stats.items()
        },
        "timing_s": {
            "gen": gen_s,
            "grade": grade_s,
            "total": round(time.time() - t_start, 1),
        },
        "rollouts_path": str(rollouts_path),
        "grpo_path": str(grpo_path),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    tag: str = "r1",
    per_band: int = 80,
    bands_spec: str = "800-1199,1200-1399,1400-1699,1700-2000",
    n_samples: int = 8,
    temperature: float = 1.0,
    top_p: float = 0.95,
    max_tokens: int = 1536,
    seed: int = 20261205,
    model_path: str = MODEL_ID,
    adapter_path: str = "",
    keep_all_passing: bool = True,
):
    summary = generate_rollouts.remote(
        tag=tag,
        per_band=per_band,
        bands_spec=bands_spec,
        n_samples=n_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
        model_path=model_path,
        adapter_path=adapter_path,
        keep_all_passing=keep_all_passing,
    )
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
