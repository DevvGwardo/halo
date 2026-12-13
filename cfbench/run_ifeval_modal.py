#!/usr/bin/env python3
"""Run the complete Qwen3-1.7B IFEval on-policy STaR SFT pipeline on Modal (H200).

1. Generates on-policy rollouts on `allenai/RLVR-IFeval` via vLLM (fast, ~3-5 min for 10k prompts x k=4).
2. Runs 13-gram overlap audit against `google/IFEval`, Halo 1.3.0 full-FT SFT, dev-split epoch
   selection, 3-seed + greedy `google/IFEval` evaluation, and GSM8K non-regression inside the
   official competition image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

    modal run cfbench/run_ifeval_modal.py
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("halo-cfbench-qwen3-ifeval")

CFBENCH_DIR = Path(__file__).resolve().parent
CFBENCH_CONTAINER = "/root/cfbench"
WORK_DIR = "/mnt/halo/cfbench_ifeval"

vllm_image = (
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
    .add_local_dir(str(CFBENCH_DIR), CFBENCH_CONTAINER)
)

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(str(CFBENCH_DIR), CFBENCH_CONTAINER)
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _run(cmd: list[str], cwd: str | None = None) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=cwd, text=True, shell=False)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}")


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=3600,
)
def build_rollouts_vllm(
    max_prompts: int = 10000,
    k: int = 4,
    dev_every: int = 60,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_new_tokens: int = 1024,
    seed: int = 20261211,
) -> dict:
    import sys

    if CFBENCH_CONTAINER not in sys.path:
        sys.path.insert(0, CFBENCH_CONTAINER)
    import ifeval_checks
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    volume.reload()
    work = Path(WORK_DIR)
    work.mkdir(parents=True, exist_ok=True)
    sft_raw = work / "sft_ifeval_rlvr.jsonl"
    dev_file = work / "ifeval_dev.jsonl"
    stats_file = work / "ifeval_sft_stats.json"

    if sft_raw.exists() and dev_file.exists() and stats_file.exists():
        print("Rollouts already exist, skipping vLLM generation.", flush=True)
        return json.loads(stats_file.read_text(encoding="utf-8"))

    t0 = time.time()
    ds = load_dataset("allenai/RLVR-IFeval", split="train")
    pool, dev = [], []
    for i, row in enumerate(ds):
        g = row.get("ground_truth")
        if isinstance(g, str):
            try:
                gt = json.loads(g)
            except Exception:
                gt = {}
        else:
            gt = g or {}
        item = {
            "prompt": row["messages"][0]["content"],
            "func_name": gt.get("func_name"),
            "ground_truth": gt,
        }
        if i % dev_every == 0:
            dev.append(item)
        else:
            pool.append(item)
    dev_file.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev), encoding="utf-8"
    )

    verifiable = [
        it
        for it in pool
        if ifeval_checks.check_rlvr(it["func_name"], it["ground_truth"], "probe text") is not None
    ]
    if max_prompts > 0:
        verifiable = verifiable[:max_prompts]
    print(f"pool={len(pool)} verifiable={len(verifiable)} dev={len(dev)}", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    filtered_items, prompts = [], []
    for it in verifiable:
        p_txt = tok.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if len(tok.encode(p_txt)) <= 2048:
            filtered_items.append(it)
            prompts.append(p_txt)
    verifiable = filtered_items
    print(f"Filtered to {len(verifiable)} prompts <= 2048 tokens", flush=True)

    llm = LLM(model="Qwen/Qwen3-1.7B", dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.90)
    sp = SamplingParams(
        n=k,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        seed=seed,
    )
    outputs = llm.generate(prompts, sp)

    kept = []
    stats = {"prompts": len(verifiable), "with_a_pass": 0, "responses": 0, "passing_responses": 0, "by_func": {}}
    for it, req_out in zip(verifiable, outputs):
        best = ""
        best_len = 1 << 30
        any_pass = False
        for comp in req_out.outputs:
            txt = comp.text
            stats["responses"] += 1
            if ifeval_checks.check_rlvr(it["func_name"], it["ground_truth"], txt):
                stats["passing_responses"] += 1
                any_pass = True
                n_toks = len(comp.token_ids)
                if n_toks < best_len:
                    best_len = n_toks
                    best = txt
        e = stats["by_func"].setdefault(it["func_name"], [0, 0])
        e[0] += int(any_pass)
        e[1] += 1
        if any_pass:
            stats["with_a_pass"] += 1
            kept.append(
                {
                    "messages": [
                        {"role": "user", "content": it["prompt"]},
                        {"role": "assistant", "content": best},
                    ]
                }
            )

    sft_raw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    stats["kept"] = len(kept)
    stats["seconds"] = round(time.time() - t0, 1)
    stats_file.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(f"Done vLLM rollouts: {len(kept)}/{len(verifiable)} kept in {stats['seconds']}s", flush=True)
    return stats


@app.function(
    image=halo_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=3 * 3600,
)
def train_and_eval(
    eval_batch_size: int = 64,
    seeds: str = "42,43,44",
) -> dict:
    volume.reload()
    work = Path(WORK_DIR)
    ckpt_dir = work / "checkpoints"
    for d in (work, ckpt_dir, Path("/mnt/halo/tmp")):
        d.mkdir(parents=True, exist_ok=True)

    sft_raw = work / "sft_ifeval_rlvr.jsonl"
    dev_file = work / "ifeval_dev.jsonl"
    sft_clean = work / "sft_ifeval_clean.jsonl"
    audit_file = work / "ifeval_overlap_audit.json"

    # 2. Contamination audit against google/IFEval (drop any 13-gram overlap)
    if not sft_clean.exists():
        p = subprocess.run(
            [
                "python3",
                f"{CFBENCH_CONTAINER}/audit_ifeval_overlap.py",
                "--sft",
                str(sft_raw),
                "--dev",
                str(dev_file),
                "--drop-out",
                str(sft_clean),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        audit_file.write_text(p.stdout, encoding="utf-8")
        print("Overlap audit:\n" + p.stdout, flush=True)
        volume.commit()

    # 3. Halo 1.3.0 Full-FT SFT (2 epochs, saving checkpoint per epoch)
    existing_ckpts = sorted(ckpt_dir.glob("checkpoint-*"))
    if len(existing_ckpts) < 2:
        base_cfg = Path(f"{CFBENCH_CONTAINER}/configs/cfbench-qwen3-1.7b-ifeval-fullft.yaml").read_text(
            encoding="utf-8"
        )
        cfg_text = base_cfg.replace(
            "dataset: /data/sft_ifeval_clean.jsonl", f"dataset: {sft_clean}"
        ).replace(
            "output_dir: /data/checkpoints/cfbench-qwen3-1.7b-ifeval-fullft",
            f"output_dir: {ckpt_dir}",
        )
        cfg_path = work / "cfbench-qwen3-1.7b-ifeval-fullft.yaml"
        cfg_path.write_text(cfg_text, encoding="utf-8")
        _run(["python3", "/workspace/scripts/training/sft.py", str(cfg_path)], cwd="/workspace")
        volume.commit()

    ckpts = sorted(
        [p for p in ckpt_dir.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if not ckpts:
        raise RuntimeError(f"No checkpoints found in {ckpt_dir}")
    print(f"Found checkpoints: {[str(c) for c in ckpts]}", flush=True)

    # 4. Select best epoch on held-out dev set (NEVER on google/IFEval)
    dev_eval_path = work / "dev_eval.json"
    _run(
        [
            "python3",
            f"{CFBENCH_CONTAINER}/eval_ifeval.py",
            "--models",
            "Qwen/Qwen3-1.7B",
            *[str(c) for c in ckpts],
            "--dev-file",
            str(dev_file),
            "--temperature",
            "0.0",
            "--batch-size",
            str(eval_batch_size),
            "--out",
            str(dev_eval_path),
        ]
    )
    dev_report = json.loads(dev_eval_path.read_text(encoding="utf-8"))
    best_res = max(dev_report["results"][1:], key=lambda r: r["prompt_strict_pct"])
    winner = best_res["model"]
    print(f"Selected winner on dev set: {winner} ({best_res['prompt_strict_pct']}%)", flush=True)

    # 5. Final evaluation on google/IFEval (3 seeds T=0.6 + greedy T=0.0)
    ifeval_3seed = work / "ifeval_3seed.json"
    _run(
        [
            "python3",
            f"{CFBENCH_CONTAINER}/eval_ifeval.py",
            "--models",
            "Qwen/Qwen3-1.7B",
            winner,
            "--seeds",
            seeds,
            "--temperature",
            "0.6",
            "--batch-size",
            str(eval_batch_size),
            "--out",
            str(ifeval_3seed),
        ]
    )

    ifeval_greedy = work / "ifeval_greedy.json"
    _run(
        [
            "python3",
            f"{CFBENCH_CONTAINER}/eval_ifeval.py",
            "--models",
            "Qwen/Qwen3-1.7B",
            winner,
            "--seeds",
            "42",
            "--temperature",
            "0.0",
            "--batch-size",
            str(eval_batch_size),
            "--out",
            str(ifeval_greedy),
        ]
    )

    # 6. GSM8K non-regression check (n=100 greedy)
    gsm8k_eval = work / "gsm8k_eval.json"
    _run(
        [
            "python3",
            f"{CFBENCH_CONTAINER}/eval_gsm8k.py",
            "--models",
            "Qwen/Qwen3-1.7B",
            winner,
            "--limit",
            "100",
            "--temperature",
            "0.0",
            "--batch-size",
            "100",
            "--out",
            str(gsm8k_eval),
        ]
    )

    volume.commit()
    return {
        "winner": winner,
        "dev_report": dev_report["results"],
        "ifeval_3seed": json.loads(ifeval_3seed.read_text(encoding="utf-8"))["comparisons"],
        "ifeval_greedy": json.loads(ifeval_greedy.read_text(encoding="utf-8"))["comparisons"],
        "gsm8k": json.loads(gsm8k_eval.read_text(encoding="utf-8"))["comparisons"],
    }


@app.local_entrypoint()
def main(
    max_prompts: int = 10000,
    k: int = 4,
    eval_batch_size: int = 64,
    seeds: str = "42,43,44",
) -> None:
    stats = build_rollouts_vllm.remote(max_prompts=max_prompts, k=k)
    print("Rollout stats:", {k2: v2 for k2, v2 in stats.items() if k2 != "by_func"}, flush=True)
    res = train_and_eval.remote(eval_batch_size=eval_batch_size, seeds=seeds)
    print(json.dumps(res, indent=2), flush=True)
