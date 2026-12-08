#!/usr/bin/env python3
"""Run the judge-side Codeforces eval on Modal (B200 GPU) for base or LoRA-adapted models.

    modal run cfbench/eval_modal.py
    modal run cfbench/eval_modal.py --adapter /mnt/halo/checkpoints_gptoss/cfbench-sft-v1-merged
    modal run cfbench/eval_modal.py --limit 10 --seeds 42
"""

from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("halo-cfbench-gptoss-eval")

CFBENCH_DIR = Path(__file__).resolve().parent
CFBENCH_CONTAINER = "/root/cfbench"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    # add_local_* last (Modal requirement)
    .add_local_dir(str(CFBENCH_DIR), CFBENCH_CONTAINER)
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    timeout=2 * 3600,
)
def evaluate(
    model: str = "openai/gpt-oss-20b",
    adapter: str = "",
    seeds: str = "42,43,44",
    temperature: float = 0.6,
    batch_size: int = 16,
    max_new_tokens: int = 2048,
    limit: int = 0,
    reasoning_effort: str = "medium",
    attn_implementation: str = "eager",
    ref_path: str = "",
    out: str = "eval_results.json",
) -> dict:
    import json
    import subprocess

    out_path = out if out.startswith("/") else f"/mnt/halo/cfbench_gptoss/{out}"
    cmd = [
        "python3",
        f"{CFBENCH_CONTAINER}/eval.py",
        "--model",
        model,
        "--seeds",
        seeds,
        "--temperature",
        str(temperature),
        "--batch-size",
        str(batch_size),
        "--max-new-tokens",
        str(max_new_tokens),
        "--attn-implementation",
        attn_implementation,
        "--out",
        out_path,
    ]
    if adapter:
        cmd += ["--adapter", adapter]
    if ref_path:
        cmd += ["--ref-path", ref_path]
    if reasoning_effort:
        cmd += ["--reasoning-effort", reasoning_effort]
    if limit > 0:
        cmd += ["--limit", str(limit)]

    # Streamed, not captured: a long generation run has to show its per-seed lines while it runs.
    p = subprocess.run(cmd, text=True, shell=False)
    if p.returncode != 0:
        return {"returncode": p.returncode}

    volume.commit()
    with open(out_path, encoding="utf-8") as f:
        report = json.load(f)
    print(json.dumps(report, indent=2), flush=True)
    return report
