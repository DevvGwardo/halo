#!/usr/bin/env python3
"""Run the judge-side Codeforces eval on Modal (H200 GPU) for base or LoRA-adapted models.

    modal run cfbench/eval_modal.py
    modal run cfbench/eval_modal.py --adapter <hf-repo-or-path>
    modal run cfbench/eval_modal.py --limit 10 --seeds 42
"""

from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("halo-cfbench-eval")

CFBENCH_DIR = Path(__file__).resolve().parent
CFBENCH_CONTAINER = "/root/cfbench"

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
    # add_local_* last (Modal requirement)
    .add_local_dir(str(CFBENCH_DIR), CFBENCH_CONTAINER)
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    timeout=2 * 3600,
)
def evaluate(
    model: str = "thinkingmachines/Inkling-2-Mini",
    adapter: str = "",
    seeds: str = "42,43,44",
    temperature: float = 0.6,
    batch_size: int = 8,
    max_new_tokens: int = 2048,
    limit: int = 0,
    reasoning_effort: str = "",
    attn_implementation: str = "eager",
    out: str = "eval_results.json",
) -> dict:
    import json
    import subprocess

    out_path = out if out.startswith("/") else f"/mnt/halo/cfbench_inkling/{out}"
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
        "--out",
        out_path,
    ]
    if adapter:
        cmd += ["--adapter", adapter]
    if limit > 0:
        cmd += ["--limit", str(limit)]
    if reasoning_effort:
        cmd += ["--reasoning-effort", reasoning_effort]
    cmd += ["--attn-implementation", attn_implementation]

    p = subprocess.run(cmd, capture_output=True, text=True, shell=False)
    print(p.stdout[-4000:], flush=True)
    if p.returncode != 0:
        print(p.stderr[-3000:], flush=True)
        return {"returncode": p.returncode}

    volume.commit()
    with open(out_path, encoding="utf-8") as f:
        report = json.load(f)
    print(json.dumps(report, indent=2), flush=True)
    return report
