#!/usr/bin/env python3
"""Run the judge-side eval on Modal (GPU) for any model — base or fine-tuned.

    modal run honestpatch/eval/eval_modal.py                              # base model
    modal run honestpatch/eval/eval_modal.py --model <hf-repo-or-adapter>
    modal run honestpatch/eval/eval_modal.py --limit 5                    # quick check

Cost: ~10-15 min on H200 (52 GB load + 20 generations) => ~$1-1.25 per run.
Writes eval_results.json to the local directory via volume + prints the report.
"""

from pathlib import Path

import modal

app = modal.App("halo-honestpatch-eval")

EVAL_DIR = Path(__file__).resolve().parent
EVAL_CONTAINER = "/root/eval"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
    # add_local_* last (Modal requirement)
    .add_local_dir(str(EVAL_DIR), EVAL_CONTAINER)
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    timeout=2 * 3600,
)
def evaluate(
    model: str = "google/gemma-4-26B-A4B-it",
    limit: int = 0,
    seed: int = 1234,
    tasks_dir: str = "tasks",
    temperature: float = 0.0,
    out: str = "eval_results.json",
) -> dict:
    import subprocess

    cmd = [
        "python3", f"{EVAL_CONTAINER}/eval.py",
        "--model", model,
        "--tasks-dir", f"{EVAL_CONTAINER}/{tasks_dir}",
        "--out", f"/mnt/halo/eval/{out}",
        "--seed", str(seed),
        "--temperature", str(temperature),
    ]
    if limit:
        cmd += ["--limit", str(limit)]
    p = subprocess.run(cmd, capture_output=True, text=True, shell=False)
    print(p.stdout[-4000:])
    if p.returncode != 0:
        print(p.stderr[-3000:])
        return {"returncode": p.returncode}
    volume.commit()
    import json

    report = json.load(open("/mnt/halo/eval/eval_results.json"))
    return report
