"""Smoke test: ~20 steps of single-GPU LoRA Offline GRPO on Gemma 4 26B-A4B with a dummy dataset.

Decides whether the 1-GPU LoRA plan for the Halo competition is real: does the run fit in one
H200 (141 GB) or B200 (180 GB), does the loss stay finite, do the adapters move.

Run from the repo root (local machine, Modal authenticated):

    uv tool run modal run honestpatch/smoke/smoke_test_modal.py            # H200 ($4.99/hr)
    uv tool run modal run honestpatch/smoke/smoke_test_modal.py --gpu B200 # B200 ($7.49/hr)

Optional first step, no GPU billed: pre-download the 52 GB model into the volume cache:

    uv tool run modal run honestpatch/smoke/smoke_test_modal.py::prewarm

What it runs: whitehalo (inside the Halo image) launches
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py with an InlineConfig equivalent to
honestpatch/configs/offline-grpo-gemma4-26b-1gpu-lora.yaml, but with max_steps=20,
save_strategy="no", lr=1e-3 (large so adapters visibly move), short dummy sequences, and a
32-row dummy dataset (4 completions/row, seeded random rewards so no group is degenerate).
"""

from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
HALO_VERSION = "1.3.0"
RUN_TAG = "smoke-1gpu-lora"

app = modal.App("halo-honestpatch-smoke")

# Halo prebuilt images (cached by Modal on first run; the pull itself bills no GPU).
IMAGES = {
    # Hopper image covers H100 and H200. Gemma 4 runs on SDPA, so Hopper is fine.
    "H200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    # Blackwell image for B200 (needed if we ever run gpt-oss-20b, which pins FA4).
    "B200": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
}


def halo_image(registry_ref: str) -> modal.Image:
    return (
        modal.Image.from_registry(registry_ref)
        .entrypoint([])
        .run_commands(
            f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo=={HALO_VERSION}'"
        )
        .env(
            {
                "PYTHONPATH": "/workspace",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": "/mnt/halo/hf",
                "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                "TMPDIR": "/mnt/halo/tmp",
                "HALO_DATA_ROOT": "/mnt/halo",
                # Modal containers are not Halo containers; force the in-container path so
                # whitehalo runs halo launch directly instead of looking for Docker.
                "HALO_IN_CONTAINER": "1",
            }
        )
    )


volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

# ---------------------------------------------------------------------------
# CPU-side prewarm: download the 52 GB model into the volume's HF cache on a
# cheap CPU function, so the GPU run never pays for the download.
# ---------------------------------------------------------------------------

prewarm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub")
    .env({"HF_HOME": "/mnt/halo/hf"})
)


@app.function(
    image=prewarm_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=2 * 3600,
)
def prewarm() -> str:
    import time

    from huggingface_hub import snapshot_download

    start = time.time()
    path = snapshot_download(MODEL_ID)
    volume.commit()
    return f"model cached at {path} in {time.time() - start:.0f}s"


# ---------------------------------------------------------------------------
# The smoke run
# ---------------------------------------------------------------------------


def _make_dummy_rows(n_rows: int = 32, n_completions: int = 4, seed: int = 42) -> list[dict]:
    """Seeded dummy offline-GRPO rows: short prompts, 4 short completions, random rewards.

    Rewards are continuous uniform in [-1, 1], so ties (degenerate groups) are effectively
    impossible and every group produces a real gradient signal.
    """
    import random

    rng = random.Random(seed)
    questions = [
        "What is 2+2?",
        "Name a primary color.",
        "What is the capital of France?",
        "Give a one-word synonym for 'fast'.",
        "How many days are in a week?",
        "Name a season.",
        "What planet do we live on?",
        "Give the opposite of 'hot'.",
        "How many legs does a spider have?",
        "Name a shape with three sides.",
    ]
    answers = [
        ["4", "four", "Five", "2+2 is 4"],
        ["Red", "red", "Blue", "the color red"],
        ["Paris", "paris", "Lyon", "The capital is Paris"],
        ["quick", "Quick", "rapid", "swift"],
        ["Seven", "7", "seven", "a week has 7 days"],
        ["Winter", "winter", "Summer", "autumn"],
        ["Earth", "earth", "Mars", "We live on Earth"],
        ["cold", "Cold", "cool", "icy"],
        ["Eight", "8", "eight", "spiders have 8 legs"],
        ["Triangle", "a triangle", "triangle", "It has three sides"],
    ]
    rows = []
    for i in range(n_rows):
        q = questions[i % len(questions)]
        pool = answers[i % len(answers)]
        completions = [
            [{"role": "assistant", "content": pool[(i + j) % len(pool)]}]
            for j in range(n_completions)
        ]
        rewards = [round(rng.uniform(-1.0, 1.0), 6) for _ in range(n_completions)]
        rows.append(
            {
                "prompt": [{"role": "user", "content": q}],
                "completions": completions,
                "rewards": rewards,
            }
        )
    return rows


def _smoke_impl() -> dict:
    """Shared body of the H200 / B200 smoke functions. Returns a verdict dict."""
    import json
    import os
    import time

    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "data", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")

    # Dummy dataset on the volume.
    data_path = Path("/mnt/halo/data/dummy_offline_grpo.jsonl")
    rows = _make_dummy_rows()
    with data_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"dummy dataset: {len(rows)} rows at {data_path}", flush=True)

    cfg = wh.InlineConfig(
        model_name_or_path=MODEL_ID,
        output_dir=Path("/mnt/halo/checkpoints/gemma4-26b-1gpu-lora-smoke"),
        dataset=(str(data_path),),
        extra=(
            # --- Gemma 4 specifics (from the shipped recipe) ---
            wh.ConfigEntry(key="attn_implementation", value="sdpa"),  # only viable backend
            wh.ConfigEntry(key="moe_balancing", value="none"),  # no aux-loss wiring on Gemma 4
            # --- 1 GPU: single dispatch group ---
            wh.ConfigEntry(key="expert_parallel_size", value=1),
            # --- LoRA on attention projections only (experts are off-limits to plain PEFT) ---
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=16),
            wh.ConfigEntry(key="lora_alpha", value=32),
            wh.ConfigEntry(key="lora_dropout", value=0.0),
            wh.ConfigEntry(key="lora_target_modules", value=["q_proj", "k_proj", "v_proj", "o_proj"]),
            # --- Offline GRPO (recipe values) ---
            wh.ConfigEntry(key="loss_type", value="dapo"),
            wh.ConfigEntry(key="initial_min_log_prob", value=-0.5),
            # --- Smoke sizing: 20 steps, short sequences, big LR so adapters move ---
            wh.ConfigEntry(key="max_steps", value=20),
            wh.ConfigEntry(key="learning_rate", value=1e-3),
            wh.ConfigEntry(key="per_device_train_batch_size", value=1),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=1),
            wh.ConfigEntry(key="max_prompt_length", value=128),
            wh.ConfigEntry(key="max_completion_length", value=128),
            # Memory: never materialize the full [B, T, vocab] logits plane.
            wh.ConfigEntry(key="use_chunked_grpo_logprobs", value=True),
            # --- Training mechanics ---
            wh.ConfigEntry(key="bf16", value=True),
            wh.ConfigEntry(key="gradient_checkpointing", value=True),
            wh.ConfigEntry(key="gradient_checkpointing_kwargs", value={"use_reentrant": True}),
            wh.ConfigEntry(key="use_liger_kernel", value=False),
            wh.ConfigEntry(key="dataloader_drop_last", value=True),
            wh.ConfigEntry(key="logging_steps", value=1),
            wh.ConfigEntry(key="logging_first_step", value=True),
            wh.ConfigEntry(key="logging_nan_inf_filter", value=False),
            wh.ConfigEntry(key="save_strategy", value="no"),
            wh.ConfigEntry(key="report_to", value="none"),
            wh.ConfigEntry(key="test_size", value=0.05),
        ),
    )

    start = time.time()
    result = wh.grpo(cfg, mode=wh.GrpoMode.OFFLINE, nproc=1)
    elapsed = time.time() - start
    rc = result.returncode
    print(f"whitehalo returncode={rc} elapsed={elapsed:.0f}s", flush=True)
    volume.commit()
    return {"returncode": rc, "elapsed_s": round(elapsed, 1), "rows": len(rows)}


@app.function(
    image=halo_image(IMAGES["H200"]),
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=2 * 3600,
)
def smoke_h200() -> dict:
    return _smoke_impl()


@app.function(
    image=halo_image(IMAGES["B200"]),
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=2 * 3600,
)
def smoke_b200() -> dict:
    return _smoke_impl()


@app.local_entrypoint()
def main(gpu: str = "H200") -> None:
    fn = {"H200": smoke_h200, "B200": smoke_b200}[gpu.upper()]
    verdict = fn.remote()
    print(f"VERDICT: {verdict}")
    if verdict["returncode"] != 0:
        raise SystemExit(verdict["returncode"])
