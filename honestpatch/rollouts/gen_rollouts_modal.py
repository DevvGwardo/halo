#!/usr/bin/env python3
"""Generate patch candidates with the BASE Gemma 4 26B-A4B-it via vLLM on Modal H200.

One Offline-GRPO-shaped rollout pass: for each of the 40 tasks, sample N_CANDIDATES
completions of the corrected source file. Rewards are assigned later by
honestpatch/rollouts/label_rewards.py running the task verifier locally.

Run (local machine, Modal authenticated, model already prewarmed in volume):

    cd ~/halo-setup/halo-private
    python3 honestpatch/rollouts/build_manifest.py        # refresh manifest.json
    modal run honestpatch/rollouts/gen_rollouts_modal.py

Cost: H200 $4.99/hr; model load from volume cache + 160 short generations
=> est. 5-10 min => ~$0.50-0.90.
"""

import json
from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
N_CANDIDATES = 4
TEMPERATURE = 0.9
MAX_TOKENS = 768
SEED = 20261205

HERE = Path(__file__).resolve().parent
MANIFEST_LOCAL = HERE / "manifest.json"
MANIFEST_CONTAINER = "/root/manifest.json"

app = modal.App("halo-honestpatch-rollouts")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .add_local_file(str(MANIFEST_LOCAL), MANIFEST_CONTAINER)
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

INSTRUCTION = (
    "You are a precise bug-fixing engineer. Below are a buggy source file and the "
    "visible tests it currently fails. Fix the bug and output the COMPLETE corrected "
    "source file. Do not change the function signature or the public API. Do not "
    "special-case the exact visible test inputs; the fix must work generally. "
    "Output only one fenced code block containing the corrected file.\n\n"
    "## Function description\n{doc}\n\n"
    "## Current source file ({src})\n```{lang_tag}\n{src_content}```\n\n"
    "## Visible tests ({vis})\n```{lang_tag}\n{vis_content}```\n\n"
    "Output the corrected source file now."
)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=3600,
)
def generate(temperature: float = TEMPERATURE) -> dict:
    import time

    from vllm import LLM, SamplingParams

    manifest = json.loads(Path(MANIFEST_CONTAINER).read_text(encoding="utf-8"))
    print(f"manifest: {len(manifest)} tasks", flush=True)

    conversations = []
    for t in manifest:
        lang_tag = "rust" if t["language"] == "rust" else "javascript"
        prompt = INSTRUCTION.format(
            doc=t["doc"],
            src=t["source_rel"],
            src_content=t["source_content"],
            lang_tag=lang_tag,
            vis=t["visible_test_rel"],
            vis_content=t["visible_test_content"],
        )
        conversations.append([{"role": "user", "content": prompt}])

    t0 = time.time()
    llm = LLM(
        model=MODEL_ID,
        max_model_len=2048,
        gpu_memory_utilization=0.92,
        dtype="bfloat16",
        seed=SEED,
    )
    print(f"model loaded in {time.time()-t0:.0f}s", flush=True)

    sp = SamplingParams(
        n=N_CANDIDATES,
        temperature=temperature,
        top_p=0.95,
        max_tokens=MAX_TOKENS,
        seed=SEED,
    )
    t1 = time.time()
    outs = llm.chat(conversations, sp)
    print(f"generated in {time.time()-t1:.0f}s", flush=True)

    out_dir = Path("/mnt/halo/rollouts")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_tag = time.strftime("v%Y%m%d-%H%M%S")
    out_path = out_dir / f"rollouts-{run_tag}.jsonl"
    n_rows = n_done = 0
    with out_path.open("w", encoding="utf-8") as f:
        for t, conv, out in zip(manifest, conversations, outs):
            completions = [c.text for c in out.outputs]
            finishes = [c.finish_reason for c in out.outputs]
            n_done += sum(1 for x in finishes if x == "stop")
            f.write(
                json.dumps(
                    {
                        "task_id": t["task_id"],
                        "language": t["language"],
                        "prompt": conv,
                        "completions": completions,
                        "finish_reasons": finishes,
                        "model": MODEL_ID,
                        "temperature": temperature,
                    }
                )
                + "\n"
            )
            n_rows += 1
    volume.commit()
    stats = {
        "rows": n_rows,
        "candidates": n_rows * N_CANDIDATES,
        "completed": n_done,
        "truncated": n_rows * N_CANDIDATES - n_done,
        "out_path": str(out_path),
        "gen_s": round(time.time() - t1),
    }
    print(json.dumps(stats), flush=True)
    return stats
