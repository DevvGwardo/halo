#!/usr/bin/env python3
"""Merge a trained LoRA adapter with the base model and publish to Hugging Face.

The judge's rerun must load public weights with no tokens, so the submission
points at a public HF repo of MERGED weights (adapter + base, one repo).

Run AFTER training (checkpoint dirs are on the volume under
/mnt/halo/checkpoints/honestpatch-<tag>/checkpoint-*/):

    modal run honestpatch/train/upload_modal.py --adapter /mnt/halo/checkpoints/honestpatch-policy-.../checkpoint-XXX
    modal run honestpatch/train/upload_modal.py --adapter ... --repo DevGwardo/honestpatch-gemma4-26b-a4b-it-ablation

Cost: H200 ~10-15 min (load 52 GB base + adapter, merge, save, upload) => ~$1.25.
"""

from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"

app = modal.App("halo-honestpatch-upload")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=2 * 3600,
)
def upload(adapter: str, repo: str = "DevGwardo/honestpatch-gemma4-26b-a4b-it-honestpatch") -> dict:
    import time

    import torch
    from huggingface_hub import login
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    login()  # uses HF_TOKEN from the modal secret

    print(f"base: {MODEL_ID}  adapter: {adapter}  repo: {repo}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    )
    model = PeftModel.from_pretrained(model, adapter)
    model = model.merge_and_unload()
    print(f"merged in {time.time()-t0:.0f}s", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model.save_pretrained("/mnt/halo/tmp/merged", safe_serialization=True)
    tok.save_pretrained("/mnt/halo/tmp/merged")
    print("saved merged weights to volume tmp", flush=True)

    model.push_to_hub(repo, commit_message="HonestPatch merged weights (LoRA r=64 attention-only)")
    tok.push_to_hub(repo)
    volume.commit()
    print(f"pushed {repo} in {time.time()-t0:.0f}s total", flush=True)
    return {"repo": repo, "adapter": adapter, "elapsed_s": round(time.time() - t0)}
