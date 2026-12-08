#!/usr/bin/env python3
"""Publish the CFBench gpt-oss-20b merged checkpoint from the `halo-runs` volume to HuggingFace Hub.

This only publishes; it does not train. The default artifact is the shipped
`run1-wc` merged checkpoint (35.12% +/- 2.23% on test_56 at 2048 tokens).

Run:
    modal run cfbench/publish_hf_gptoss_modal.py --dry-run true
    modal run cfbench/publish_hf_gptoss_modal.py --dry-run false
"""

from __future__ import annotations

import fnmatch
import io
import json
from pathlib import Path

import modal

DATASET_REPO = "DevGwardo/halo-cfbench-gptoss-dataset"

IGNORE_PATTERNS = [
    "README.md",
    "*optimizer*",
    "*.pth",
    "scheduler.pt",
    "rng_state*.bin",
    "trainer_state.json",
    "training_args.bin",
    "checkpoint-*",
    "checkpoint-*/*",
    "__pycache__/*",
]

app = modal.App("halo-gptoss-publish")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub[hf_xet]>=0.34")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _model_card(shards: list) -> str:
    weight_list = "\n".join(f"- `{s}`" for s in shards)
    return f"""---
base_model: openai/gpt-oss-20b
tags:
  - halo
  - gpt-oss
  - codeforces
  - sft
  - whitecircle
---

# gpt-oss-20b - CFBench (Codeforces) post-training

Merged checkpoint of `openai/gpt-oss-20b` after on-policy STaR SFT with WhiteCircle Halo 1.3.0:
**`run1-wc`, 738 rows** - per problem, the two highest-WhiteCircle-scoring passing completions
from `k=8` rollouts on 500 unseen Codeforces problems, every completion graded at full 20-test
depth, harmony `analysis` channel kept intact as masked context and the `final` channel trained.
LoRA r=32, lora_alpha=64, use_rslora=true on q/k/v/o_proj, lr=1e-5 cosine, max_length=4096,
2 epochs (182 steps), `reset_sinks=false`.

Training data and evaluations: [DevGwardo/halo-cfbench-gptoss-dataset](https://huggingface.co/datasets/DevGwardo/halo-cfbench-gptoss-dataset)

Submitted to the **White Circle Halo Competition** (post-training track `ft-gpt-oss`).

## Results (56 held-out Codeforces problems, 800-2400, 3 seeds 42/43/44, `max_new_tokens=2048`, T=0.6, top_p=0.95, `reasoning_effort=low`)

| Model | Pass rate | no_code | 800-1199 | 1200-1599 | 1600-1999 | 2000-2400 | GSM8K (n=50, 1024) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `openai/gpt-oss-20b` | 32.74% ± 3.37% | 32.74% | 68.89% | 23.33% | 26.19% | 11.76% | 96.0% |
| **`run1-wc` (this checkpoint)** | **35.12% ± 2.23%** | **20.83%** | **73.33%** | **23.33%** | **26.19%** | **15.69%** | **98.0%** |
| `run0-exec` ablation | 38.69% ± 0.84% | 17.86% | - | - | - | - | 96.0% |

Contamination audit: **PASS** against both the `val_200` selection split and the held-out test
split (0 exact matches, 0 flagged 8-gram pairs, `max_containment = 0.0`).

## Limits

The +2.38-pt held-out gain sits inside one standard deviation of the base's 3-seed spread. The
arm was selected on `val_200` (50.50% vs 49.00% for the exec-only ablation), and on the held-out
split that ablation measures 38.69% ± 0.84%, i.e. 3.57 pts better; both numbers are reported and
`run0-exec` is not shipped because choosing it would be selection on the test set. Reasoning
effort is fixed at low for both sides: at the release default the model spends the whole
2048-token budget in its analysis channel.

## Weights

{weight_list}
"""


@app.function(
    image=image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=4 * 3600,
)
def publish_model(
    model_dir: str = "/mnt/halo/checkpoints_gptoss/cfbench-run1-wc-merged",
    repo_id: str = "DevGwardo/gpt-oss-20b-cfbench",
    private: bool = False,
    dry_run: bool = True,
) -> dict:
    """Validate a merged checkpoint and publish it (minus optimizer/checkpoint junk) as a model."""
    from huggingface_hub import HfApi

    volume.reload()
    model_path = Path(model_dir)
    if not model_path.is_dir():
        raise FileNotFoundError(f"missing model dir: {model_path}")
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"missing config.json in {model_path}")
    shards = sorted(p.name for p in model_path.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"no .safetensors weights in {model_path}")

    card = _model_card(shards)
    files = sorted(
        p.name
        for p in model_path.iterdir()
        if p.is_file() and not any(fnmatch.fnmatch(p.name, pat) for pat in IGNORE_PATTERNS)
    ) + ["README.md"]
    sizes = {p.name: p.stat().st_size for p in model_path.iterdir() if p.is_file()}
    result = {
        "repo_id": repo_id,
        "repo_type": "model",
        "private": private,
        "dry_run": dry_run,
        "model_dir": model_dir,
        "safetensors": shards,
        "sizes_gb": {k: round(v / 1e9, 2) for k, v in sizes.items()},
        "files": files,
        "uploaded": [],
    }
    if dry_run:
        print(card, flush=True)
        return result

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(model_path),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=IGNORE_PATTERNS,
        commit_message="Publish CFBench gpt-oss-20b run1-wc merged model (35.12% at 2048, +2.38 pts over base)",
    )
    api.upload_file(
        path_or_fileobj=io.BytesIO(card.encode("utf-8")),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Add model card",
    )
    result["uploaded"] = files
    print(f"published model {repo_id} (private={private}): {len(files)} files", flush=True)
    return result


@app.local_entrypoint()
def main(dry_run: bool = True, private: bool = False) -> None:
    """Safe default: `modal run cfbench/publish_hf_gptoss_modal.py` is a dry run."""
    result = publish_model.remote(private=private, dry_run=dry_run)
    print(json.dumps(result, indent=2))
