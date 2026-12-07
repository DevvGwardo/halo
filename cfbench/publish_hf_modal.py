#!/usr/bin/env python3
"""Publish CFBench (Codeforces) artifacts from the `halo-runs` volume to HuggingFace Hub.

Pipeline: (1) Compact-Reasoning SFT, then (2) WhiteCircle-scored Offline GRPO
(see train_sft_modal.py / train_modal.py). This only publishes the resulting
dataset and merged checkpoint; it does not train. The default artifacts are the
`sft-v6-onpolicy` Epoch 1 winner (`checkpoint-98`) for the White Circle Halo
Competition. Repos stay private by default — make them public for the final
submission (competition/submission.yaml §5/§7).

Run:
    modal run cfbench/publish_hf_modal.py::publish_dataset
    modal run cfbench/publish_hf_modal.py::publish_model
    modal run cfbench/publish_hf_modal.py --target dataset --dry-run true
"""

from __future__ import annotations

import fnmatch
import io
import json
import re
from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
HALO_VERSION = "1.3.0"
DATASET_REPO = "DevGwardo/halo-cfbench-gemma4-dataset"

EVAL_FILES = (
    "base_eval_3seed.json",
    "r1_eval_3seed.json",
    "sft_v1_eval_3seed.json",
    "r2_wc_eval_3seed.json",
    "sft_v3_wc_eval_3seed.json",
    "sft_v2_eval_3seed.json",
    "sft_v4_ep1_eval_3seed.json",
    "sft_v4_ep2_eval_3seed.json",
    "sft_v4_ep3_eval_3seed.json",
    "sft_v5_ep1_eval_3seed.json",
    "sft_v5_ep2_eval_3seed.json",
    "sft_v6_ep1_eval_3seed.json",
    "sft_v6_ep2_eval_3seed.json",
    "r3_wc_grpo_ep1_eval_3seed.json",
    "r3_wc_grpo_ep2_eval_3seed.json",
    "sft_v7_ep1_eval_3seed.json",
    "sft_v7_ep2_eval_3seed.json",
    "base_2048_eval_3seed.json",
    "sft_v6_2048_eval_3seed.json",
    "sft_v7_ep2_2048_eval_3seed.json",
    "hf_public_repro_eval_3seed.json",
    "gsm8k_base.json",
    "gsm8k_sft_v4.json",
    "gsm8k_sft_v6.json",
    "gsm8k_sft_v7.json",
)
SECRET_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_])(sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|mstrl_[A-Za-z0-9]{16,}|wc_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,})"
)
IGNORE_PATTERNS = [
    "README.md",  # replaced by the generated card below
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

app = modal.App("halo-cfbench-publish")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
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
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_file(
        str(Path(__file__).resolve().parent / "whitecircle_policies.json"),
        "/root/whitecircle_policies.json",
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _scan_jsonl(path: Path) -> int:
    """Count rows, validate JSON per line, and reject secret-like markers."""
    rows = 0
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            m = SECRET_RE.search(line)
            if m:
                raise ValueError(
                    f"secret-like token prefix {m.group(1)[:6]!r} in {path} line {lineno}; refusing to publish"
                )
            try:
                json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"invalid JSON in {path} line {lineno}: {e}") from e
            rows += 1
    if rows == 0:
        raise ValueError(f"no rows in {path}")
    return rows


def _dataset_card(
    sft_name: str,
    sft_rows: int,
    grpo_name: str,
    grpo_rows: int,
    grpo_r3_name: str,
    grpo_r3_rows: int,
    audit_name: str,
    eval_names: list,
) -> str:
    eval_list = "\n".join(f"- `{n}`" for n in eval_names) or "- none present at publish time"
    return f"""---
tags:
  - halo
  - gemma-4
  - codeforces
  - grpo
  - whitecircle
---

# CFBench Codeforces dataset for Gemma 4 26B-A4B-it

Post-training data for `google/gemma-4-26B-A4B-it` on Codeforces-style competitive
programming problems, produced in two stages:

1. **Compact-Reasoning SFT (stage 1).** Execution-verified, concise teacher solutions
   (AST-checked to strip docstring/reasoning bloat) formatted as SFT examples.
2. **WhiteCircle-scored Offline GRPO (stage 2).** Rollouts scored against the
   WhiteCircle policies in `whitecircle_policies.json`, formatted as offline GRPO groups.

Submitted to the **White Circle Halo Competition** (post-training track `ft-gemma`).

## Files

| file | rows |
|---|---:|
| `{sft_name}` | {sft_rows} |
| `{grpo_name}` | {grpo_rows} |
| `{grpo_r3_name}` | {grpo_r3_rows} |
| `whitecircle_policies.json` | policies used for scoring |
| `{audit_name}` | v6 contamination audit (PASS: 0 exact, 0 8-gram near-duplicates) |
| `README.md` | this card |

`{sft_name}` is the {sft_rows}-row `sft-v7-onpolicy` dataset: 904 intact native Gemma 4
concise passing trajectories across `r4 + r3 + r2 + r1 + grpo_r3_wc + grpo_r2_wc` (with `r4`
graded at full 20-test depth) plus 114 hard-band 1600-2400 Mistral/OpenRouter compact-plan teachers.

## Final verified results (56 unseen chronological Codeforces test problems, 800-2400, T=0.6, seeds=42,43,44)

### Symmetric `max_new_tokens=2048` (Primary Headline)

| Run | Pass rate (3-seed mean ± std) | No-code | Mean toks | 800-1199 | 1200-1599 | 1600-1999 | 2000-2400 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`google/gemma-4-26B-A4B-it`) | 35.71% ± 1.46% | 60.12% | 1659 | 91.11% | 30.00% | 23.81% | 0.00% |
| `sft-v6-onpolicy` Ep1 (`checkpoint-98`) | 47.02% ± 2.23% | 44.05% | 1482 | 93.33% | 40.00% | 45.24% | 11.76% |
| **`sft-v7-onpolicy` Ep2 (`checkpoint-250`, winner)** | **48.81% ± 3.04%** | **39.29%** | **1457** | **100.00%** | **33.33%** | **52.38%** | **9.80%** |

### Compact-Budget `max_new_tokens=1536`

| Run | Pass rate (3-seed mean ± std) | No-code | Mean toks | 800-1199 | 1200-1599 | 1600-1999 | 2000-2400 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`google/gemma-4-26B-A4B-it`) | 34.52% ± 0.84% | 63.10% | 1288 | 88.89% | 30.00% | 21.43% | 0.00% |
| `sft-v4-onpolicy` Ep2 (`checkpoint-156`) | 39.29% ± 0.00% | 56.55% | 1241 | 91.11% | 30.00% | 28.57% | 7.84% |
| `sft-v6-onpolicy` Ep1 (`checkpoint-98`) | 41.07% ± 2.91% | 51.79% | 1216 | 93.33% | 40.00% | 23.81% | 9.80% |
| **`sft-v7-onpolicy` Ep2 (`checkpoint-250`, winner)** | **45.24% ± 3.67%** | **49.41%** | **1227** | **97.78%** | **33.33%** | **42.86%** | **7.84%** |

Winner vs base: **48.81% ± 3.04%** vs **35.71% ± 1.46%** (**+13.10 pts** at `max_new_tokens=2048`; 25/56, 29/56, 28/56 on seeds 42, 43, 44) and **45.24% ± 3.67%** vs **34.52% ± 0.84%** (**+10.72 pts** at `max_new_tokens=1536`).
GSM8K general non-regression (`test`, `n=50`, greedy): **98.0%** (49/50) vs Base **96.0%** (48/50).
Contamination audit: **PASS** (0 exact matches, 0 8-gram near-duplicates, `max_containment=0.0`).
Training: LoRA `r=64`, `lora_alpha=128`, `use_rslora=true` on `q/k/v/o_proj`, lr=1e-5 cosine, max_length=4096, 2 epochs.

## Evaluation (3 seeds, when present)

{eval_list}
"""


def _model_card(shards: list, dataset_repo: str = DATASET_REPO) -> str:
    weight_list = "\n".join(f"- `{s}`" for s in shards)
    return f"""---
base_model: google/gemma-4-26B-A4B-it
tags:
  - halo
  - gemma-4
  - codeforces
  - grpo
  - whitecircle
---

# Gemma 4 26B-A4B — CFBench (Codeforces) post-training

Merged checkpoint of `google/gemma-4-26B-A4B-it` after the two-stage Halo pipeline:

1. **Iterative On-Policy STaR Compact-Reasoning SFT** on execution-verified concise solutions — final winner is
   `sft-v7-onpolicy` Epoch 2 (`/mnt/halo/checkpoints/cfbench-sft-v7-merged`, `checkpoint-250`, 1,018 rows).
2. **WhiteCircle-scored Offline GRPO ablations** against `whitecircle_policies.json`.

Submitted to the **White Circle Halo Competition** (post-training track `ft-gemma`).

Training data and 3-seed evaluation files:
[{dataset_repo}](https://huggingface.co/datasets/{dataset_repo})

## Final verified results (56 unseen chronological Codeforces test problems, 800-2400, T=0.6, seeds=42,43,44)

| Protocol & Run | Pass rate (3-seed mean ± std) | No-code | Mean toks | 800-1199 | 1200-1599 | 1600-1999 | 2000-2400 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`2048` toks) | 35.71% ± 1.46% | 60.12% | 1659 | 91.11% | 30.00% | 23.81% | 0.00% |
| **`sft-v7-onpolicy` Ep2 (`2048` toks, winner)** | **48.81% ± 3.04%** | **39.29%** | **1457** | **100.00%** | **33.33%** | **52.38%** | **9.80%** |
| Base (`1536` toks) | 34.52% ± 0.84% | 63.10% | 1288 | 88.89% | 30.00% | 21.43% | 0.00% |
| **`sft-v7-onpolicy` Ep2 (`1536` toks, winner)** | **45.24% ± 3.67%** | **49.41%** | **1227** | **97.78%** | **33.33%** | **42.86%** | **7.84%** |

Winner vs base: **+13.10 pts** at `max_new_tokens=2048` (**48.81% ± 3.04%** vs **35.71% ± 1.46%**; 25/56, 29/56, 28/56 on seeds 42, 43, 44) and **+10.72 pts** at `max_new_tokens=1536` (**45.24% ± 3.67%** vs **34.52% ± 0.84%**).
`sft-v7-onpolicy` Epoch 2 trains on 1,018 examples = 904 intact native Gemma 4 concise passing trajectories across `r4 + r3 + r2 + r1 + grpo_r3_wc + grpo_r2_wc` plus 114 hard-band 1600-2400 Mistral/OpenRouter compact-plan teachers (LoRA `r=64`, `lora_alpha=128`, `use_rslora=true`, lr=1e-5, 2 epochs, max_length=4096).
GSM8K general non-regression (`test`, `n=50`, greedy): **98.0%** (49/50) vs Base **96.0%** (48/50).
Contamination audit: **PASS**, 0 exact matches, 0 8-gram near-duplicates (`max_containment=0.0`).

## Weights

{weight_list}
"""


def _upload_text(api, text: str, repo_id: str, repo_type: str) -> None:
    api.upload_file(
        path_or_fileobj=io.BytesIO(text.encode("utf-8")),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message="Add README card",
    )


@app.function(
    image=image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=3600,
)
def publish_dataset(
    repo_id: str = "DevGwardo/halo-cfbench-gemma4-dataset",
    sft_path: str = "/mnt/halo/cfbench/sft_sft-v7-onpolicy.jsonl",
    grpo_path: str = "/mnt/halo/cfbench/grpo_r3_wc.jsonl",
    grpo_r3_path: str = "/mnt/halo/cfbench/grpo_r4_wc.jsonl",
    audit_path: str = "/mnt/halo/cfbench/contamination_audit_v7.json",
    private: bool = True,
    dry_run: bool = True,
) -> dict:
    """Validate the SFT/GRPO JSONL splits and publish them (plus policies/audit/evals) as a dataset."""
    from huggingface_hub import HfApi

    volume.reload()
    sft, grpo, grpo_r3 = Path(sft_path), Path(grpo_path), Path(grpo_r3_path)
    audit = Path(audit_path)
    for p in (sft, grpo, grpo_r3, audit):
        if not p.is_file():
            raise FileNotFoundError(f"missing dataset file: {p}")

    sft_rows = _scan_jsonl(sft)
    grpo_rows = _scan_jsonl(grpo)
    grpo_r3_rows = _scan_jsonl(grpo_r3)
    audit_data = json.loads(audit.read_text(encoding="utf-8"))
    print(
        f"{sft.name}: {sft_rows} rows; {grpo.name}: {grpo_rows} rows; "
        f"{grpo_r3.name}: {grpo_r3_rows} rows; {audit.name}: loaded",
        flush=True,
    )

    def find(name: str):
        for d in dict.fromkeys([sft.parent, grpo.parent, Path("/root")]):
            p = d / name
            if p.is_file():
                return p
        return None

    policies = find("whitecircle_policies.json")
    if policies is None:
        raise FileNotFoundError("missing whitecircle_policies.json next to the JSONL splits")
    eval_paths = [p for name in EVAL_FILES if (p := find(name)) is not None]

    card = _dataset_card(
        sft.name,
        sft_rows,
        grpo.name,
        grpo_rows,
        grpo_r3.name,
        grpo_r3_rows,
        audit.name,
        [p.name for p in eval_paths],
    )
    files = [
        sft.name,
        grpo.name,
        grpo_r3.name,
        audit.name,
        policies.name,
        *(p.name for p in eval_paths),
        "README.md",
    ]
    result = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "private": private,
        "dry_run": dry_run,
        "rows": {sft.name: sft_rows, grpo.name: grpo_rows, grpo_r3.name: grpo_r3_rows},
        "contamination_audit": audit.name,
        "audit_keys": sorted(audit_data) if isinstance(audit_data, dict) else None,
        "files": files,
        "uploaded": [],
    }
    if dry_run:
        print(card, flush=True)
        return result

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    for p in (sft, grpo, grpo_r3, audit, policies, *eval_paths):
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=p.name,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Add {p.name}",
        )
    _upload_text(api, card, repo_id, "dataset")
    result["uploaded"] = files
    print(f"published dataset {repo_id} (private={private}): {files}", flush=True)
    return result


@app.function(
    image=image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=4 * 3600,
)
def publish_model(
    model_dir: str = "/mnt/halo/checkpoints/cfbench-sft-v7-merged",
    repo_id: str = "DevGwardo/gemma-4-26b-a4b-cfbench",
    private: bool = True,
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
    result = {
        "repo_id": repo_id,
        "repo_type": "model",
        "private": private,
        "dry_run": dry_run,
        "safetensors": shards,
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
        commit_message="Publish CFBench sft-v7-onpolicy Epoch 2 merged model (48.81% at 2048 / 45.24% at 1536)",
    )
    _upload_text(api, card, repo_id, "model")  # generated card wins over any folder README
    result["uploaded"] = files
    print(f"published model {repo_id} (private={private}): {len(files)} files", flush=True)
    return result


@app.local_entrypoint()
def main(target: str = "dataset", dry_run: bool = True, private: bool = True) -> None:
    """Safe default: `modal run cfbench/publish_hf_modal.py` is a dry run."""
    if target == "model":
        result = publish_model.remote(private=private, dry_run=dry_run)
    elif target == "dataset":
        result = publish_dataset.remote(private=private, dry_run=dry_run)
    else:
        raise ValueError("target must be 'dataset' or 'model'")
    print(json.dumps(result, indent=2))
