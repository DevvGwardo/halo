#!/usr/bin/env python3
"""Merge one LoRA checkpoint, or a soup of several, into a standalone model on Modal (1x H200).

Every checkpoint that reaches `cfbench/eval_vllm_modal.py` is read as a plain HF directory, so a
LoRA checkpoint passes through here first. A merge and a soup are the same arithmetic: add
`B @ A * alpha / sqrt(r)` (the rank-scaled `rslora` delta) once per checkpoint, weighted. A soup
therefore averages the deltas exactly, with no SVD truncation and no change of shape.

The output keeps the three things `cfbench/eval.py` and the vLLM fast eval depend on, and the job
refuses to finish without them: the `Gemma4ForConditionalGeneration` architecture, a processor
that loads, and the `<|channel>thought\\n<channel|>` thinking-off tail of `apply_chat_template`.

`--verify-against` compares sampled tensors against a reference merged directory, which is how a
merge is proved equivalent to one produced by the project's earlier tooling.

Run:
    modal run cfbench/merge_ckpt_modal.py --tag sft-v8-wc-merged \
        --adapters /mnt/halo/checkpoints/cfbench-ab-arm-wc/checkpoint-212
    modal run cfbench/merge_ckpt_modal.py --tag sft-v8-soup --overwrite \\
        --adapters /mnt/halo/checkpoints/cfbench-sft-v8-run1/checkpoint-588,/mnt/halo/checkpoints/cfbench-sft-v8-run2/checkpoint-588 \\
        --weights 0.5,0.5
    modal run cfbench/merge_ckpt_modal.py --tag merge-selftest \\
        --adapters /mnt/halo/checkpoints/cfbench-sft-v7-onpolicy/checkpoint-250 \\
        --verify-against /mnt/halo/checkpoints/cfbench-sft-v7-merged
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
TEMPLATE_TAIL = "<|channel>thought\n<channel|>"
PROCESSOR_FILES = ("chat_template.jinja", "processor_config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json")
ADAPTER_PREFIX = "base_model.model."
ADAPTED_TENSOR_SUFFIXES = ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight")

app = modal.App("halo-cfbench-merge")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _lora_deltas(adapter_dir: Path):
    """Yield `(module_path, lora_A, lora_B, scale)` for every adapted module of one checkpoint."""
    from safetensors.torch import load_file

    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    rank = int(config["r"])
    alpha = float(config["lora_alpha"])
    scale = alpha / math.sqrt(rank) if config.get("use_rslora") else alpha / rank

    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    pairs: dict[str, dict[str, "object"]] = {}
    for key, tensor in tensors.items():
        for part in ("lora_A", "lora_B"):
            marker = f".{part}.weight"
            if marker in key:
                pairs.setdefault(key.split(marker)[0], {})[part] = tensor
    for module_path, parts in pairs.items():
        if "lora_A" in parts and "lora_B" in parts:
            yield module_path, parts["lora_A"], parts["lora_B"], scale


@app.function(
    image=image,
    gpu="H200",
    cpu=8,
    memory=65536,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=3 * 3600,
)
def merge(
    adapters: list[str],
    tag: str,
    out_dir: str = "",
    weights: list[float] | None = None,
    base_model: str = MODEL_ID,
    overwrite: bool = False,
    verify_against: str = "",
    verify_tensors: int = 24,
) -> dict:
    """Write `cfbench-<tag>` under `/mnt/halo/checkpoints` from one adapter or a weighted soup."""
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    volume.reload()

    if not adapters:
        raise RuntimeError("at least one adapter directory is required")
    adapter_dirs = [Path(p) for p in adapters]
    for path in adapter_dirs:
        if not (path / "adapter_model.safetensors").exists():
            raise RuntimeError(f"adapter checkpoint not found: {path}")

    if weights is None:
        weights = [1.0] * len(adapters)
    if len(weights) != len(adapters):
        raise RuntimeError(f"{len(weights)} weights for {len(adapters)} adapters")
    total = sum(weights)
    if total <= 0:
        raise RuntimeError("weights must sum to a positive number")
    weights = [w / total for w in weights]

    out = Path(out_dir or f"/mnt/halo/checkpoints/cfbench-{tag}")
    if out.exists():
        if not overwrite:
            raise RuntimeError(f"output exists, pass --overwrite to replace it: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
    )
    load_s = round(time.time() - t0, 1)
    device = next(model.parameters()).device

    t_merge = time.time()
    n_modules = 0
    for adapter_dir, weight in zip(adapter_dirs, weights, strict=True):
        for module_path, lora_a, lora_b, scale in _lora_deltas(adapter_dir):
            target = model.get_submodule(module_path.removeprefix(ADAPTER_PREFIX))
            delta = (lora_b.to(device, torch.float32) @ lora_a.to(device, torch.float32)) * (scale * weight)
            target.weight.data = (target.weight.data.to(torch.float32) + delta).to(target.weight.dtype)
            n_modules += 1
    merge_s = round(time.time() - t_merge, 1)

    for name in PROCESSOR_FILES:
        src = adapter_dirs[0] / name
        if src.exists():
            shutil.copy2(src, out / name)

    t_save = time.time()
    model.save_pretrained(str(out), max_shard_size="48GB", safe_serialization=True)
    save_s = round(time.time() - t_save, 1)
    del model
    torch.cuda.empty_cache()
    volume.commit()

    # ---- verification ------------------------------------------------------------------
    config = AutoConfig.from_pretrained(str(out))
    archs = list(getattr(config, "architectures", None) or [])
    if not any(a == "Gemma4ForConditionalGeneration" for a in archs):
        raise RuntimeError(f"merged architecture is {archs!r}, expected Gemma4ForConditionalGeneration")

    AutoProcessor.from_pretrained(str(out))
    tok = AutoTokenizer.from_pretrained(str(out))
    probe = tok.apply_chat_template(
        [{"role": "user", "content": "1 2 3"}], add_generation_prompt=True, tokenize=False
    )
    tail = probe[-len(TEMPLATE_TAIL) :]
    if tail != TEMPLATE_TAIL:
        raise RuntimeError(f"chat template tail is {tail!r}, expected {TEMPLATE_TAIL!r}")

    summary: dict = {
        "tag": tag,
        "out_dir": str(out),
        "adapters": adapters,
        "weights": [round(w, 6) for w in weights],
        "base_model": base_model,
        "architectures": archs,
        "chat_template_tail": tail.replace("\n", "\\n"),
        "adapted_modules": n_modules,
        "shards": sorted(p.name for p in out.glob("model-*.safetensors")),
        "size_gb": round(sum(p.stat().st_size for p in out.glob("*.safetensors")) / 1e9, 2),
        "load_s": load_s,
        "merge_s": merge_s,
        "save_s": save_s,
    }

    if verify_against:
        summary["verify_against"] = _compare(str(out), verify_against, verify_tensors)

    (out / "merge_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def _compare(merged_dir: str, reference_dir: str, n_tensors: int) -> dict:
    """Max absolute difference over a sample of tensors between two merged directories.

    The sample is drawn from the adapted attention projections: every other weight is the base
    model's own tensor, so it matches whatever the merge did and proves nothing.
    """
    import torch
    from safetensors import safe_open

    def _index(root: Path) -> dict[str, str]:
        index_path = root / "model.safetensors.index.json"
        if index_path.exists():
            return json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        return {}

    left, right = _index(Path(merged_dir)), _index(Path(reference_dir))
    if not left or not right:
        raise RuntimeError("both directories must carry a sharded safetensors index")
    missing = sorted(set(left) ^ set(right))
    shared = sorted(set(left) & set(right))
    adapted = [
        name
        for name in shared
        if name.startswith("model.language_model.layers.") and name.endswith(ADAPTED_TENSOR_SUFFIXES)
    ]
    if not adapted:
        raise RuntimeError("no adapted attention tensors found to compare")
    stride = max(1, len(adapted) // n_tensors)
    sample = adapted[::stride][:n_tensors]

    diffs: list[tuple[float, str, float]] = []
    for name in sample:
        with safe_open(str(Path(merged_dir) / left[name]), framework="pt") as f:
            a = f.get_tensor(name).to(torch.float32)
        with safe_open(str(Path(reference_dir) / right[name]), framework="pt") as f:
            b = f.get_tensor(name).to(torch.float32)
        diffs.append(((a - b).abs().max().item(), name, b.abs().max().item()))
    diffs.sort(reverse=True)
    return {
        "reference_dir": reference_dir,
        "adapted_tensors_total": len(adapted),
        "tensors_compared": len(sample),
        "key_mismatch": missing[:10],
        "identical_tensors": sum(1 for d, _, _ in diffs if d == 0.0),
        "worst": [
            {"tensor": name, "max_abs": round(d, 8), "weight_abs_max": round(scale, 6)}
            for d, name, scale in diffs[:5]
        ],
    }


@app.local_entrypoint()
def main(
    adapters: str = "",
    tag: str = "",
    out_dir: str = "",
    weights: str = "",
    base_model: str = MODEL_ID,
    overwrite: bool = False,
    verify_against: str = "",
    verify_tensors: int = 24,
) -> None:
    summary = merge.remote(
        adapters=[a.strip() for a in adapters.split(",") if a.strip()],
        tag=tag,
        out_dir=out_dir,
        weights=[float(w) for w in weights.split(",")] if weights else None,
        base_model=base_model,
        overwrite=overwrite,
        verify_against=verify_against,
        verify_tensors=verify_tensors,
    )
    print(json.dumps(summary, indent=2))
