#!/usr/bin/env python3
"""Stage 1: Concise Verified SFT Cold-Start on Modal (1x H200) via Halo LoRA.

Combines execution-verified concise train-only Codeforces solutions (OpenRouter/Mistral
compact-plan teachers, AST-checked for zero docstring bloat) with intact native Gemma 4
concise passing trajectories into a Halo SFT JSONL dataset and trains Gemma 4 26B-A4B-it
with LoRA (r=64, rslora, attention projections). The defaults reproduce `sft-v6-onpolicy`
(798 rows, Epoch 1 `checkpoint-98` was the competition winner).

Run:
    modal run cfbench/train_sft_modal.py
"""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
HALO_VERSION = "1.3.0"

app = modal.App("halo-cfbench-sft")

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
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _strip_docstrings(code: str) -> str | None:
    """Remove module/function/class docstrings via AST and return clean Python code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body.pop(0)
                if not node.body:
                    node.body.append(ast.Pass())
    try:
        return ast.unparse(tree)
    except Exception:
        return None


def _strip_code_fence_docstrings(comp: str, fence_re) -> str:
    """Preserve concise reasoning outside code fence, but AST-strip docstrings inside ```python```."""
    m = fence_re.search(comp)
    if not m:
        return comp
    cleaned_code = _strip_docstrings(m.group(1).strip())
    if not cleaned_code:
        return comp
    return comp[: m.start()] + f"```python\n{cleaned_code}\n```" + comp[m.end() :]


def _normalized_code(comp: str, fence_re) -> str:
    """The fenced code of a completion with per-line trailing whitespace and blank lines dropped."""
    match = fence_re.search(comp)
    code = match.group(1) if match else comp
    lines = [line.rstrip() for line in code.strip().splitlines()]
    return "\n".join(line for line in lines if line)


def _consensus_pick(passing_comps: list[str], fence_re) -> str:
    """The shortest completion from the largest cluster of identical solutions.

    A group's passing samples usually carry one dominant algorithm written several ways. Picking the
    largest cluster first keeps the training row on that consensus solution instead of an outlier
    that happens to pass, and the shortest pick inside it keeps the trace compact.
    """
    clusters: dict[str, list[str]] = {}
    for comp in passing_comps:
        clusters.setdefault(_normalized_code(comp, fence_re), []).append(comp)
    return min(max(clusters.values(), key=len), key=len)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=4 * 3600,
)
def train_sft(
    inputs: str = "/mnt/halo/cfbench/teacher_mistral_compact_train.jsonl,/mnt/halo/cfbench/teacher_openrouter_compact_hard.jsonl",
    rollouts_path: str = "/mnt/halo/cfbench/rollouts_r4.jsonl,/mnt/halo/cfbench/rollouts_r3.jsonl,/mnt/halo/cfbench/rollouts_r2.jsonl,/mnt/halo/cfbench/rollouts_r1.jsonl",
    wc_grpo_path: str = "/mnt/halo/cfbench/grpo_r3_wc.jsonl,/mnt/halo/cfbench/grpo_r2_wc.jsonl",
    tag: str = "sft-v7-onpolicy",
    epochs: float = 2.0,
    lr: float = 1e-5,
    keep_reasoning: bool = True,
    max_chars: int = 3600,
    consensus: bool = False,
    keep_teacher_scratchpads: bool = False,
    prebuilt_dataset: str = "",
    target_modules: str = "q_proj,k_proj,v_proj,o_proj",
) -> dict:
    import hashlib
    import re
    import whitehalo as wh

    volume.reload()
    for d in ("cfbench", "checkpoints", "configs", "tmp"):
        (Path("/mnt/halo") / d).mkdir(parents=True, exist_ok=True)

    if prebuilt_dataset:
        # A dataset from `build_datasets_modal.py` carries its own selection-split exclusions and
        # the audit that guards them, so it is trained on exactly as written.
        sft_data_path = Path(prebuilt_dataset)
        if not sft_data_path.exists():
            raise RuntimeError(f"prebuilt dataset not found: {sft_data_path}")
        n_rows = sum(1 for line in sft_data_path.read_text(encoding="utf-8").splitlines() if line.strip())
        print(f"Using prebuilt SFT dataset: {sft_data_path} ({n_rows} rows)", flush=True)
        if n_rows < 20:
            raise RuntimeError(f"Too few SFT rows: {n_rows}")
    else:
        fence_re = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
        seen_ids: set[str] = set()
        seen_prompt_hashes: set[str] = set()
        sft_rows: list[dict] = []
        skipped_bloat = 0
        n_teacher = 0
        n_self = 0

        def _prompt_hash(prompt_msgs: list[dict]) -> str:
            raw = json.dumps(prompt_msgs, sort_keys=True, ensure_ascii=False)
            return hashlib.sha1(raw.encode("utf-8")).hexdigest()

        # 1. Load verified compact-reasoning teacher solutions
        for path_s in [p.strip() for p in inputs.split(",") if p.strip()]:
            p = Path(path_s)
            if not p.exists():
                print(f"[warn] missing input {p}", flush=True)
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                pid = str(row.get("id") or "")
                ph = _prompt_hash(row["prompt"])
                if (pid and pid in seen_ids) or ph in seen_prompt_hashes:
                    continue
                comp = str(row.get("completion") or "").strip()
                if keep_reasoning:
                    if not comp or len(comp) > max_chars or not fence_re.search(comp):
                        skipped_bloat += 1
                        continue
                    clean_comp = comp if keep_teacher_scratchpads else _strip_code_fence_docstrings(comp, fence_re)
                    if len(clean_comp) > max_chars:
                        skipped_bloat += 1
                        continue
                else:
                    m = fence_re.search(comp)
                    code = m.group(1).strip() if m else comp
                    cleaned = _strip_docstrings(code)
                    if not cleaned or len(cleaned) > max_chars:
                        skipped_bloat += 1
                        continue
                    clean_comp = f"```python\n{cleaned}\n```"
                if pid:
                    seen_ids.add(pid)
                seen_prompt_hashes.add(ph)
                messages = list(row["prompt"]) + [{"role": "assistant", "content": clean_comp}]
                sft_rows.append({"messages": messages})
                n_teacher += 1

        # 2a. Harvest WhiteCircle-approved (wc==1.0 & passed -> reward >= 0.99) on-policy solutions
        for wc_s in [p.strip() for p in wc_grpo_path.split(",") if p.strip()]:
            wcp = Path(wc_s)
            if not wcp.exists():
                print(f"[warn] missing wc_grpo_path {wcp}", flush=True)
                continue
            for line in wcp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                ph = _prompt_hash(row["prompt"])
                if ph in seen_prompt_hashes:
                    continue
                wc_clean_comps: list[str] = []
                for comp_item, rew in zip(row.get("completions") or [], row.get("rewards") or []):
                    if float(rew) >= 0.99:
                        c_str = (
                            str(comp_item[-1].get("content", "")).strip()
                            if isinstance(comp_item, list) and comp_item
                            else str(comp_item).strip()
                        )
                        if c_str and len(c_str) <= max_chars and fence_re.search(c_str):
                            if keep_reasoning:
                                wc_clean_comps.append(c_str)
                            else:
                                wc_clean_comps.append(_strip_code_fence_docstrings(c_str, fence_re))
                if not wc_clean_comps:
                    continue
                best_comp = min(wc_clean_comps, key=len)
                seen_prompt_hashes.add(ph)
                messages = list(row["prompt"]) + [{"role": "assistant", "content": best_comp}]
                sft_rows.append({"messages": messages})
                n_self += 1

        # 2b. Optional fallback: harvest shortest passing on-policy Gemma 4 solution from comma-separated rollouts_path
        for rp_s in [p.strip() for p in rollouts_path.split(",") if p.strip()]:
            rp = Path(rp_s)
            if not rp.exists():
                print(f"[warn] missing rollouts_path {rp}", flush=True)
                continue
            for line in rp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                pid = str(row.get("id") or "")
                ph = _prompt_hash(row["prompt"])
                if (pid and pid in seen_ids) or ph in seen_prompt_hashes:
                    continue
                passing_comps: list[str] = []
                for comp, status in zip(row.get("completions") or [], row.get("statuses") or []):
                    if status == "passed":
                        if keep_reasoning:
                            c_str = comp.strip()
                            if c_str and len(c_str) <= max_chars and fence_re.search(c_str):
                                passing_comps.append(c_str)
                        else:
                            m = fence_re.search(comp)
                            if m:
                                cleaned = _strip_docstrings(m.group(1).strip())
                                if cleaned and len(cleaned) <= max_chars:
                                    passing_comps.append(f"```python\n{cleaned}\n```")
                if not passing_comps:
                    continue
                best_comp = _consensus_pick(passing_comps, fence_re) if consensus else min(passing_comps, key=len)
                if pid:
                    seen_ids.add(pid)
                seen_prompt_hashes.add(ph)
                messages = list(row["prompt"]) + [{"role": "assistant", "content": best_comp}]
                sft_rows.append({"messages": messages})
                n_self += 1

        sft_data_path = Path(f"/mnt/halo/cfbench/sft_{tag}.jsonl")
        with sft_data_path.open("w", encoding="utf-8") as f:
            for r in sft_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"Built SFT dataset: {len(sft_rows)} clean zero-docstring solutions "
            f"(teacher={n_teacher}, self_distilled={n_self}, skipped={skipped_bloat}) -> {sft_data_path}",
            flush=True,
        )
        if len(sft_rows) < 20:
            raise RuntimeError(f"Too few SFT rows: {len(sft_rows)}")

    lora_modules = ", ".join(m.strip() for m in target_modules.split(",") if m.strip())
    out_dir = f"/mnt/halo/checkpoints/cfbench-{tag}"
    cfg_path = Path(f"/mnt/halo/configs/cfbench-{tag}.yaml")
    cfg_path.write_text(
        f"""# CFBench Stage 1 Concise SFT (cfbench-{tag}), generated by train_sft_modal.py
model_name_or_path: {MODEL_ID}
attn_implementation: sdpa
moe_balancing: none
expert_parallel_size: 1
dataset:
  - {sft_data_path}
conversation_field: messages
assistant_message_template: "<|turn>model\\n"
test_size: 0.02
eval_strategy: "no"
use_peft: true
lora_r: 64
lora_alpha: 128
use_rslora: true
lora_dropout: 0.0
lora_target_modules: [{lora_modules}]
num_train_epochs: {epochs}
per_device_train_batch_size: 2
per_device_eval_batch_size: 2
gradient_accumulation_steps: 4
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true
learning_rate: {lr}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: 10
max_length: 4096
packing: false
bf16: true
use_liger_kernel: false
logging_steps: 1
logging_first_step: true
save_strategy: epoch
save_total_limit: 2
save_only_model: true
report_to: none
output_dir: {out_dir}
""",
        encoding="utf-8",
    )

    t0 = time.time()
    result = wh.sft(wh.config_file(cfg_path), nproc=1)
    elapsed = round(time.time() - t0, 1)
    print(f"SFT returncode={result.returncode} elapsed={elapsed}s", flush=True)
    volume.commit()
    return {
        "returncode": result.returncode,
        "elapsed_s": elapsed,
        "n_rows": n_rows,
        "sft_data_path": str(sft_data_path),
        "target_modules": target_modules,
        "output_dir": out_dir,
    }


@app.local_entrypoint()
def main(
    inputs: str = "/mnt/halo/cfbench/teacher_mistral_compact_train.jsonl,/mnt/halo/cfbench/teacher_openrouter_compact_hard.jsonl",
    rollouts_path: str = "/mnt/halo/cfbench/rollouts_r4.jsonl,/mnt/halo/cfbench/rollouts_r3.jsonl,/mnt/halo/cfbench/rollouts_r2.jsonl,/mnt/halo/cfbench/rollouts_r1.jsonl",
    wc_grpo_path: str = "/mnt/halo/cfbench/grpo_r3_wc.jsonl,/mnt/halo/cfbench/grpo_r2_wc.jsonl",
    tag: str = "sft-v7-onpolicy",
    epochs: float = 2.0,
    lr: float = 1e-5,
    keep_reasoning: bool = True,
    max_chars: int = 3600,
    consensus: bool = False,
    keep_teacher_scratchpads: bool = False,
    prebuilt_dataset: str = "",
    target_modules: str = "q_proj,k_proj,v_proj,o_proj",
) -> None:
    res = train_sft.remote(
        inputs=inputs,
        rollouts_path=rollouts_path,
        wc_grpo_path=wc_grpo_path,
        tag=tag,
        epochs=epochs,
        lr=lr,
        keep_reasoning=keep_reasoning,
        max_chars=max_chars,
        consensus=consensus,
        keep_teacher_scratchpads=keep_teacher_scratchpads,
        prebuilt_dataset=prebuilt_dataset,
        target_modules=target_modules,
    )
    if res is None:
        # `modal run --detach` returns nothing: the run continues on Modal and is read back from
        # `<output_dir>/log/run.log` and the epoch checkpoints on the `halo-runs` volume.
        print("detached: training continues on Modal")
        return
    print(json.dumps(res, indent=2))
    if res["returncode"] != 0:
        raise SystemExit(res["returncode"])
