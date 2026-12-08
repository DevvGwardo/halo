#!/usr/bin/env python3
"""Quick 60s diagnostic: inspect raw completions on 4 failed CF problems + check vllm + count train/test splits."""

import json
import sys
from pathlib import Path
import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
CFBENCH_LOCAL = Path(__file__).resolve().parent

app = modal.App("halo-cfbench-diag")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir(str(CFBENCH_LOCAL), "/root/cfbench")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=900)
def diag() -> dict:
    import importlib
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from cfbench import verifier

    has_vllm = importlib.util.find_spec("vllm") is not None
    print(f"has_vllm={has_vllm}", flush=True)

    ds_tr = load_dataset("open-r1/codeforces", "verifiable", split="train")
    ds_te = load_dataset("open-r1/codeforces", "verifiable", split="test")
    bands = [(800, 1199), (1200, 1399), (1400, 1599), (1600, 1799), (1800, 2000), (2001, 2400)]
    tr_counts = {f"{a}-{b}": 0 for a, b in bands}
    te_counts = {f"{a}-{b}": 0 for a, b in bands}
    for r in ds_tr:
        for a, b in bands:
            if verifier.is_eligible_row(r, a, b, min_tests=3):
                tr_counts[f"{a}-{b}"] += 1
                break
    sample_rows = []
    target_ids = {"2038/A", "2045/A", "2039/C2", "2000/E"}
    for r in ds_te:
        if r.get("id") in target_ids:
            sample_rows.append(dict(r))
        for a, b in bands:
            if verifier.is_eligible_row(r, a, b, min_tests=3):
                te_counts[f"{a}-{b}"] += 1
                break
    print("train eligible:", json.dumps(tr_counts), flush=True)
    print("test  eligible:", json.dumps(te_counts), flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    prompts = [verifier.build_prompt(r) for r in sample_rows]
    rendered0 = tok.apply_chat_template(prompts[0], add_generation_prompt=True, tokenize=False)
    print("=== RENDERED PROMPT TAIL (last 200 chars) ===", flush=True)
    print(repr(rendered0[-200:]), flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    )
    model.eval()
    enc = tok.apply_chat_template(prompts, add_generation_prompt=True, return_tensors="pt", padding=True, return_dict=True)
    with torch.inference_mode():
        out = model.generate(
            enc["input_ids"].to("cuda"),
            attention_mask=enc["attention_mask"].to("cuda"),
            do_sample=False,
            max_new_tokens=1536,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    new_toks = out[:, enc["input_ids"].shape[1]:]
    for i, r in enumerate(sample_rows):
        n_gen = int((new_toks[i] != tok.pad_token_id).sum().item())
        raw = tok.decode(new_toks[i], skip_special_tokens=False)
        clean = tok.decode(new_toks[i], skip_special_tokens=True)
        print(f"\n--- {r['id']} (rating={r['rating']}, gen_toks={n_gen}) ---", flush=True)
        print("RAW HEAD:", repr(raw[:300]), flush=True)
        print("CLEAN TAIL:", repr(clean[-350:]), flush=True)
    return {"has_vllm": has_vllm, "train": tr_counts, "test": te_counts}
