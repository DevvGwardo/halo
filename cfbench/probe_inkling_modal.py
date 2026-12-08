#!/usr/bin/env python3
"""Gate 4 probe for `thinkingmachines/Inkling-2-Mini` on the stock Halo 1.3.0 image.

`inspect` runs on CPU and costs nothing: it loads only the tokenizer and prints the release's
chat-template renderings, special tokens and assistant-turn format, so the eval and SFT
renderings are read off the real template rather than guessed.

`tokenizer_roundtrip` is the CPU half of the rendering contract: it proves the exact string the
judge-facing eval will generate from round-trips through `tokenize_rendered`'s rules.

    modal run cfbench/probe_inkling_modal.py::inspect
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

app = modal.App("halo-cfbench-inkling-probe")

CFBENCH_DIR = Path(__file__).resolve().parent
CFBENCH_CONTAINER = "/root/cfbench"

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_dir(str(CFBENCH_DIR), CFBENCH_CONTAINER)
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _load_tokenizer(model: str):
    from transformers import AutoProcessor, AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model)
    except Exception as exc:  # a multimodal release can name no direct tokenizer class
        print(f"AutoTokenizer failed ({exc.__class__.__name__}: {exc}); using AutoProcessor", flush=True)
        return AutoProcessor.from_pretrained(model).tokenizer


@app.function(image=image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, timeout=1800)
def inspect(model: str = MODEL_ID) -> dict:
    """The release's tokenizer, chat template and assistant-turn format, printed and returned."""
    import transformers

    tok = _load_tokenizer(model)
    tmpl = tok.chat_template
    if isinstance(tmpl, dict):
        tmpl = tmpl.get("default") or next(iter(tmpl.values()))

    user_msg = [{"role": "user", "content": "Write a Python program that reads n and prints n * 2."}]
    probe = {}
    for eff in (None, "none", "low", "medium", "high"):
        kwargs = {} if eff is None else {"reasoning_effort": eff}
        try:
            probe[f"gen_prompt::effort={eff}"] = tok.apply_chat_template(
                list(user_msg), tokenize=False, add_generation_prompt=True, **kwargs
            )
        except Exception as exc:
            probe[f"gen_prompt::effort={eff}"] = f"<raised {exc.__class__.__name__}: {exc}>"

    assistant_turn = [
        {"role": "user", "content": "Write a Python program that reads n and prints n * 2."},
        {
            "role": "assistant",
            "content": "```python\nn = int(input())\nprint(n * 2)\n```",
            "reasoning_content": "Read one integer, double it, print.",
        },
    ]
    probe["train_turn::reasoning_content"] = tok.apply_chat_template(
        assistant_turn, tokenize=False, add_generation_prompt=False
    )
    plain_turn = [assistant_turn[0], {"role": "assistant", "content": assistant_turn[1]["content"]}]
    probe["train_turn::content_only"] = tok.apply_chat_template(
        plain_turn, tokenize=False, add_generation_prompt=False
    )

    specials = {
        name: (tok.convert_tokens_to_ids(name) if name in tok.get_vocab() else None)
        for name in (
            "<|message_model|>",
            "<|message_user|>",
            "<|message_system|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
            "<|endoftext|>",
            "<|begin_of_text|>",
        )
    }
    log = {
        "model": model,
        "transformers": transformers.__version__,
        "tokenizer_class": type(tok).__name__,
        "eos_token": tok.eos_token,
        "eos_token_id": tok.eos_token_id,
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
        "bos_token": tok.bos_token,
        "added_special_ids": sorted(specials.items(), key=lambda kv: (kv[1] is None, kv[1])),
        "chat_template_chars": len(tmpl or ""),
        "renders": probe,
    }
    for key, value in probe.items():
        print(f"\n===== {key} =====\n{value!r}", flush=True)
    print("\n===== specials =====\n" + json.dumps(specials, indent=2), flush=True)
    print(f"\neos={tok.eos_token!r} id={tok.eos_token_id} pad={tok.pad_token!r} id={tok.pad_token_id}", flush=True)

    out = Path("/mnt/halo/cfbench_inkling/gate4_tokenizer_inspect.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return log


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=3 * 3600,
)
def gate4_generate(
    model: str = MODEL_ID,
    max_new_tokens: int = 2048,
    limit: int = 3,
    attn_implementation: str = "eager",
) -> dict:
    """Load the release on one H200 and read its generation behaviour under each thinking-effort rendering."""
    import sys
    import time

    sys.path.insert(0, CFBENCH_CONTAINER)
    sys.path.insert(0, str(Path(CFBENCH_CONTAINER).parent))

    import torch
    from datasets import load_dataset
    from transformers import AutoConfig, AutoTokenizer

    from cfbench import verifier

    tok = _load_tokenizer(model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.pad_token_id = tok.pad_token_id or tok.eos_token_id

    ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    rows = [dict(r) for r in ds if verifier.is_eligible_row(r, 800, 2400, min_tests=3)]
    rows.sort(key=lambda r: str(r.get("id", "")))
    rows = rows[:limit]
    print(f"eligible rows sampled: {[r['id'] for r in rows]}", flush=True)

    t0 = time.time()
    cfg = AutoConfig.from_pretrained(model)
    archs = getattr(cfg, "architectures", None) or []
    from transformers import AutoModelForCausalLM

    model_cls = AutoModelForCausalLM
    if any("ConditionalGeneration" in a for a in archs):
        from transformers import AutoModelForImageTextToText

        model_cls = AutoModelForImageTextToText
    net = model_cls.from_pretrained(
        model, dtype=torch.bfloat16, attn_implementation=attn_implementation, device_map="cuda"
    ).eval()
    load_s = time.time() - t0
    n_params = sum(p.numel() for p in net.parameters()) / 1e9
    print(f"loaded {model_cls.__name__} in {load_s:.1f}s, {n_params:.2f}B params, attn={attn_implementation}", flush=True)
    print(f"eos: tok={tok.eos_token_id} gen={net.generation_config.eos_token_id}", flush=True)

    gen_kwargs = {
        "do_sample": True,
        "temperature": 0.6,
        "top_p": 0.95,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": net.generation_config.eos_token_id or tok.eos_token_id,
    }

    report: dict = {"model": model, "load_s": round(load_s, 1), "n_params_b": round(n_params, 2), "runs": {}}
    for eff in ("", "low", "none"):
        texts = []
        for r in rows:
            kwargs = {"reasoning_effort": eff} if eff else {}
            texts.append(
                tok.apply_chat_template(
                    verifier.build_prompt(r), tokenize=False, add_generation_prompt=True, **kwargs
                )
                + "<|message_model|>"
            )
        enc = tok(texts, return_tensors="pt", padding=True)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        ts = time.time()
        with torch.inference_mode():
            out = net.generate(enc["input_ids"].to("cuda"), attention_mask=enc["attention_mask"].to("cuda"), **gen_kwargs)
        gen_s = time.time() - ts
        new_toks = out[:, enc["input_ids"].shape[1] :]
        comps = tok.batch_decode(new_toks, skip_special_tokens=False)
        key = f"effort={eff or 'template-default'}"
        entries = []
        for comp in comps:
            graded = verifier.grade_completion(comp, rows[0]["official_tests"][:1], time_limit=2.0, max_tests=1)
            entries.append(
                {
                    "n_tokens": len(tok(comp, add_special_tokens=False)["input_ids"]),
                    "has_fence": "```python" in comp,
                    "has_thinking": "<|content_thinking|>" in comp,
                    "has_eos": comp.rstrip().endswith("<|content_model_end_sampling|>"),
                    "head": comp[:300],
                    "tail": comp[-300:],
                    "first_test_syntax_ok": graded["status"] != "no_code",
                }
            )
        report["runs"][key] = {
            "batch_gen_s": round(gen_s, 1),
            "per_problem_s": round(gen_s / len(rows), 2),
            "completions": entries,
        }
        print(f"\n===== {key}: {gen_s:.1f}s for {len(rows)} problems =====", flush=True)
        for entry in entries:
            print(
                f"  toks={entry['n_tokens']} fence={entry['has_fence']} thinking={entry['has_thinking']} "
                f"eos={entry['has_eos']}\n  head={entry['head']!r}\n  tail={entry['tail']!r}",
                flush=True,
            )

    out_path = Path("/mnt/halo/cfbench_inkling/gate4_generate.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return report



@app.local_entrypoint()
def main() -> None:
    print(json.dumps(inspect.remote(), indent=2))


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=3600,
)
def decode_rate(
    model: str = MODEL_ID, attn_implementation: str = "eager", batches: str = "16,32,56", ntok: int = 128
) -> dict:
    """Per-token cost of stock `model.generate` on one H200: a small token budget, batched."""
    import sys
    import time

    sys.path.insert(0, str(Path(CFBENCH_CONTAINER).parent))

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForImageTextToText

    from cfbench import verifier

    tok = _load_tokenizer(model)
    tok.padding_side = "left"
    tok.pad_token_id = tok.eos_token_id

    ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    rows = [dict(r) for r in ds if verifier.is_eligible_row(r, 800, 2400, min_tests=3)]
    rows.sort(key=lambda r: str(r.get("id", "")))
    rows = rows[:56]

    t0 = time.time()
    net = AutoModelForImageTextToText.from_pretrained(
        model, dtype=torch.bfloat16, attn_implementation=attn_implementation, device_map="cuda"
    ).eval()
    print(f"load {time.time() - t0:.1f}s", flush=True)

    texts = [
        tok.apply_chat_template(verifier.build_prompt(r), tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        + "<|message_model|>"
        for r in rows
    ]

    results = {}
    for batch in [int(b) for b in batches.split(",") if b.strip()]:
        enc = tok(texts[:batch], return_tensors="pt", padding=True)
        ids = enc["input_ids"].to("cuda")
        mask = enc["attention_mask"].to("cuda")
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        ts = time.time()
        with torch.inference_mode():
            out = net.generate(
                ids,
                attention_mask=mask,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                max_new_tokens=ntok,
                pad_token_id=tok.pad_token_id,
                eos_token_id=net.generation_config.eos_token_id or tok.eos_token_id,
            )
        dt = time.time() - ts
        new = out[:, ids.shape[1] :]
        label = f"batch={batch} ntok={ntok}"
        results[label] = {
            "seconds": round(dt, 2),
            "gen_tokens": int(new.numel()),
            "tokens_per_s": round(new.numel() / dt, 1),
            "per_sequence_s": round(dt / batch, 2),
        }
        print(f"{label}: {dt:.2f}s, {new.numel() / dt:.1f} tok/s, {dt / batch:.2f}s/sequence", flush=True)
        if batch == 1 and ntok == 32:
            print(f"  sample: {tok.batch_decode(new, skip_special_tokens=False)[0][:600]!r}", flush=True)

    out_path = Path("/mnt/halo/cfbench_inkling/gate4_decode_rate.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return results
