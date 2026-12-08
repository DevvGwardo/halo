#!/usr/bin/env python3
"""Gate 4 probe for `openai/gpt-oss-20b` on the stock Halo 1.3.0 Blackwell image.

`inspect` runs on CPU and reads the release's chat-template renderings, special tokens and
assistant-turn format off the real template, so the eval and SFT renderings are facts, not guesses.

    modal run cfbench/probe_gptoss_modal.py::inspect
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

MODEL_ID = "openai/gpt-oss-20b"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

app = modal.App("halo-cfbench-gptoss-probe")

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


@app.function(image=image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, timeout=1800)
def inspect(model: str = MODEL_ID) -> dict:
    """The release's tokenizer, chat template and assistant-turn format, printed and returned."""
    import transformers
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    tmpl = tok.chat_template
    if isinstance(tmpl, dict):
        tmpl = tmpl.get("default") or next(iter(tmpl.values()))

    user_msg = [{"role": "user", "content": "Write a Python program that reads n and prints n * 2."}]
    probe = {}
    for eff in (None, "low", "medium", "high"):
        kwargs = {} if eff is None else {"reasoning_effort": eff}
        try:
            probe[f"gen_prompt::effort={eff}"] = tok.apply_chat_template(
                list(user_msg), tokenize=False, add_generation_prompt=True, **kwargs
            )
        except Exception as exc:
            probe[f"gen_prompt::effort={eff}"] = f"<raised {exc.__class__.__name__}: {exc}>"

    for field in ("thinking", "reasoning_content"):
        turn = [
            user_msg[0],
            {
                "role": "assistant",
                "content": "```python\nn = int(input())\nprint(n * 2)\n```",
                field: "Read one integer, double it, print.",
            },
        ]
        try:
            probe[f"train_turn::{field}"] = tok.apply_chat_template(turn, tokenize=False, add_generation_prompt=False)
        except Exception as exc:
            probe[f"train_turn::{field}"] = f"<raised {exc.__class__.__name__}: {exc}>"

    specials = {}
    for name in ("<|start|>", "<|end|>", "<|return|>", "<|channel|>", "<|message|>", "<|constrain|>"):
        ids = tok.convert_tokens_to_ids(name)
        specials[name] = None if ids == tok.unk_token_id else ids

    log = {
        "model": model,
        "transformers": transformers.__version__,
        "tokenizer_class": type(tok).__name__,
        "eos_token": tok.eos_token,
        "eos_token_id": tok.eos_token_id,
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
        "specials": specials,
        "chat_template_chars": len(tmpl or ""),
        "renders": probe,
    }
    for key, value in probe.items():
        print(f"\n===== {key} =====\n{value!r}", flush=True)
    print("\n===== specials =====\n" + json.dumps(specials, indent=2), flush=True)

    out = Path("/mnt/halo/cfbench_gptoss/gate4_tokenizer_inspect.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return log


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(inspect.remote(), indent=2))


@app.function(image=image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, timeout=1800)
def check_spans(model: str = MODEL_ID, dataset_path: str = "/mnt/halo/cfbench_gptoss/sft_v1.jsonl") -> dict:
    """Prove Halo's completion-span resolution trains the harmony `final` channel of a real dataset row.

    Runs the same resolver the padded collator uses (`resolve_span_bounds` + `resolve_completion_spans`
    under `PADDED_SPAN_POLICY`), then decodes the masked sequence so the trained span is read off the
    tokens rather than inferred from the marker.
    """
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, "/workspace")
    sys.path.insert(0, "/root")

    from transformers import AutoTokenizer

    from halo.data.chat_render import render_conversation
    from halo.data.completion_spans import PADDED_SPAN_POLICY, resolve_completion_spans, resolve_span_bounds
    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template

    MARKER = "<|start|>assistant<|channel|>final<|message|>"
    tok = AutoTokenizer.from_pretrained(model)
    eos_ids = resolve_eos_token_ids(tok)

    if Path(dataset_path).exists():
        rows = [json.loads(line) for line in Path(dataset_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        # Before the rollout spend: the same shape from the real tokenizer, so the masking path is
        # proved now and re-proved on the built dataset later.
        rows = [
            {
                "messages": [
                    {"role": "user", "content": "Write a Python program that reads n and prints n * 2."},
                    {
                        "role": "assistant",
                        "content": "```python\nn = int(input())\nprint(n * 2)\n```",
                        "thinking": "Read one integer, double it, print.",
                    },
                ]
            }
        ]
        print(f"{dataset_path} absent: checking a synthetic row", flush=True)
    results = []
    for row in rows[:3]:
        conversation = row["messages"]
        text = render_conversation(tok, conversation, row, conversation_field="messages")
        sequence = tok(text, add_special_tokens=False)["input_ids"]
        bounds = resolve_span_bounds(tok, MARKER, eos_ids)
        starts, ends = resolve_completion_spans(
            sequence,
            tokenize_response_template(MARKER, tok),
            eos_ids,
            span_bounds=bounds,
            **PADDED_SPAN_POLICY,
        )
        trained = "".join(
            tok.decode(sequence[s:e], skip_special_tokens=False) for s, e in zip(starts, ends, strict=True) if e > s
        )
        analysis = conversation[-1].get("thinking") or ""
        final = conversation[-1]["content"]
        results.append(
            {
                "spans": list(zip(starts, ends, strict=True)),
                "n_tokens": len(sequence),
                "n_trained": sum(max(0, e - s) for s, e in zip(starts, ends, strict=True)),
                "trained_has_fence": "```" in trained,
                "trained_has_analysis_head": bool(analysis) and analysis[:40] in trained,
                "trained_has_final": final[:40] in trained,
                "trained_preview": trained[:200],
                "bounds": {k: getattr(bounds, k, None) for k in bounds._fields},
            }
        )
    print(json.dumps(results, indent=2), flush=True)
    ok = all(r["trained_has_fence"] and r["trained_has_final"] for r in results)
    return {"ok": ok, "rows": results}
