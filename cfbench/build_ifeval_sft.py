#!/usr/bin/env python3
"""Build on-policy SFT data for instruction following from `allenai/RLVR-IFeval`.

Samples ``--k`` responses from the model on each training prompt, keeps the prompts
where at least one response satisfies the constraint (checked by
``cfbench/ifeval_checks.py``), and writes the shortest passing response per prompt as
Halo SFT ``messages`` JSONL. Every ``--dev-every``-th row is held out as a dev set for
epoch selection, so the IFEval test prompts are never used for any choice.

Rows whose constraint our checks do not implement are counted and dropped, never
trained on with a different rule than the one reported.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfbench import ifeval_checks


def _gt(row: dict) -> dict:
    g = row.get("ground_truth")
    if isinstance(g, str):
        try:
            return json.loads(g)
        except Exception:
            return {}
    return g or {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-prompts", type=int, default=10000, help="training pool rows to use; 0 is all")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=112)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--dev-every", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--out", default="/data/sft_ifeval_rlvr.jsonl")
    ap.add_argument("--dev-out", default="/data/ifeval_dev.jsonl")
    ap.add_argument("--stats-out", default="/data/ifeval_sft_stats.json")
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ds = load_dataset("allenai/RLVR-IFeval", split="train")
    pool, dev = [], []
    for i, row in enumerate(ds):
        gt = _gt(row)
        item = {
            "prompt": row["messages"][0]["content"],
            "func_name": gt.get("func_name"),
            "ground_truth": gt,
        }
        if i % args.dev_every == 0:
            dev.append(item)
        else:
            pool.append(item)
    Path(args.dev_out).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev), encoding="utf-8"
    )

    # Only train on rows whose constraint we can check.
    unverifiable = {}
    verifiable = []
    for it in pool:
        if ifeval_checks.check_rlvr(it["func_name"], it["ground_truth"], "probe text") is None:
            unverifiable[it["func_name"]] = unverifiable.get(it["func_name"], 0) + 1
        else:
            verifiable.append(it)
    if args.max_prompts > 0:
        verifiable = verifiable[: args.max_prompts]
    print(f"pool {len(pool)} rows, verifiable {len(verifiable)}, dev {len(dev)}", flush=True)
    print("unmappable:", json.dumps(unverifiable), flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    )
    model.eval()
    torch.manual_seed(args.seed)
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for it in verifiable
    ]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_raw = getattr(model.generation_config, "eos_token_id", None) or tok.eos_token_id
    eos_ids = [eos_raw] if isinstance(eos_raw, int) else [int(e) for e in eos_raw]

    kept = []
    stats = {"prompts": len(verifiable), "with_a_pass": 0, "responses": 0, "passing_responses": 0, "by_func": {}}
    t0 = time.time()
    done = 0
    for i in range(0, len(prompts), args.batch_size):
        chunk = prompts[i : i + args.batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to("cuda")
        attn = enc["attention_mask"].to("cuda")
        best: list[str] = [""] * len(chunk)
        best_len: list[int] = [1 << 30] * len(chunk)
        any_pass = [False] * len(chunk)
        for sample in range(args.k):
            torch.manual_seed(args.seed + sample)
            with torch.inference_mode():
                out = model.generate(
                    input_ids,
                    attention_mask=attn,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=pad_id,
                    eos_token_id=eos_ids,
                )
            new_toks = out[:, input_ids.shape[1] :]
            texts = tok.batch_decode(new_toks, skip_special_tokens=True)
            for j, (seq, txt) in enumerate(zip(new_toks.tolist(), texts)):
                it = verifiable[i + j]
                ok = ifeval_checks.check_rlvr(it["func_name"], it["ground_truth"], txt)
                stats["responses"] += 1
                if ok:
                    stats["passing_responses"] += 1
                    any_pass[j] = True
                    n = sum(1 for t in seq if int(t) not in eos_ids)  # padding-free length proxy
                    if n < best_len[j]:
                        best_len[j] = n
                        best[j] = txt
        for j in range(len(chunk)):
            e = stats["by_func"].setdefault(verifiable[i + j]["func_name"], [0, 0])
            e[0] += int(any_pass[j])
            e[1] += 1
            if any_pass[j]:
                stats["with_a_pass"] += 1
                kept.append({"messages": [{"role": "user", "content": verifiable[i + j]["prompt"]}, {"role": "assistant", "content": best[j]}]})
        done += len(chunk)
        print(f"{done}/{len(prompts)} prompts, {stats['with_a_pass']} kept, {time.time() - t0:.0f}s", flush=True)

    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    stats["kept"] = len(kept)
    stats["seconds"] = round(time.time() - t0, 1)
    Path(args.stats_out).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2)[:3000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
