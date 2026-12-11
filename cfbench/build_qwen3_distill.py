#!/usr/bin/env python3
"""Build a Qwen3-1.7B no-think SFT distillation dataset from DevGwardo/halo-cfbench-gemma4-dataset.

Downloads ``sft_sft-v8-onpolicy.jsonl``, excludes any problem matching ``open-r1/codeforces``
test split, filters to completions with a Python code block that fit within the 2048-token
answer budget (and 4096-token total sequence length), deduplicates to at most ``--per-problem``
shortest unique completions per problem, and writes ``messages`` JSONL for Halo SFT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfbench import verifier

FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _norm_sha1(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def _prompt_text(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(
        str(m.get("content") or "")
        for m in messages
        if isinstance(m, dict) and m.get("role") in ("system", "user")
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-repo", default="DevGwardo/halo-cfbench-gemma4-dataset")
    ap.add_argument("--teacher-file", default="sft_sft-v8-onpolicy.jsonl")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--per-problem", type=int, default=2)
    ap.add_argument("--max-answer-tokens", type=int, default=2048)
    ap.add_argument("--max-seq-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--out", default="/data/sft_qwen3_distill.jsonl")
    args = ap.parse_args()

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    src_path = Path(
        hf_hub_download(
            repo_id=args.teacher_repo,
            filename=args.teacher_file,
            repo_type="dataset",
        )
    )
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    test_ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    test_hashes = {
        _norm_sha1(_prompt_text(verifier.build_prompt(dict(r)))) for r in test_ds
    }

    by_problem: dict[str, dict] = {}
    n_source = 0
    skipped_test = 0
    skipped_no_fence = 0
    skipped_answer_len = 0
    skipped_seq_len = 0

    for line in src_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        n_source += 1
        rec = json.loads(line)
        msgs = rec.get("messages") or []
        prompt_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") in ("system", "user")]
        asst_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
        if not prompt_msgs or not asst_msgs:
            continue

        ph = _norm_sha1(_prompt_text(prompt_msgs))
        if ph in test_hashes:
            skipped_test += 1
            continue

        comp = THINK_RE.sub("", str(asst_msgs[-1].get("content") or "")).strip()
        if not FENCE_RE.search(comp):
            skipped_no_fence += 1
            continue

        ans_toks = len(tok.encode(comp, add_special_tokens=False))
        if ans_toks > args.max_answer_tokens:
            skipped_answer_len += 1
            continue

        full_msgs = prompt_msgs + [{"role": "assistant", "content": comp}]
        seq_ids = tok.apply_chat_template(full_msgs, tokenize=True, enable_thinking=False)
        if len(seq_ids) > args.max_seq_tokens:
            skipped_seq_len += 1
            continue

        entry = by_problem.setdefault(ph, {"prompt": prompt_msgs, "completions": []})
        entry["completions"].append((ans_toks, comp))

    rows = []
    for entry in by_problem.values():
        seen: set[str] = set()
        selected: list[str] = []
        for _, comp in sorted(entry["completions"], key=lambda x: (x[0], len(x[1]))):
            ch = _norm_sha1(comp)
            if ch in seen:
                continue
            seen.add(ch)
            selected.append(comp)
            if len(selected) >= args.per_problem:
                break
        for comp in selected:
            rows.append(
                {"messages": list(entry["prompt"]) + [{"role": "assistant", "content": comp}]}
            )

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    size_bytes = out_path.stat().st_size
    summary = {
        "source_rows": n_source,
        "output_rows": len(rows),
        "unique_problems": len(by_problem),
        "per_problem": args.per_problem,
        "skipped_test": skipped_test,
        "skipped_no_fence": skipped_no_fence,
        "skipped_answer_len": skipped_answer_len,
        "skipped_seq_len": skipped_seq_len,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "out": str(out_path),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
