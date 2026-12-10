#!/usr/bin/env python3
"""Build compact SFT dataset for Qwen3-1.7B from on-policy passing rollouts + compact AST-cleaned Gemma4 CFBench distillation."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfbench import verifier

FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _norm_sha1(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def _prompt_text(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(str(m.get("content") or "") for m in messages if m.get("role") in ("system", "user"))


def _compact_python_fence(comp: str) -> str | None:
    """Extract python fence and AST-unparse to strip comments/docstrings for compact 1.7B distillation."""
    m = FENCE_RE.search(comp)
    if not m:
        return None
    code = m.group(1).strip()
    try:
        tree = ast.parse(code)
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
        clean = ast.unparse(tree)
    except Exception:
        return None
    return f"```python\n{clean}\n```"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", default="/data/rollouts_qwen3_r1.jsonl")
    ap.add_argument("--distill-repo", default="DevGwardo/halo-cfbench-gemma4-dataset")
    ap.add_argument("--distill-file", default="sft_sft-v8-onpolicy.jsonl")
    ap.add_argument("--per-problem-onpolicy", type=int, default=4)
    ap.add_argument("--max-distill", type=int, default=800)
    ap.add_argument("--max-chars", type=int, default=1600)
    ap.add_argument("--strip-distill", action="store_true")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", default="/data/sft_qwen3_compact.jsonl")
    args = ap.parse_args()

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    test_ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    test_hashes = {_norm_sha1(_prompt_text(verifier.build_prompt(dict(r)))) for r in test_ds}

    rows: list[dict[str, Any]] = []
    onpolicy_count = 0
    for rpath_s in str(args.rollouts).split(","):
        rpath_s = rpath_s.strip()
        if not rpath_s or not Path(rpath_s).exists():
            continue
        for line in Path(rpath_s).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            prompt = rec["prompt"]
            if _norm_sha1(_prompt_text(prompt)) in test_hashes:
                continue
            passing = []
            for comp, g in zip(rec["completions"], rec["grades"]):
                if g.get("passed_all") and FENCE_RE.search(comp) and len(comp) <= 3600:
                    passing.append(comp)
            passing.sort(key=len)
            for comp in passing[: args.per_problem_onpolicy]:
                rows.append({"messages": list(prompt) + [{"role": "assistant", "content": comp}]})
                onpolicy_count += 1

    distill_candidates: list[dict[str, Any]] = []
    if args.distill_repo:
        local_distill = hf_hub_download(
            repo_id=args.distill_repo,
            filename=args.distill_file,
            repo_type="dataset",
        )
        for line in Path(local_distill).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            msgs = obj.get("messages") or []
            if not msgs or _norm_sha1(_prompt_text(msgs)) in test_hashes:
                continue
            asst = msgs[-1].get("content", "")
            if args.strip_distill:
                compact = _compact_python_fence(asst)
                if not compact or len(compact) > args.max_chars:
                    continue
                new_msgs = list(msgs[:-1]) + [{"role": "assistant", "content": compact}]
                distill_candidates.append({"messages": new_msgs})
            else:
                if FENCE_RE.search(asst) and len(asst) <= args.max_chars:
                    distill_candidates.append({"messages": msgs})

    rng = random.Random(args.seed)
    if args.max_distill > 0 and len(distill_candidates) > args.max_distill:
        rng.shuffle(distill_candidates)
        distill_candidates = distill_candidates[: args.max_distill]

    rows.extend(distill_candidates)
    rng.shuffle(rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"Built {len(rows)} SFT rows (onpolicy={onpolicy_count}, distill={len(distill_candidates)}) -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
