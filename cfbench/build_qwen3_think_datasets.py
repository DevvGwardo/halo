#!/usr/bin/env python3
"""Build compact-<think> warm-start SFT and Halo Offline GRPO datasets from Qwen3-1.7B rollouts."""

from __future__ import annotations

import argparse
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


def _score_grpo_completion(comp: str, grade: dict[str, Any], tok_len: int, no_think: bool = False) -> float:
    if no_think:
        if grade.get("passed_all"):
            return round(1.0 + 0.1 * max(0.0, 1.0 - tok_len / 1536.0), 4)
        status = grade.get("status", "")
        if status == "no_code":
            return -0.5
        if status == "syntax_error":
            return -0.25
        n_pass = float(grade.get("passed") or 0)
        n_tot = max(1.0, float(grade.get("total") or 1))
        if n_pass > 0:
            return round(0.1 + 0.5 * (n_pass / n_tot), 4)
        return 0.0 if status == "wrong_answer" else -0.1
    has_think_close = "</think>" in comp
    has_code = bool(FENCE_RE.search(comp))
    if grade.get("passed_all") and has_think_close and has_code:
        # Reward passing + concise reasoning well within 2048-token budget
        return round(1.0 + 0.25 * max(0.0, 1.0 - tok_len / 2048.0), 4)
    if grade.get("passed_all") and has_code:
        return 0.85
    if has_think_close and has_code:
        if not grade.get("valid_syntax", True):
            return -0.1
        n_pass = float(grade.get("passed") or 0)
        n_tot = max(1.0, float(grade.get("total") or 1))
        return round(0.05 + 0.25 * (n_pass / n_tot), 4)
    # Truncated inside <think> or missing code fence
    return -0.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["sft", "grpo"])
    ap.add_argument("--rollouts", required=True, help="Comma-separated rollout JSONL paths")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--per-problem", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--no-think", action="store_true", help="Score enable_thinking=false rollouts without requiring </think>")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    test_ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    test_hashes = {_norm_sha1(_prompt_text(verifier.build_prompt(dict(r)))) for r in test_ds}

    rows: list[dict[str, Any]] = []
    skipped_test = 0
    skipped_degenerate = 0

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
                skipped_test += 1
                continue

            if args.mode == "sft":
                candidates: list[tuple[int, str]] = []
                need_close = not args.no_think
                for comp, g in zip(rec["completions"], rec["grades"]):
                    if g.get("passed_all") and ("</think>" in comp or not need_close) and FENCE_RE.search(comp):
                        tlen = len(tok.encode(comp, add_special_tokens=False))
                        if tlen <= args.max_tokens:
                            candidates.append((tlen, comp))
                candidates.sort(key=lambda x: x[0])
                for _, comp in candidates[: args.per_problem]:
                    rows.append({"messages": list(prompt) + [{"role": "assistant", "content": comp}]})
            else:
                comps = rec["completions"]
                grades = rec["grades"]
                rewards: list[float] = []
                for comp, g in zip(comps, grades):
                    tlen = len(tok.encode(comp, add_special_tokens=False))
                    rewards.append(_score_grpo_completion(comp, g, tlen, no_think=args.no_think))
                if len(rewards) < 2 or (max(rewards) - min(rewards)) < 1e-6:
                    skipped_degenerate += 1
                    continue
                rows.append(
                    {
                        "prompt": list(prompt),
                        "completions": [[{"role": "assistant", "content": c}] for c in comps],
                        "rewards": rewards,
                    }
                )

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"Built {len(rows)} {args.mode} rows (skipped_test={skipped_test}, skipped_degenerate={skipped_degenerate}) -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
