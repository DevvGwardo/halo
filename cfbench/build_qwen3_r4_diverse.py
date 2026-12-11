#!/usr/bin/env python3
"""Build a diverse, non-repeating SFT dataset from Qwen3 no-think rollout files.

Dedups by problem prompt hash across every rollout file, keeps at most
``--per-problem`` shortest unique passing python-fenced completions per problem,
and drops any problem that overlaps the open-r1/codeforces test split.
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


def _norm_sha1(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def _prompt_text(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(
        str(m.get("content") or "")
        for m in messages
        if m.get("role") in ("system", "user")
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True, help="Comma-separated rollout JSONL paths")
    ap.add_argument("--per-problem", type=int, default=2)
    ap.add_argument("--max-chars", type=int, default=3600)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from datasets import load_dataset

    test_ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    test_hashes = {
        _norm_sha1(_prompt_text(verifier.build_prompt(dict(r)))) for r in test_ds
    }

    # problem hash -> {"prompt": messages, "completions": [str, ...]}
    by_problem: dict[str, dict] = {}
    skipped_test = 0
    n_records = 0

    for rpath_s in str(args.rollouts).split(","):
        rpath_s = rpath_s.strip()
        if not rpath_s or not Path(rpath_s).exists():
            continue
        for line in Path(rpath_s).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            n_records += 1
            prompt = rec["prompt"]
            ph = _norm_sha1(_prompt_text(prompt))
            if ph in test_hashes:
                skipped_test += 1
                continue
            passing = [
                comp
                for comp, g in zip(rec["completions"], rec["grades"])
                if g.get("passed_all") and FENCE_RE.search(comp) and len(comp) <= args.max_chars
            ]
            entry = by_problem.setdefault(ph, {"prompt": prompt, "completions": []})
            entry["completions"].extend(passing)

    rows = []
    for entry in by_problem.values():
        seen: set[str] = set()
        selected = []
        for comp in sorted(entry["completions"], key=len):
            ch = _norm_sha1(comp)
            if ch in seen:
                continue
            seen.add(ch)
            selected.append(comp)
            if len(selected) >= args.per_problem:
                break
        for comp in selected:
            rows.append(
                {
                    "messages": list(entry["prompt"])
                    + [{"role": "assistant", "content": comp}]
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
        f"Built {len(rows)} SFT rows from {len(by_problem)} unique problems "
        f"(records={n_records}, skipped_test={skipped_test}, per_problem<={args.per_problem}) -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
