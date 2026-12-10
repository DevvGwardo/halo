#!/usr/bin/env python3
"""Build conversational preference (DPO) pairs from on-policy Qwen3-1.7B rollouts."""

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", default="/data/rollouts_qwen3_r1.jsonl,/data/rollouts_qwen3_r2.jsonl")
    ap.add_argument("--max-pairs-per-problem", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out", default="/data/dpo_qwen3_r2.jsonl")
    args = ap.parse_args()

    from datasets import load_dataset

    test_ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    test_hashes = {_norm_sha1(_prompt_text(verifier.build_prompt(dict(r)))) for r in test_ds}

    rows: list[dict[str, Any]] = []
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
            passing: list[str] = []
            failing: list[str] = []
            for comp, g in zip(rec["completions"], rec["grades"]):
                if len(comp) > 3600:
                    continue
                if g.get("passed_all") and FENCE_RE.search(comp):
                    passing.append(comp)
                elif not g.get("passed_all") and comp.strip():
                    failing.append(comp)
            if not passing or not failing:
                continue
            passing.sort(key=len)
            n_pairs = min(args.max_pairs_per_problem, len(passing), len(failing))
            for idx in range(n_pairs):
                rows.append(
                    {
                        "chosen": list(prompt) + [{"role": "assistant", "content": passing[idx]}],
                        "rejected": list(prompt) + [{"role": "assistant", "content": failing[idx]}],
                    }
                )

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Built {len(rows)} DPO pairs -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
