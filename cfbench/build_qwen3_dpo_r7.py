#!/usr/bin/env python3
"""Build DPO pairs from graded no-think rollouts with length-matched rejected samples.

For each problem with at least one passing completion:
  chosen   = the shortest passing completion (must carry a python fence)
  rejected = completions that failed, have code, and whose length sits within
             [0.6, 1.6] x the chosen length; ordered by tests passed (closest first),
             up to --max-pairs-per-problem.
Problems in the open-r1/codeforces test split are excluded.
"""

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
BAD_STATUS = {"no_code", "syntax_error"}


def _norm_sha1(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def _prompt_text(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(str(m.get("content") or "") for m in messages if m.get("role") in ("system", "user"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True, help="Comma-separated rollout JSONL paths")
    ap.add_argument("--max-pairs-per-problem", type=int, default=2)
    ap.add_argument("--max-chars", type=int, default=3200)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--out", default="/data/dpo_qwen3_r7.jsonl")
    args = ap.parse_args()

    from datasets import load_dataset

    test_hashes = {
        _norm_sha1(_prompt_text(verifier.build_prompt(dict(r))))
        for r in load_dataset("open-r1/codeforces", "verifiable", split="test")
    }

    rows: list[dict[str, Any]] = []
    stats = {"problems": 0, "with_pass": 0, "pairs": 0}
    for rpath_s in str(args.rollouts).split(","):
        rpath_s = rpath_s.strip()
        if not rpath_s or not Path(rpath_s).exists():
            continue
        for line in Path(rpath_s).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            prompt = rec["prompt"]
            stats["problems"] += 1
            if _norm_sha1(_prompt_text(prompt)) in test_hashes:
                continue
            passing: list[str] = []
            failing: list[tuple[int, int, str]] = []
            for comp, g in zip(rec["completions"], rec["grades"]):
                if len(comp) > args.max_chars or not comp.strip():
                    continue
                if g.get("passed_all") and FENCE_RE.search(comp):
                    passing.append(comp)
                elif not g.get("passed_all") and (g.get("status") not in BAD_STATUS) and FENCE_RE.search(comp):
                    failing.append((int(g.get("passed") or 0), len(comp), comp))
            if not passing or not failing:
                continue
            stats["with_pass"] += 1
            passing.sort(key=len)
            chosen = passing[0]
            lo, hi = 0.6 * len(chosen), 1.6 * len(chosen)
            cands = [c for c in failing if lo <= c[1] <= hi]
            cands.sort(key=lambda x: (-x[0], abs(x[1] - len(chosen))))
            n = min(args.max_pairs_per_problem, len(passing), len(cands))
            for idx in range(n):
                rows.append(
                    {
                        "chosen": list(prompt) + [{"role": "assistant", "content": chosen}],
                        "rejected": list(prompt) + [{"role": "assistant", "content": cands[idx][2]}],
                    }
                )
                stats["pairs"] += 1

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({**stats, "out": str(out_path)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
