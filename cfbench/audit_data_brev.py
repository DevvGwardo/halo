#!/usr/bin/env python3
"""Train/test contamination audit for SFT JSONL against open-r1/codeforces test_56."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfbench import verifier


def _normalize(text: str) -> str:
    return " ".join(str(text or "").split()).casefold()


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    for ch in _normalize(text):
        if ch.isalnum():
            buf.append(ch)
        elif buf:
            out.append("".join(buf))
            buf = []
    if buf:
        out.append("".join(buf))
    return out


def _ngrams(text: str, n: int = 8) -> frozenset[tuple[str, ...]]:
    toks = _tokens(text)
    if len(toks) < n:
        return frozenset()
    return frozenset(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _user_text(messages: list[dict]) -> str:
    return "\n\n".join(
        str(m.get("content") or "")
        for m in messages
        if isinstance(m, dict) and m.get("role") in ("system", "user")
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--training-path", default="/data/sft_qwen3_r1.jsonl")
    ap.add_argument("--out", default="/data/contamination_audit.json")
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    test_rows = [dict(r) for r in ds if verifier.is_eligible_row(r, 800, 2400, min_tests=3)]
    test_norm = {_sha1(_normalize(_user_text(verifier.build_prompt(r)))) for r in test_rows}
    test_grams = [
        (str(r.get("id", "")), _ngrams(_user_text(verifier.build_prompt(r))))
        for r in test_rows
    ]

    exact_matches = 0
    max_containment = 0.0
    near_dups: list[dict] = []
    n_rows = 0

    for line in Path(args.training_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        n_rows += 1
        msgs = json.loads(line).get("messages") or []
        ut = _user_text(msgs)
        if _sha1(_normalize(ut)) in test_norm:
            exact_matches += 1
        ug = _ngrams(ut)
        if not ug:
            continue
        for pid, tg in test_grams:
            if not tg:
                continue
            inter = len(ug & tg)
            if inter:
                cont = inter / min(len(ug), len(tg))
                if cont > max_containment:
                    max_containment = cont
                if cont >= 0.30:
                    near_dups.append({"test_id": pid, "containment": round(cont, 4)})

    passed = exact_matches == 0 and max_containment < 0.50
    report = {
        "training_path": args.training_path,
        "n_rows": n_rows,
        "n_test": len(test_rows),
        "exact_matches": exact_matches,
        "max_containment": round(max_containment, 4),
        "near_dups_ge_030": len(near_dups),
        "status": "PASS" if passed else "FAIL",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
