#!/usr/bin/env python3
"""Check that the instruction-following SFT prompts do not overlap the IFEval test prompts.

Compares every prompt in the SFT JSONL with `google/IFEval`: an exact match on the
normalised text, or any shared run of 13 words. Prints the counts, and with --drop-out
writes a copy without the overlapping rows. CPU only, no token.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

NGRAM = 13


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def _ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def _sha(text: str) -> str:
    return hashlib.sha1(" ".join(_words(text)).encode("utf-8")).hexdigest()


def read_jsonl(path):
    # split on real newlines only: model text can contain U+2028/U+0085, which str.splitlines treats as line breaks
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--dev", default="")
    ap.add_argument("--drop-out", default="", help="write the SFT rows that do not overlap to this file")
    args = ap.parse_args()

    from datasets import load_dataset

    test = list(load_dataset("google/IFEval", split="train")["prompt"])
    test_hashes = {_sha(p) for p in test}
    test_ngrams: set[tuple[str, ...]] = set()
    for p in test:
        test_ngrams |= _ngrams(p)

    def audit(rows):
        exact = near = 0
        examples = []
        keep = []
        for i, row in enumerate(rows):
            prompt = row["messages"][0]["content"] if "messages" in row else row["prompt"]
            shared = _ngrams(prompt) & test_ngrams
            if _sha(prompt) in test_hashes:
                exact += 1
            elif shared:
                near += 1
                if len(examples) < 4:
                    examples.append({"row": i, "shared_gram": " ".join(sorted(shared)[0])[:160]})
            if not shared and _sha(prompt) not in test_hashes:
                keep.append(row)
        return {"rows": len(rows), "exact_matches_with_test": exact, "rows_sharing_a_13_word_gram": near, "examples": examples}, keep

    rows = read_jsonl(args.sft)
    report, keep = audit(rows)
    report["kept_after_drop"] = len(keep)
    if args.dev:
        report["dev"] = audit(read_jsonl(args.dev))[0]
    if args.drop_out:
        Path(args.drop_out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())