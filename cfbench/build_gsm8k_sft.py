#!/usr/bin/env python3
"""Build the GSM8K SFT dataset for Qwen3-1.7B from `openai/gsm8k` (main, train split).

Writes ``messages`` JSONL for Halo SFT and audits the training questions against the
GSM8K test split for exact and near duplicates. The assistant turn keeps the dataset's
own chain of reasoning with the calculator annotations removed and ends with
``#### <answer>``, the format ``cfbench/eval_gsm8k.py`` scores.

The SFT rows and the dev rows are disjoint slices of the train split, so the dev set
selects an epoch without ever touching the test items.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

CALC_RE = re.compile(r"<<[^>]*>>")
PROMPT = "Solve this math problem step by step and end with the final numeric answer.\n\n"
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# Overlap audit: word 13-grams shared by a train question and a test question.
NGRAM = 13


def _clean_answer(answer: str) -> str:
    reasoning, _, final = answer.rpartition("####")
    reasoning = CALC_RE.sub("", reasoning).strip()
    final = final.strip()
    return f"{reasoning}\n#### {final}"


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def _ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def _sha(text: str) -> str:
    return hashlib.sha1(" ".join(_words(text)).encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=500, help="last N train rows held out as dev")
    ap.add_argument("--out", default="/data/sft_gsm8k_train.jsonl")
    ap.add_argument("--dev-out", default="/data/gsm8k_dev.jsonl")
    ap.add_argument("--audit-out", default="/data/gsm8k_contamination_audit.json")
    ap.add_argument(
        "--keep-near",
        action="store_true",
        help="keep rows that share a word n-gram with a test question (dropped by default)",
    )
    args = ap.parse_args()

    from datasets import load_dataset

    train = load_dataset("openai/gsm8k", "main", split="train")
    test = load_dataset("openai/gsm8k", "main", split="test")
    n_train = len(train)
    n_sft = n_train - args.dev
    if args.dev < 0 or n_sft <= 0:
        raise SystemExit("--dev must leave at least one SFT row")

    test_hashes = {_sha(q) for q in test["question"]}
    test_ngrams: set[tuple[str, ...]] = set()
    for q in test["question"]:
        test_ngrams |= _ngrams(q)

    exact = 0
    near = 0
    near_examples = []
    sft_rows = []
    dropped = 0
    for i in range(n_sft):
        q = train[i]["question"]
        a = train[i]["answer"]
        if _sha(q) in test_hashes:
            exact += 1
        shared = _ngrams(q) & test_ngrams
        if shared:
            near += 1
            if len(near_examples) < 4:
                near_examples.append({"train_index": i, "shared_gram": " ".join(sorted(shared)[0])})
            if args.keep_near is False:
                dropped += 1
                continue
        sft_rows.append(
            {
                "messages": [
                    {"role": "user", "content": PROMPT + q},
                    {"role": "assistant", "content": _clean_answer(a)},
                ]
            }
        )
    Path(args.out).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft_rows), encoding="utf-8"
    )

    dev_rows = [
        {"question": train[i]["question"], "answer": train[i]["answer"].split("####")[-1].strip()}
        for i in range(n_sft, n_train)
    ]
    Path(args.dev_out).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev_rows), encoding="utf-8"
    )

    audit = {
        "sft_rows": len(sft_rows),
        "dev_rows": len(dev_rows),
        "test_rows": len(test),
        "exact_question_matches_with_test": exact,
        f"rows_sharing_a_{NGRAM}_word_gram_with_test": near,
        "rows_dropped_for_sharing_a_word_gram": dropped,
        "near_examples": near_examples,
        "assistant_turn": "dataset reasoning with calculator annotations removed, ends '#### <answer>'",
    }
    Path(args.audit_out).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    lens = [len(NUMBER_RE.findall(r["messages"][1]["content"])) for r in sft_rows]
    print(f"assistant turns with no number: {sum(1 for x in lens if x == 0)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
