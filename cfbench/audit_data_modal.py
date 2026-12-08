#!/usr/bin/env python3
"""Train/test contamination audit for the held-out 56-problem Codeforces split.

Compares a training JSONL (SFT `{"messages": [...]}` rows) against the judge-facing
evaluation set (`open-r1/codeforces`, `verifiable`, split `test`, ratings 800-2400,
`min_tests=3` via `cfbench.verifier.is_eligible_row`) and reports:

  * exact normalized prompt/problem text matches
  * exact SHA-1 prompt matches
  * word 8-gram Jaccard + containment near-duplicates (flag >= 0.30)
  * training-set composition stats (rows, char-length distribution, missing
    ```python fence, AST docstring count inside the fence)

CPU-only and fast (no GPU). Reads the `halo-runs` volume at `/mnt/halo`, writes the
audit JSON back to it, prints a clean summary, and exits non-zero when any exact
match or a near-duplicate with containment >= 0.50 is found.

Usage:
    modal run cfbench/audit_data_modal.py
    modal run cfbench/audit_data_modal.py --training-path /mnt/halo/cfbench_inkling/sft_sft-v4-onpolicy.jsonl
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import modal

CFBENCH_LOCAL = Path(__file__).resolve().parent

TEST_DATASET = "open-r1/codeforces"
TEST_CONFIG = "verifiable"
TEST_SPLIT = "test"
MIN_RATING = 800
MAX_RATING = 2400
MIN_TESTS = 3
EXPECTED_TEST_PROBLEMS = 56

NGRAM = 8
NEAR_DUP_FLAG = 0.30
NEAR_DUP_FAIL = 0.50

DEFAULT_TRAINING_PATH = "/mnt/halo/cfbench_inkling/sft_sft-v4-onpolicy.jsonl"
DEFAULT_OUT_PATH = "/mnt/halo/cfbench_inkling/contamination_audit.json"
DEFAULT_VAL_REF_PATH = "/mnt/halo/cfbench_inkling/val_200.jsonl"

app = modal.App("halo-cfbench-audit")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_dir(str(CFBENCH_LOCAL), "/root/cfbench")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _normalize(text: str) -> str:
    """Collapse whitespace and casefold: the canonical form used for exact matches."""
    return " ".join(str(text or "").split()).casefold()


def _tokens(text: str) -> list[str]:
    """Alphanumeric word tokens of the normalized text (punctuation-insensitive)."""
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


def _word_ngrams(text: str, n: int = NGRAM) -> frozenset[tuple[str, ...]]:
    toks = _tokens(text)
    if len(toks) < n:
        return frozenset()
    return frozenset(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _user_prompt(messages: list[dict]) -> str:
    """Concatenated non-assistant turn content — what the model is conditioned on."""
    parts = [
        str(m.get("content") or "")
        for m in messages
        if isinstance(m, dict) and m.get("role") in ("system", "user")
    ]
    return "\n\n".join(p for p in parts if p.strip())


def _assistant_text(messages: list[dict]) -> str:
    return "\n\n".join(
        str(m.get("content") or "")
        for m in messages
        if isinstance(m, dict) and m.get("role") == "assistant"
    )


def _problem_text(row: dict) -> str:
    """Raw problem statement fields, independent of verifier.build_prompt framing."""
    parts = [
        str(row.get(key) or "")
        for key in ("title", "description", "input_format", "output_format", "note")
    ]
    return "\n\n".join(p for p in parts if p.strip())


def _template_grams(sets: list[frozenset[tuple[str, ...]]]) -> frozenset[tuple[str, ...]]:
    """N-grams shared by every held-out prompt: verifier framing, not problem content.

    `verifier.build_prompt` prefixes every problem with the same instruction block,
    so raw prompt-vs-prompt containment has a non-zero floor. Removing the common
    template n-grams before near-duplicate scoring keeps only problem-specific text.
    """
    non_empty = [s for s in sets if s]
    if len(non_empty) < 5:
        return frozenset()
    common = set(non_empty[0])
    for grams in non_empty[1:]:
        common &= grams
        if not common:
            break
    return frozenset(common)


def _has_docstring(code: str) -> tuple[bool, bool]:
    """Return (parses, has_docstring) for fenced Python source."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                return True, True
    return True, False


def _near_dup_pairs(
    train_sets: list[frozenset[tuple[str, ...]]],
    ref_sets: list[frozenset[tuple[str, ...]]],
    field: str,
    ref_ids: list[str],
    train_excerpts: list[str],
    flag_threshold: float,
) -> list[dict]:
    """Exact Jaccard/containment for every (train, ref) pair sharing >= 1 n-gram.

    An inverted index on ref n-grams makes this cheap while keeping counts exact:
    `shared` comes from the posting-list intersections, so Jaccard and both
    containment directions are computed from integers, not approximations.
    """
    index: dict[tuple[str, ...], list[int]] = {}
    for ri, grams in enumerate(ref_sets):
        for gram in grams:
            index.setdefault(gram, []).append(ri)

    pairs: list[dict] = []
    for ti, grams in enumerate(train_sets):
        if not grams:
            continue
        shared_counts: dict[int, int] = {}
        for gram in grams:
            for ri in index.get(gram, ()):
                shared_counts[ri] = shared_counts.get(ri, 0) + 1
        for ri, shared in shared_counts.items():
            ref_grams = ref_sets[ri]
            if not ref_grams:
                continue
            union = len(grams) + len(ref_grams) - shared
            jaccard = shared / union if union else 0.0
            cont_train_in_ref = shared / len(grams)
            cont_ref_in_train = shared / len(ref_grams)
            containment = max(cont_train_in_ref, cont_ref_in_train)
            if containment < flag_threshold:
                continue
            pairs.append(
                {
                    "field": field,
                    "train_index": ti,
                    "test_id": ref_ids[ri],
                    "shared_ngrams": shared,
                    "jaccard": round(jaccard, 4),
                    "containment": round(containment, 4),
                    "containment_train_in_test": round(cont_train_in_ref, 4),
                    "containment_test_in_train": round(cont_ref_in_train, 4),
                    "train_ngrams": len(grams),
                    "test_ngrams": len(ref_grams),
                    "train_excerpt": train_excerpts[ti][:160],
                }
            )
    pairs.sort(key=lambda p: (-p["containment"], -p["jaccard"]))
    return pairs


@app.function(image=image, volumes={"/mnt/halo": volume}, cpu=8, memory=16384, timeout=1800)
def audit(
    training_path: str = DEFAULT_TRAINING_PATH,
    out_path: str = DEFAULT_OUT_PATH,
    ref_path: str = "",
) -> dict:
    """Audit one training JSONL against the held-out test split, or against a local reference JSONL.

    An empty `ref_path` audits against `open-r1/codeforces` `test`, the judge-facing split.
    A set `ref_path` audits against those problem rows verbatim, so a local selection split
    (`val_200`) can be checked with the same exact-match and near-duplicate machinery.
    """
    sys.path.insert(0, "/root")

    from datasets import load_dataset

    from cfbench import verifier

    volume.reload()

    train_file = Path(training_path)
    if not train_file.exists():
        raise SystemExit(f"training JSONL not found: {train_file}")

    rows: list[dict] = []
    bad_lines = 0
    skipped_no_messages = 0
    for line in train_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            bad_lines += 1
            continue
        messages = row.get("messages")
        if isinstance(messages, list) and messages:
            rows.append({"messages": messages})
        else:
            skipped_no_messages += 1

    print(f"loaded {len(rows)} training rows from {train_file} ({bad_lines} bad lines)", flush=True)

    if ref_path:
        ref_file = Path(ref_path)
        if not ref_file.exists():
            raise SystemExit(f"reference JSONL not found: {ref_file}")
        test_rows = [
            row
            for row in (
                json.loads(line)
                for line in ref_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            if isinstance(row, dict) and row.get("id")
        ]
        reference_label = str(ref_file)
        reference_expected = len(test_rows)
    else:
        ds = load_dataset(TEST_DATASET, TEST_CONFIG, split=TEST_SPLIT)
        test_rows = [
            dict(row)
            for row in ds
            if verifier.is_eligible_row(row, MIN_RATING, MAX_RATING, min_tests=MIN_TESTS)
        ]
        reference_label = f"{TEST_DATASET}:{TEST_CONFIG}/{TEST_SPLIT}"
        reference_expected = EXPECTED_TEST_PROBLEMS
    test_rows.sort(key=lambda r: str(r.get("id", "")))
    if not test_rows:
        raise SystemExit("no eligible reference problems found")
    print(f"reference problems: {len(test_rows)} from {reference_label}", flush=True)

    # ---- reference (held-out) side -------------------------------------------------
    test_prompts = [verifier.build_prompt(r)[0]["content"] for r in test_rows]
    test_problems = [_problem_text(r) for r in test_rows]
    test_ids = [str(r.get("id", "")) for r in test_rows]

    norm_prompt_index: dict[str, str] = {}
    norm_problem_index: dict[str, str] = {}
    sha1_prompt_index: dict[str, str] = {}
    for tid, prompt, problem in zip(test_ids, test_prompts, test_problems):
        norm_prompt_index.setdefault(_normalize(prompt), tid)
        norm_problem_index.setdefault(_normalize(problem), tid)
        sha1_prompt_index.setdefault(_sha1(prompt.strip()), tid)

    test_prompt_grams = [_word_ngrams(p) for p in test_prompts]
    test_problem_grams = [_word_ngrams(p) for p in test_problems]

    # ---- training side -------------------------------------------------------------
    fence_re = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

    exact_prompt: list[dict] = []
    exact_problem: list[dict] = []
    exact_sha1: list[dict] = []

    prompt_lens: list[int] = []
    assistant_lens: list[int] = []
    missing_fence = 0
    docstring_rows = 0
    parse_errors = 0
    train_prompts: list[str] = []
    train_excerpts: list[str] = []

    for idx, row in enumerate(rows):
        messages = row["messages"]
        prompt = _user_prompt(messages)
        assistant = _assistant_text(messages)
        train_prompts.append(prompt)
        train_excerpts.append(" ".join(prompt.split())[:200])
        prompt_lens.append(len(prompt))

        norm = _normalize(prompt)
        tid = norm_prompt_index.get(norm)
        if tid is not None:
            exact_prompt.append({"train_index": idx, "test_id": tid, "train_excerpt": train_excerpts[idx]})
        tid = norm_problem_index.get(norm)
        if tid is not None:
            exact_problem.append({"train_index": idx, "test_id": tid, "train_excerpt": train_excerpts[idx]})
        prompt_sha1 = _sha1(prompt.strip())
        tid = sha1_prompt_index.get(prompt_sha1)
        if tid is not None:
            exact_sha1.append(
                {"train_index": idx, "test_id": tid, "sha1": prompt_sha1, "train_excerpt": train_excerpts[idx]}
            )

        if assistant:
            assistant_lens.append(len(assistant))
        match = fence_re.search(assistant)
        if not match:
            missing_fence += 1
        else:
            parses, has_doc = _has_docstring(match.group(1).strip())
            if not parses:
                parse_errors += 1
            if has_doc:
                docstring_rows += 1

    train_grams = [_word_ngrams(p) for p in train_prompts]
    template = _template_grams(test_prompt_grams)
    prompt_pairs = _near_dup_pairs(
        [g - template for g in train_grams],
        [g - template for g in test_prompt_grams],
        "prompt",
        test_ids,
        train_excerpts,
        NEAR_DUP_FLAG,
    )
    problem_pairs = _near_dup_pairs(
        train_grams, test_problem_grams, "problem", test_ids, train_excerpts, NEAR_DUP_FLAG
    )
    near_pairs = sorted(prompt_pairs + problem_pairs, key=lambda p: (-p["containment"], -p["jaccard"]))
    failing_pairs = [p for p in near_pairs if p["containment"] >= NEAR_DUP_FAIL]

    def _pctl(values: list[int], q: float) -> int:
        ordered = sorted(values)
        if not ordered:
            return 0
        pos = min(len(ordered) - 1, int(round((len(ordered) - 1) * q)))
        return int(ordered[pos])

    def _dist(values: list[int]) -> dict:
        if not values:
            return {"min": 0, "median": 0, "p90": 0, "max": 0, "mean": 0.0}
        return {
            "min": min(values),
            "median": int(round(statistics.median(values))),
            "p90": _pctl(values, 0.90),
            "max": max(values),
            "mean": round(sum(values) / len(values), 1),
        }

    reasons: list[str] = []
    if exact_prompt or exact_problem or exact_sha1:
        reasons.append(
            f"exact overlap: prompt={len(exact_prompt)} problem={len(exact_problem)} sha1={len(exact_sha1)}"
        )
    if failing_pairs:
        reasons.append(
            f"near-duplicate containment >= {NEAR_DUP_FAIL:.2f}: {len(failing_pairs)} pair(s) "
            f"(max {max(p['containment'] for p in failing_pairs):.3f})"
        )

    summary = {
        "training_path": str(train_file),
        "training_rows": len(rows),
        "training_bad_lines": bad_lines,
        "training_rows_skipped_no_messages": skipped_no_messages,
        "test_dataset": reference_label,
        "test_problems": len(test_rows),
        "test_problems_expected": reference_expected,
        "filters": {"rating": [MIN_RATING, MAX_RATING], "min_tests": MIN_TESTS},
        "composition": {
            "prompt_chars": _dist(prompt_lens),
            "assistant_chars": _dist(assistant_lens),
            "rows_missing_python_fence": missing_fence,
            "rows_with_ast_docstring_in_fence": docstring_rows,
            "fence_parse_errors": parse_errors,
            "rows_without_assistant": len(rows) - len(assistant_lens),
        },
        "exact_matches": {
            "normalized_prompt": exact_prompt,
            "normalized_problem": exact_problem,
            "sha1_prompt": exact_sha1,
        },
        "near_duplicates": {
            "ngram_words": NGRAM,
            "flag_threshold": NEAR_DUP_FLAG,
            "fail_threshold": NEAR_DUP_FAIL,
            "template_ngrams_removed": len(template),
            "flagged_pairs": len(near_pairs),
            "failing_pairs": len(failing_pairs),
            "max_containment": near_pairs[0]["containment"] if near_pairs else 0.0,
            "pairs": near_pairs[:20],
        },
        "verdict": "FAIL" if reasons else "PASS",
        "reasons": reasons,
    }

    out = Path(out_path)
    summary["audit_json"] = str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    volume.commit()

    print("\n=== Contamination Audit ===", flush=True)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)

    if reasons:
        raise SystemExit(1)
    return summary


@app.local_entrypoint()
def main(
    training_path: str = DEFAULT_TRAINING_PATH,
    out_path: str = DEFAULT_OUT_PATH,
    ref_path: str = "",
) -> None:
    summary = audit.remote(training_path, out_path, ref_path)
    if summary.get("verdict") != "PASS":
        raise SystemExit(1)
