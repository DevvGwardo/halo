#!/usr/bin/env python3
"""Build the deterministic `val_200` local validation split from the tail of the training corpus.

`val_200` exists so checkpoint, learning-rate and soup selection never touch the 56 held-out
chronological `test` problems. It holds 50 problems per rating band (`800-1199`, `1200-1599`,
`1600-1999`, `2000-2400`), drawn from the newest end of `open-r1/codeforces` `verifiable` `train`
after every problem this project has already generated data for is removed by id and by normalized
prompt SHA-1. Selection is seeded, so a rerun on the same volume contents writes the same file.

CPU-only. Writes `/mnt/halo/cfbench_gptoss/val_200.jsonl` and `/mnt/halo/cfbench_gptoss/val_200_manifest.json`.

Usage:
    modal run cfbench/build_val_split_modal.py
    modal run cfbench/build_val_split_modal.py --per-band 50 --seed 20261207
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

import modal

CFBENCH_LOCAL = Path(__file__).resolve().parent

DATASET = "open-r1/codeforces"
CONFIG = "verifiable"
SPLIT = "train"
MIN_TESTS = 3

BANDS: list[tuple[str, int, int]] = [
    ("800-1199", 800, 1199),
    ("1200-1599", 1200, 1599),
    ("1600-1999", 1600, 1999),
    ("2000-2400", 2000, 2400),
]

PER_BAND = 50
TAIL_FRACTION = 0.35
SEED = 20261207

CFBENCH_DIR = "/mnt/halo/cfbench_gptoss"
VAL_PATH = f"{CFBENCH_DIR}/val_200.jsonl"
MANIFEST_PATH = f"{CFBENCH_DIR}/val_200_manifest.json"

# A problem already used to build training data is never a validation problem. The sibling
# `ft-gemma` track's artifacts count too, so this split is fresh against both tracks.
GENERATED_GLOBS = ("sft_sft-*.jsonl", "rollouts_*.jsonl", "grpo_*.jsonl", "teacher_*.jsonl", "eval_*.jsonl")
EXTRA_GENERATED_DIRS = ("/mnt/halo/cfbench",)

_DATE_KEYS = ("contest_start", "contest_date", "date", "published_at", "start_time")
_CONTEST_ID = re.compile(r"^(\d+)")

app = modal.App("halo-cfbench-val-split")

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
    """Collapse whitespace and casefold: the canonical form `audit_data_modal.py` matches on."""
    return " ".join(str(text or "").split()).casefold()


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _turn_text(value: object) -> str:
    """User-conditioned text of a stored `prompt` or `messages` value, whichever shape it has."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n\n".join(
            str(m.get("content") or "")
            for m in value
            if isinstance(m, dict) and m.get("role") in ("system", "user")
        )
    return ""


def _contest_key(problem_id: str) -> tuple[int, str]:
    """Chronology from the contest number of a Codeforces id such as `1920C`; unparsed ids sort first."""
    match = _CONTEST_ID.match(str(problem_id or ""))
    return (int(match.group(1)) if match else -1, str(problem_id or ""))


def _chronology_key(row: dict, date_key: str | None) -> tuple[str, int, str]:
    """(date, contest number, id) — recent last. A zero-padded numeric date sorts as a string."""
    raw = row.get(date_key) if date_key else None
    if raw is None or raw == "":
        date = ""
    else:
        try:
            date = f"{int(raw):012d}"
        except (TypeError, ValueError):
            date = str(raw)
    contest, problem_id = _contest_key(str(row.get("id") or ""))
    return (date, contest, problem_id)


@app.function(image=image, volumes={"/mnt/halo": volume}, cpu=8, memory=16384, timeout=3600)
def build(
    per_band: int = PER_BAND,
    tail_fraction: float = TAIL_FRACTION,
    seed: int = SEED,
    out_path: str = VAL_PATH,
    manifest_path: str = MANIFEST_PATH,
) -> dict:
    sys.path.insert(0, "/root")

    from datasets import load_dataset

    from cfbench import verifier

    volume.reload()
    Path(CFBENCH_DIR).mkdir(parents=True, exist_ok=True)

    # ---- what the held-out test set holds, so val_200 can never name one of its problems -------
    test_ds = load_dataset(DATASET, CONFIG, split="test")
    test_rows = [dict(r) for r in test_ds if verifier.is_eligible_row(r, 800, 2400, min_tests=MIN_TESTS)]
    test_rows.sort(key=lambda r: str(r.get("id", "")))
    test_ids = {str(r.get("id") or "") for r in test_rows}
    test_sha1 = {_sha1(_normalize(verifier.build_prompt(r)[0]["content"])) for r in test_rows}

    # ---- every problem this project has already generated data for -----------------------------
    used_ids: set[str] = set()
    used_sha1: set[str] = set()
    scanned_files: list[dict] = []
    for pattern in GENERATED_GLOBS:
        for path in sorted(p for d in (CFBENCH_DIR, *EXTRA_GENERATED_DIRS) for p in Path(d).glob(pattern)):
            n_rows = 0
            n_ids = 0
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                n_rows += 1
                problem_id = str(row.get("id") or "")
                if problem_id:
                    used_ids.add(problem_id)
                    n_ids += 1
                for key in ("prompt", "messages"):
                    text = _turn_text(row.get(key))
                    if text.strip():
                        used_sha1.add(_sha1(_normalize(text)))
            scanned_files.append({"file": str(path), "rows": n_rows, "ids": n_ids})

    excluded_ids = used_ids | test_ids
    excluded_sha1 = used_sha1 | test_sha1

    # ---- eligible training rows, minus everything already used ---------------------------------
    train_ds = load_dataset(DATASET, CONFIG, split=SPLIT)
    date_key = next((k for k in _DATE_KEYS if k in train_ds.features), None)
    eligible: list[dict] = []
    for row in train_ds:
        if not verifier.is_eligible_row(row, 800, 2400, min_tests=MIN_TESTS):
            continue
        problem_id = str(row.get("id") or "")
        if problem_id in excluded_ids:
            continue
        if _sha1(_normalize(verifier.build_prompt(row)[0]["content"])) in excluded_sha1:
            continue
        eligible.append(dict(row))

    eligible.sort(key=lambda r: _chronology_key(r, date_key))

    # ---- newest `tail_fraction` of each band, then a seeded sample of `per_band` ----------------
    rng = random.Random(seed)
    chosen: list[tuple[str, dict]] = []
    band_report: dict[str, dict] = {}
    for band_name, lo, hi in BANDS:
        band_rows = [r for r in eligible if lo <= int(r["rating"]) <= hi]
        n_tail = max(per_band, int(round(len(band_rows) * tail_fraction)))
        tail = band_rows[-n_tail:]
        if len(tail) < per_band:
            raise RuntimeError(f"band {band_name} holds only {len(tail)} unused tail rows, needs {per_band}")
        picked = rng.sample(tail, per_band)
        picked.sort(key=lambda r: _chronology_key(r, date_key))
        chosen.extend((band_name, r) for r in picked)
        band_report[band_name] = {
            "eligible": len(band_rows),
            "tail_pool": len(tail),
            "selected": len(picked),
            "first_id": str(picked[0].get("id")),
            "last_id": str(picked[-1].get("id")),
        }

    chosen.sort(key=lambda item: (_chronology_key(item[1], date_key), item[0]))

    out = Path(out_path)
    with out.open("w", encoding="utf-8") as f:
        for band_name, row in chosen:
            payload = dict(row)
            payload["band"] = band_name
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    # ---- verify the written artifact, not the intent of the filters above ----------------------
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    written_ids = [str(r.get("id") or "") for r in written]
    written_sha1 = {_sha1(_normalize(verifier.build_prompt(r)[0]["content"])) for r in written}
    band_counts = {name: sum(1 for r in written if r["band"] == name) for name, _, _ in BANDS}
    checks = {
        "row_count": len(written) == len(BANDS) * per_band,
        "unique_ids": len(written_ids) == len(set(written_ids)),
        "bands_balanced": all(n == per_band for n in band_counts.values()),
        "no_used_or_test_id": not (set(written_ids) & excluded_ids),
        "no_used_or_test_prompt": not (written_sha1 & excluded_sha1),
        "no_test_id": not (set(written_ids) & test_ids),
    }
    if not all(checks.values()):
        raise RuntimeError(f"val split verification failed: {[k for k, v in checks.items() if not v]}")

    manifest = {
        "out_path": str(out),
        "rows": len(chosen),
        "band_counts": band_counts,
        "verification": checks,
        "per_band": per_band,
        "tail_fraction": tail_fraction,
        "seed": seed,
        "source": f"{DATASET}:{CONFIG}/{SPLIT}",
        "chronology_key": date_key or "contest number parsed from id, then id",
        "excluded_ids": len(excluded_ids),
        "excluded_prompt_sha1": len(excluded_sha1),
        "test_problems": len(test_ids),
        "scanned_files": scanned_files,
        "bands": band_report,
        "first_id": str(chosen[0][1].get("id")),
        "last_id": str(chosen[-1][1].get("id")),
    }
    Path(manifest_path).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    volume.commit()

    print("\n=== val_200 build ===", flush=True)
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
    return manifest


@app.local_entrypoint()
def main(
    per_band: int = PER_BAND,
    tail_fraction: float = TAIL_FRACTION,
    seed: int = SEED,
    out_path: str = VAL_PATH,
    manifest_path: str = MANIFEST_PATH,
) -> None:
    build.remote(
        per_band=per_band,
        tail_fraction=tail_fraction,
        seed=seed,
        out_path=out_path,
        manifest_path=manifest_path,
    )
