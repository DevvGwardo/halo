#!/usr/bin/env python3
"""Assemble the Phase 3 datasets from the `r5` rollout pool on Modal (CPU-only, no GPU).

Three datasets come out of one pass over the same problem pool:

  * `ab_arm_wc.jsonl`        — execution-passing completions ranked by WhiteCircle Policy Score
  * `ab_arm_exec_only.jsonl` — execution-passing completions drawn at random, same problems, same
                               row count: the control for the Phase 3A A/B
  * `sft_sft-v8-onpolicy.jsonl` — the scaled Phase 3B dataset: `r5` completions that passed
                               execution and cleared the WhiteCircle floor, verified teacher
                               solutions, and the whole clean `sft-v7` set replayed so the rounds
                               already learned are not trained away

Completion text is written verbatim. Gemma 4's native in-fence comments and docstrings are the
scratchpad that carries its reasoning and are never AST-stripped here.

Every problem in `val_200` is excluded from all three sets: it is a selection split, and training on
it would invalidate the checkpoint ranking it exists to provide.

Run:
    modal run cfbench/build_datasets_modal.py
    modal run cfbench/build_datasets_modal.py --sft-per-problem 2 --sft-wc-min 0.75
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
CFBENCH_CONTAINER = "/root/cfbench"

FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

app = modal.App("halo-cfbench-build-datasets")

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
    .add_local_dir(str(CFBENCH_LOCAL), CFBENCH_CONTAINER)
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _prompt_key(prompt: object) -> str:
    """Stable identity of a prompt message list, used for dedupe and for excluding a reference split."""
    return hashlib.sha1(json.dumps(prompt, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _user_text(prompt: object) -> str:
    """The user turn of a prompt message list, normalized for matching against a reference split."""
    msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
    parts = [
        " ".join(str(m.get("content") or "").split())
        for m in msgs
        if isinstance(m, dict) and m.get("role") in ("system", "user")
    ]
    return "\n\n".join(p for p in parts if p)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"missing input: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _intact(completion: str) -> bool:
    """A completion usable for SFT: it carries a Python fence around a verbatim (never stripped) body."""
    return bool(completion) and bool(FENCE_RE.search(completion))


def _row(prompt: object, completion: str) -> dict:
    return {"messages": list(prompt) + [{"role": "assistant", "content": completion}]}


@app.function(image=image, volumes={"/mnt/halo": volume}, cpu=8, memory=16384, timeout=3600)
def build(
    rollouts_path: str = "/mnt/halo/cfbench/rollouts_r5.jsonl",
    wc_raw_path: str = "/mnt/halo/cfbench/grpo_r5_wc.jsonl.raw.jsonl",
    teacher_path: str = "/mnt/halo/cfbench/teacher_hardband_r5.jsonl",
    replay_path: str = "/mnt/halo/cfbench/sft_sft-v7-onpolicy.jsonl",
    val_ref_path: str = "/mnt/halo/cfbench/val_200.jsonl",
    out_dir: str = "/mnt/halo/cfbench",
    per_problem: int = 2,
    sft_per_problem: int = 3,
    sft_wc_min: float = 0.50,
    max_chars: int = 3600,
    seed: int = 20261207,
    tag: str = "sft-v8-onpolicy",
) -> dict:
    """Build the Phase 3A pair and the Phase 3B dataset, then commit them to the `halo-runs` volume."""
    sys.path.insert(0, "/root")

    volume.reload()
    out = Path(out_dir)

    from cfbench import verifier
    # The near-duplicate exclusion below reuses the audit's own measure rather than restating it, so a
    # problem excluded here is exactly a problem `audit_data_modal.py` would flag at Gate 2.
    from cfbench.audit_data_modal import NEAR_DUP_FLAG as AUDIT_NEAR_DUP_FLAG
    from cfbench.audit_data_modal import _template_grams as audit_template_grams
    from cfbench.audit_data_modal import _word_ngrams as audit_word_ngrams

    # ---- inputs -------------------------------------------------------------------
    rollouts = _read_jsonl(Path(rollouts_path))
    wc_rows = _read_jsonl(Path(wc_raw_path))
    if len(wc_rows) != len(rollouts):
        raise RuntimeError(
            f"sidecar/rollout length mismatch: {len(wc_rows)} scores vs {len(rollouts)} problems"
        )

    wc_by_id: dict[str, list[float | None]] = {}
    for row, side in zip(rollouts, wc_rows, strict=True):
        pid = str(row.get("id") or "")
        if str(side.get("id") or "") != pid:
            raise RuntimeError(f"sidecar order mismatch at id {pid!r} vs {side.get('id')!r}")
        wc_by_id[pid] = list(side.get("wc") or [])

    # ---- the val_200 exclusion ----------------------------------------------------
    # `val_200.jsonl` holds raw dataset rows, so the prompt of a reference problem is derived the
    # same way a rollout's prompt was, which is what makes the prompt-key and user-text exclusions
    # below compare like with like.
    val_rows = _read_jsonl(Path(val_ref_path))
    val_ids = {str(r.get("id") or "") for r in val_rows if r.get("id")}
    val_prompts = [
        r["prompt"] if isinstance(r.get("prompt"), list) else verifier.build_prompt(r) for r in val_rows
    ]
    val_prompt_keys = {_prompt_key(p) for p in val_prompts}
    val_user_texts = {_user_text(p) for p in val_prompts}

    # Exact id and prompt equality miss Codeforces' sibling testset pairs: `1185/C1` sits in `val_200`
    # while the same statement ships as `1185/C2` in the rollout pool, so a row built from the pool
    # would still be selection-split data. Close that gap with the audit's own 8-gram containment
    # measure, which flags those siblings at 0.63-0.95.
    val_grams = [audit_word_ngrams(_user_text(p)) for p in val_prompts]
    val_template = audit_template_grams([g for g in val_grams if g])
    val_grams = [g - val_template for g in val_grams]
    val_gram_index: dict[tuple[str, ...], list[int]] = {}
    for i, grams in enumerate(val_grams):
        for gram in grams:
            val_gram_index.setdefault(gram, []).append(i)

    def _val_200_containment(prompt: object) -> float:
        """Worst 8-gram containment of `prompt` against any `val_200` problem, template removed."""
        grams = audit_word_ngrams(_user_text(prompt)) - val_template
        if not grams:
            return 0.0
        shared: dict[int, int] = {}
        for gram in grams:
            for i in val_gram_index.get(gram, ()):
                shared[i] = shared.get(i, 0) + 1
        return max((count / len(val_grams[i]) for i, count in shared.items() if val_grams[i]), default=0.0)

    # ---- the usable pool ----------------------------------------------------------
    problems: list[dict] = []
    excluded_val = 0
    excluded_val_neardup = 0
    for row in rollouts:
        pid = str(row.get("id") or "")
        prompt = row.get("prompt")
        if pid in val_ids or _prompt_key(prompt) in val_prompt_keys or _user_text(prompt) in val_user_texts:
            excluded_val += 1
            continue
        if _val_200_containment(prompt) >= AUDIT_NEAR_DUP_FLAG:
            excluded_val_neardup += 1
            continue
        wc_scores = wc_by_id.get(pid, [])
        passes: list[dict] = []
        for idx, (comp, status) in enumerate(
            zip(row.get("completions") or [], row.get("statuses") or [], strict=False)
        ):
            if status != "passed":
                continue
            text = str(comp or "").strip()
            if not _intact(text) or len(text) > max_chars:
                continue
            wc = wc_scores[idx] if idx < len(wc_scores) else None
            passes.append({"completion": text, "wc": wc, "chars": len(text)})
        if passes:
            problems.append(
                {
                    "id": pid,
                    "rating": row.get("rating"),
                    "band": row.get("band"),
                    "prompt": prompt,
                    "passes": passes,
                }
            )

    # ---- Phase 3A: the controlled pair (identical problems, identical row count) ---
    # Arm WC ranks by WhiteCircle score, so a problem belongs to the pair only when it has enough
    # scored passes to fill both arms from the same candidates.
    arm_problems = [
        p for p in problems if sum(1 for c in p["passes"] if c["wc"] is not None) >= per_problem
    ]
    rng = random.Random(seed)
    arm_wc_rows: list[dict] = []
    arm_exec_rows: list[dict] = []
    wc_scores_arm: list[float] = []
    for p in sorted(arm_problems, key=lambda x: str(x["id"])):
        ranked = sorted(
            (c for c in p["passes"] if c["wc"] is not None),
            key=lambda c: (-float(c["wc"]), c["chars"]),
        )
        for pick in ranked[:per_problem]:
            arm_wc_rows.append(_row(p["prompt"], pick["completion"]))
            wc_scores_arm.append(float(pick["wc"]))
        for pick in rng.sample(p["passes"], per_problem):
            arm_exec_rows.append(_row(p["prompt"], pick["completion"]))

    # ---- Phase 3B: the scaled dataset ---------------------------------------------
    seen: set[tuple[str, str]] = set()

    def _add(target: list[dict], prompt: object, completion: str) -> bool:
        key = (_prompt_key(prompt), hashlib.sha1(completion.encode("utf-8")).hexdigest())
        if key in seen:
            return False
        seen.add(key)
        target.append(_row(prompt, completion))
        return True

    sft_rows: list[dict] = []
    n_consensus = 0
    n_teacher = 0
    n_replay = 0

    for p in sorted(problems, key=lambda x: str(x["id"])):
        if len(p["passes"]) < 2:
            continue
        ranked = sorted(p["passes"], key=lambda c: (-(c["wc"] if c["wc"] is not None else -1.0), c["chars"]))
        taken = 0
        for pick in ranked:
            if taken >= sft_per_problem:
                break
            if pick["wc"] is None or pick["wc"] < sft_wc_min:
                continue
            if _add(sft_rows, p["prompt"], pick["completion"]):
                n_consensus += 1
                taken += 1

    teacher_file = Path(teacher_path)
    n_teacher_val_excluded = 0
    if teacher_file.exists():
        for row in _read_jsonl(teacher_file):
            prompt = row.get("prompt")
            comp = str(row.get("completion") or "").strip()
            if not prompt or not _intact(comp) or len(comp) > max_chars:
                continue
            if (
                str(row.get("id") or "") in val_ids
                or _prompt_key(prompt) in val_prompt_keys
                or _user_text(prompt) in val_user_texts
                or _val_200_containment(prompt) >= AUDIT_NEAR_DUP_FLAG
            ):
                n_teacher_val_excluded += 1
                continue
            if _add(sft_rows, prompt, comp):
                n_teacher += 1
    else:
        print(f"[warn] teacher input absent, skipping: {teacher_file}", flush=True)

    # The whole clean `sft-v7` replay: every round-1-to-4 row this project already trained on, kept
    # verbatim, minus anything `val_200` owns. The near-duplicate exclusion is the one that matters
    # here: `sft-v7` itself carries the val_200 sibling pairs its own audit found.
    n_replay_val_excluded = 0
    for row in _read_jsonl(Path(replay_path)):
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            continue
        prompt = [m for m in messages if isinstance(m, dict) and m.get("role") != "assistant"]
        assistant = "\n\n".join(
            str(m.get("content") or "") for m in messages if isinstance(m, dict) and m.get("role") == "assistant"
        ).strip()
        if not assistant or not prompt:
            continue
        if (
            _prompt_key(prompt) in val_prompt_keys
            or _user_text(prompt) in val_user_texts
            or _val_200_containment(prompt) >= AUDIT_NEAR_DUP_FLAG
        ):
            n_replay_val_excluded += 1
            continue
        if _add(sft_rows, prompt, assistant):
            n_replay += 1

    # ---- write ---------------------------------------------------------------------
    def _write(name: str, rows: list[dict]) -> str:
        path = out / name
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return str(path)

    arm_wc_path = _write("ab_arm_wc.jsonl", arm_wc_rows)
    arm_exec_path = _write("ab_arm_exec_only.jsonl", arm_exec_rows)
    sft_path = _write(f"sft_{tag}.jsonl", sft_rows)

    manifest = {
        "rollouts_path": str(rollouts_path),
        "wc_raw_path": str(wc_raw_path),
        "teacher_path": str(teacher_path) if teacher_file.exists() else None,
        "replay_path": str(replay_path),
        "val_ref_path": str(val_ref_path),
        "pool": {
            "rollout_problems": len(rollouts),
            "problems_with_passes": len(problems),
            "excluded_val_200_problems": excluded_val,
            "excluded_val_200_near_duplicates": excluded_val_neardup,
            "excluded_val_200_ids": len(val_ids),
            "near_dup_flag_threshold": AUDIT_NEAR_DUP_FLAG,
        },
        "arm_pair": {
            "problems": len(arm_problems),
            "rows_each": len(arm_wc_rows),
            "per_problem": per_problem,
            "wc_mean_selected": round(sum(wc_scores_arm) / len(wc_scores_arm), 4) if wc_scores_arm else None,
            "exec_only_seed": seed,
        },
        "sft": {
            "rows": len(sft_rows),
            "consensus_r5": n_consensus,
            "teacher": n_teacher,
            "teacher_val_200_excluded": n_teacher_val_excluded,
            "replay": n_replay,
            "replay_val_200_excluded": n_replay_val_excluded,
            "sft_per_problem": sft_per_problem,
            "sft_wc_min": sft_wc_min,
            "max_chars": max_chars,
        },
        "paths": {"arm_wc": arm_wc_path, "arm_exec_only": arm_exec_path, "sft": sft_path},
    }
    (out / "phase3_datasets_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    volume.commit()

    if not arm_wc_rows or len(arm_wc_rows) != len(arm_exec_rows):
        raise RuntimeError(f"arm pair is not usable: {len(arm_wc_rows)} vs {len(arm_exec_rows)} rows")
    if len(sft_rows) < 20:
        raise RuntimeError(f"too few sft rows: {len(sft_rows)}")

    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


@app.local_entrypoint()
def main(
    rollouts_path: str = "/mnt/halo/cfbench/rollouts_r5.jsonl",
    wc_raw_path: str = "/mnt/halo/cfbench/grpo_r5_wc.jsonl.raw.jsonl",
    teacher_path: str = "/mnt/halo/cfbench/teacher_hardband_r5.jsonl",
    replay_path: str = "/mnt/halo/cfbench/sft_sft-v7-onpolicy.jsonl",
    val_ref_path: str = "/mnt/halo/cfbench/val_200.jsonl",
    out_dir: str = "/mnt/halo/cfbench",
    per_problem: int = 2,
    sft_per_problem: int = 3,
    sft_wc_min: float = 0.50,
    max_chars: int = 3600,
    seed: int = 20261207,
    tag: str = "sft-v8-onpolicy",
) -> None:
    build.remote(
        rollouts_path=rollouts_path,
        wc_raw_path=wc_raw_path,
        teacher_path=teacher_path,
        replay_path=replay_path,
        val_ref_path=val_ref_path,
        out_dir=out_dir,
        per_problem=per_problem,
        sft_per_problem=sft_per_problem,
        sft_wc_min=sft_wc_min,
        max_chars=max_chars,
        seed=seed,
        tag=tag,
    )
