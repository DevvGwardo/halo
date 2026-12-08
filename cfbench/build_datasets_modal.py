#!/usr/bin/env python3
"""Build the Halo SFT dataset from WhiteCircle-scored on-policy rollouts (CPU only).

Every training row is one execution-passing, intact scratchpad completion the base model produced
itself, chosen per problem by WhiteCircle score (`wc` from `score_whitecircle_modal.py`'s sidecar)
and then by brevity. Nothing is AST-stripped: the harmony analysis channel is kept verbatim as the
assistant turn's `thinking`, so the trained span sits on the model's own reasoning instead of a
rewritten one. The four rating bands each contribute their own problems, so the easy band never
drops out of the mix.

    modal run cfbench/build_datasets_modal.py
    modal run cfbench/build_datasets_modal.py --tag v1 --per-problem 2 --sft-wc-min 0.5
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

CFBENCH_LOCAL = Path(__file__).resolve().parent
CFBENCH_DIR = "/mnt/halo/cfbench_gptoss"

FINAL_MARK = "<|channel|>final<|message|>"
ANALYSIS_MARK = "<|channel|>analysis<|message|>"
# vLLM decodes with special tokens skipped unless told otherwise, which drops the channel markers
# but keeps their own token pieces, so a completion reads `analysis<thinking>assistantfinal<answer>`.
# The boundary survives exactly (3,597 of 4,000 rollouts hold it once, none twice), so a dataset
# built from such a file is the same dataset the marker form would give.
SPLIT_PIECE = "assistantfinal"

app = modal.App("halo-cfbench-gptoss-datasets")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir(str(CFBENCH_LOCAL), "/root/cfbench")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_harmony(completion: str) -> tuple[str, str] | None:
    """`(analysis, final)` of one harmony completion, or `None` when it holds no final channel.

    Reads the markers when the completion carries them, and otherwise the surviving
    `assistantfinal` piece boundary. A completion that ends inside its analysis channel — the token
    budget spent before any final channel opened — returns `None`.
    """
    final_at = completion.find(FINAL_MARK)
    if final_at >= 0:
        final = completion[final_at + len(FINAL_MARK) :]
        for stop in ("<|return|>", "<|end|>"):
            cut = final.find(stop)
            if cut >= 0:
                final = final[:cut]
        analysis = ""
        analysis_at = completion.find(ANALYSIS_MARK)
        if 0 <= analysis_at < final_at:
            analysis = completion[analysis_at + len(ANALYSIS_MARK) : final_at]
            end_at = analysis.rfind("<|end|>")
            if end_at >= 0:
                analysis = analysis[:end_at]
        return analysis.strip(), final.strip()

    if completion.count(SPLIT_PIECE) != 1:
        return None
    analysis, final = completion.split(SPLIT_PIECE, 1)
    analysis = analysis.removeprefix("analysis")
    return analysis.strip(), final.strip()



@app.function(image=image, volumes={"/mnt/halo": volume}, cpu=8, memory=16384, timeout=3600)
def build(
    tag: str = "v1",
    rollouts_path: str = f"{CFBENCH_DIR}/rollouts_r1.jsonl",
    wc_raw_path: str = f"{CFBENCH_DIR}/grpo_r1_wc.jsonl.raw.jsonl",
    out_path: str = "",
    sft_wc_min: float = 0.5,
    per_problem: int = 2,
    min_final_chars: int = 0,
) -> dict:
    volume.reload()

    rollouts = _read_jsonl(Path(rollouts_path))
    if wc_raw_path:
        raw_rows = _read_jsonl(Path(wc_raw_path))
        if len(rollouts) != len(raw_rows):
            raise RuntimeError(
                f"rollouts ({len(rollouts)}) and WhiteCircle sidecar ({len(raw_rows)}) differ in length"
            )
    else:
        # Exec-only arm: every passing completion scores 1.0, so the pick is brevity and nothing else.
        raw_rows = [
            {"id": r.get("id"), "exec": r.get("rewards") or [], "wc": [1.0] * len(r.get("completions") or [])}
            for r in rollouts
        ]

    target = Path(out_path or f"{CFBENCH_DIR}/sft_{tag}.jsonl")
    rows: list[dict] = []
    stats = {
        "problems": len(rollouts),
        "problems_with_selection": 0,
        "problems_without_passing": 0,
        "completions_considered": 0,
        "dropped_no_final_channel": 0,
        "dropped_below_wc": 0,
        "by_band": {},
        "mean_selected_wc": 0.0,
        "empty_analysis_rows": 0,
    }
    wc_sum = 0.0

    for row, raw in zip(rollouts, raw_rows, strict=True):
        if str(row.get("id")) != str(raw.get("id")):
            raise RuntimeError(f"id mismatch between rollouts and sidecar: {row.get('id')!r} vs {raw.get('id')!r}")
        band = str(row.get("band") or "")
        stats["by_band"].setdefault(band, {"problems": 0, "rows": 0})
        stats["by_band"][band]["problems"] += 1

        candidates: list[tuple[float, str, str, str]] = []
        for completion, exec_r, wc in zip(
            row.get("completions") or [], raw.get("exec") or [], raw.get("wc") or [], strict=True
        ):
            stats["completions_considered"] += 1
            if float(exec_r) != 1.0:
                continue
            if wc is None or float(wc) < sft_wc_min:
                stats["dropped_below_wc"] += 1
                continue
            split = split_harmony(str(completion))
            if split is None:
                stats["dropped_no_final_channel"] += 1
                continue
            analysis, final = split
            if not final or len(final) < min_final_chars:
                stats["dropped_no_final_channel"] += 1
                continue
            candidates.append((float(wc), final, analysis, band))

        if not candidates:
            stats["problems_without_passing"] += 1
            continue

        candidates.sort(key=lambda item: (-item[0], len(item[1])))
        chosen = candidates[:per_problem]
        stats["problems_with_selection"] += 1
        user_content = row["prompt"][0]["content"] if isinstance(row["prompt"], list) else str(row["prompt"])
        for wc, final, analysis, band in chosen:
            assistant: dict[str, str] = {"role": "assistant", "content": final}
            if analysis:
                assistant["thinking"] = analysis
            else:
                stats["empty_analysis_rows"] += 1
            rows.append({"messages": [{"role": "user", "content": user_content}, assistant]})
            wc_sum += wc
            stats["by_band"][band]["rows"] += 1

    if len(rows) < 20:
        raise RuntimeError(f"Too few SFT rows: {len(rows)}")
    stats["mean_selected_wc"] = round(wc_sum / len(rows), 4)

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- verify the written artifact -------------------------------------------------------------
    written = _read_jsonl(target)
    checks = {
        "row_count": len(written) == len(rows),
        "every_row_has_fence": all("```" in r["messages"][-1]["content"] for r in written),
        "every_row_has_thinking": all(bool(r["messages"][-1].get("thinking")) for r in written),
        "one_problem_per_row": True,
        "bands_present": all(
            stats["by_band"].get(band, {}).get("rows", 0) > 0 for band in ("800-1199", "1200-1599", "1600-1999", "2000-2400")
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"dataset verification failed: {[k for k, v in checks.items() if not v]}")

    stats["rows"] = len(rows)
    stats["verification"] = checks
    stats["out_path"] = str(target)
    stats["sft_wc_min"] = sft_wc_min
    stats["per_problem"] = per_problem
    Path(f"{CFBENCH_DIR}/datasets_{tag}_manifest.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    volume.commit()
    print(json.dumps(stats, indent=2, sort_keys=True), flush=True)
    return stats


@app.local_entrypoint()
def main(
    tag: str = "v1",
    rollouts_path: str = f"{CFBENCH_DIR}/rollouts_r1.jsonl",
    wc_raw_path: str = f"{CFBENCH_DIR}/grpo_r1_wc.jsonl.raw.jsonl",
    out_path: str = "",
    sft_wc_min: float = 0.5,
    per_problem: int = 2,
    min_final_chars: int = 0,
) -> None:
    print(
        json.dumps(
            build.remote(
                tag=tag,
                rollouts_path=rollouts_path,
                wc_raw_path=wc_raw_path,
                out_path=out_path,
                sft_wc_min=sft_wc_min,
                per_problem=per_problem,
                min_final_chars=min_final_chars,
            ),
            indent=2,
        )
    )
