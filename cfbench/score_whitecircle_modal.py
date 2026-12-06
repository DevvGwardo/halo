#!/usr/bin/env python3
"""Create/sync WhiteCircle policies and score Offline GRPO rollouts on Modal (CPU-only).

Run:
    modal run cfbench/score_whitecircle_modal.py
    modal run cfbench/score_whitecircle_modal.py --in-path /mnt/halo/cfbench/grpo_r1.jsonl --out-path /mnt/halo/cfbench/grpo_r1_wc.jsonl
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

CFBENCH_LOCAL = Path(__file__).resolve().parent
CFBENCH_CONTAINER = "/root/cfbench"
POLICIES_CONTAINER_PATH = f"{CFBENCH_CONTAINER}/whitecircle_policies.json"
CREATE_POLICIES_SCRIPT = "/workspace/scripts/before_training/create_whitecircle_policies.py"

app = modal.App("halo-cfbench-whitecircle")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --no-cache-dir 'whitecircle>=0.1.0,<0.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(str(CFBENCH_LOCAL), CFBENCH_CONTAINER)
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _sync_policies(environment_id: str, region: str) -> tuple[dict[str, list[str]], str]:
    """Run Halo's create_whitecircle_policies.py and parse the emitted YAML rewards block."""
    import yaml

    cmd = [
        sys.executable,
        CREATE_POLICIES_SCRIPT,
        "--environment-id",
        environment_id,
        "--policies",
        POLICIES_CONTAINER_PATH,
    ]
    if region:
        cmd.extend(["--region", region])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"create_whitecircle_policies.py failed with exit code {proc.returncode}")

    parsed = yaml.safe_load(proc.stdout) or {}
    rewards_list = parsed.get("rewards") or []
    if not rewards_list:
        raise RuntimeError(f"Unexpected output from create_whitecircle_policies.py: {proc.stdout!r}")

    policy_ids: dict[str, list[str]] = {}
    resolved_region = region
    for term_cfg in rewards_list:
        name = str(term_cfg["name"])
        ids = [str(pid) for pid in (term_cfg.get("policies") or term_cfg.get("checklist") or [])]
        policy_ids[name] = ids
        if not resolved_region and term_cfg.get("region"):
            resolved_region = str(term_cfg["region"]).strip().lower()

    return policy_ids, resolved_region or "us"


async def _score_all_samples(
    samples: list,
    environment_id: str,
    policy_ids: list[str],
    region: str,
    max_concurrency: int,
    batch_size: int = 1,
) -> list:
    """Score all ScoringSample instances using Halo's WhiteCircleScorer with promo rate-limit pacing."""
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import WhiteCircleRegion, WhiteCircleTerm

    term = WhiteCircleTerm(
        name="cfbench_quality",
        environment_id=environment_id,
        policies=tuple(policy_ids),
        region=WhiteCircleRegion(region),
        max_concurrency=1,
        max_retries=8,
    )
    scorer = WhiteCircleScorer(term)
    await scorer.verify()

    results = []
    try:
        for idx, sample in enumerate(samples):
            res = None
            for attempt in range(6):
                batch_results = await scorer.score([sample])
                res = batch_results[0]
                if res.score is not None:
                    break
                await asyncio.sleep(1.5 * (attempt + 1))
            results.append(res)
            await asyncio.sleep(0.45)  # ~2 req/s (4 events/s) stays cleanly under 5 events/s promo cap
            if (idx + 1) % 50 == 0 or (idx + 1) == len(samples):
                scored_so_far = sum(1 for r in results if r is not None and r.score is not None)
                print(
                    f"Scored {idx + 1}/{len(samples)} completions via WhiteCircle (valid={scored_so_far})...",
                    flush=True,
                )
    finally:
        await scorer.aclose()

    return results


@app.function(
    image=image,
    cpu=4,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=3600,
)
def setup_and_score(
    in_path: str = "/mnt/halo/cfbench/grpo_r1.jsonl",
    out_path: str = "/mnt/halo/cfbench/grpo_r1_wc.jsonl",
    wc_weight: float = 0.25,
    max_concurrency: int = 4,
) -> dict:
    """Sync WhiteCircle policies, score every completion in in_path, and write combined GRPO rewards."""
    from halo.rewards.samples import ScoringSample

    t_start = time.time()
    volume.reload()

    if not (0.0 <= wc_weight <= 1.0):
        raise ValueError(f"wc_weight must be in [0, 1], got {wc_weight}")

    environment_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    if not environment_id:
        raise RuntimeError("WHITECIRCLE_ENVIRONMENT_ID is not set in whitecircle-secret")
    region = os.environ.get("WHITECIRCLE_REGION", "").strip().lower()

    # 1. Create / sync policies in WhiteCircle via Halo's CLI script
    policy_ids_by_set, resolved_region = _sync_policies(environment_id, region)
    flat_policy_ids = [pid for ids in policy_ids_by_set.values() for pid in ids]
    print(
        f"Synced WhiteCircle policies (region={resolved_region}): {json.dumps(policy_ids_by_set)}",
        flush=True,
    )

    # 2. Load input Offline GRPO JSONL (only score completions with exec_r > 0.0 to save API calls)
    in_file = Path(in_path)
    if not in_file.exists():
        raise FileNotFoundError(f"Input dataset not found: {in_path}")

    rows = [json.loads(line) for line in in_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples_to_score: list[ScoringSample] = []
    score_map_indices: list[int] = []
    exec_rewards: list[float] = []
    row_slices: list[tuple[int, int]] = []

    for row in rows:
        prompt = row["prompt"]
        completions = row["completions"]
        rewards = row["rewards"]
        if len(completions) != len(rewards):
            raise ValueError(f"Row completions/rewards length mismatch: {len(completions)} vs {len(rewards)}")
        start_idx = len(exec_rewards)
        for comp, exec_r in zip(completions, rewards, strict=True):
            er = float(exec_r)
            flat_idx = len(exec_rewards)
            exec_rewards.append(er)
            if er > 0.0:
                comp_msgs = comp if isinstance(comp, list) else [{"role": "assistant", "content": str(comp)}]
                ans_text = str(comp_msgs[-1].get("content", "")) if comp_msgs else ""
                samples_to_score.append(ScoringSample(prompt=prompt, completion=comp_msgs, final_answer=ans_text))
                score_map_indices.append(flat_idx)
        row_slices.append((start_idx, len(exec_rewards)))

    total_completions = len(exec_rewards)
    print(
        f"Loaded {len(rows)} GRPO groups ({total_completions} completions; "
        f"{len(samples_to_score)} with exec_r > 0 to score via WhiteCircle)",
        flush=True,
    )

    # 3. Score exec_r > 0 completions with Halo's WhiteCircleScorer
    raw_score_results = asyncio.run(
        _score_all_samples(
            samples=samples_to_score,
            environment_id=environment_id,
            policy_ids=flat_policy_ids,
            region=resolved_region,
            max_concurrency=max_concurrency,
        )
    )
    score_results: list = [None] * total_completions
    for flat_idx, res in zip(score_map_indices, raw_score_results, strict=True):
        score_results[flat_idx] = res

    # 4. Combine execution reward with WhiteCircle multiplicative anti-bloat penalty
    #    combined = exec_r * (1 - wc_weight * (1 - wc_r))
    #    Ensures clean failures NEVER outrank bloated full passes while strongly penalizing bloat among passers.
    wc_scored = 0
    wc_flagged = 0
    wc_errors = 0
    wc_histogram: dict[str, int] = {}
    full_pass_wc_scores: list[float] = []
    partial_wc_scores: list[float] = []
    combined_rewards: list[float] = []

    for exec_r, res in zip(exec_rewards, score_results, strict=True):
        if exec_r <= 0.0:
            combined_rewards.append(0.0)
            continue

        wc_r = res.score if res is not None else None
        if wc_r is None:
            wc_errors += 1
            combined_rewards.append(exec_r)
            continue

        wc_scored += 1
        bucket = f"{wc_r:.2f}"
        wc_histogram[bucket] = wc_histogram.get(bucket, 0) + 1
        if wc_r < 1.0:
            wc_flagged += 1
        if exec_r >= 0.9:
            full_pass_wc_scores.append(wc_r)
        else:
            partial_wc_scores.append(wc_r)

        final_r = round(exec_r * (1.0 - wc_weight * (1.0 - wc_r)), 4)
        combined_rewards.append(final_r)

    # 5. Write out_path in exact Halo Offline GRPO JSONL format, filtering out zero-variance groups
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    kept_groups = 0
    dropped_zero_var = 0
    with out_file.open("w", encoding="utf-8") as f_out:
        for row, (s_idx, e_idx) in zip(rows, row_slices, strict=True):
            grp_rewards = combined_rewards[s_idx:e_idx]
            if not grp_rewards or (max(grp_rewards) - min(grp_rewards)) < 0.05 or max(grp_rewards) < 0.5:
                dropped_zero_var += 1
                continue
            kept_groups += 1
            out_row = {
                "prompt": row["prompt"],
                "completions": row["completions"],
                "rewards": grp_rewards,
            }
            f_out.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    stats = {
        "in_path": str(in_file),
        "out_path": str(out_file),
        "wc_weight": wc_weight,
        "reward_formula": "multiplicative: exec_r * (1 - wc_weight * (1 - wc_r))",
        "max_concurrency": max_concurrency,
        "input_groups": len(rows),
        "kept_groups_after_wc_filter": kept_groups,
        "dropped_zero_var_groups": dropped_zero_var,
        "total_completions": total_completions,
        "wc_scored": wc_scored,
        "wc_skipped_zero_exec": total_completions - len(samples_to_score),
        "wc_errors": wc_errors,
        "wc_flagged_rate": round(wc_flagged / wc_scored, 4) if wc_scored else 0.0,
        "wc_score_histogram": dict(sorted(wc_histogram.items())),
        "mean_wc_score_full_pass": round(sum(full_pass_wc_scores) / len(full_pass_wc_scores), 4)
        if full_pass_wc_scores
        else None,
        "mean_wc_score_partial": round(sum(partial_wc_scores) / len(partial_wc_scores), 4)
        if partial_wc_scores
        else None,
        "policy_ids": policy_ids_by_set,
        "elapsed_s": round(time.time() - t_start, 1),
    }

    stats_file = Path(f"{out_path}.stats.json")
    stats_file.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    volume.commit()
    print(json.dumps(stats, indent=2), flush=True)
    return stats


@app.local_entrypoint()
def main(
    in_path: str = "/mnt/halo/cfbench/grpo_r1.jsonl",
    out_path: str = "/mnt/halo/cfbench/grpo_r1_wc.jsonl",
    wc_weight: float = 0.25,
    max_concurrency: int = 4,
):
    stats = setup_and_score.remote(
        in_path=in_path,
        out_path=out_path,
        wc_weight=wc_weight,
        max_concurrency=max_concurrency,
    )
    print("\n=== WHITECIRCLE SCORING STATS ===")
    print(json.dumps(stats, indent=2))
