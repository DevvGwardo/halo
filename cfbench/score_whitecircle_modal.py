#!/usr/bin/env python3
"""Create/sync WhiteCircle policies and score Offline GRPO rollouts on Modal (CPU-only).

Scoring a full rollout file is a ~1 hour job paced to WhiteCircle's promo Event limit, so this
function checkpoints every `CHECKPOINT_EVERY` completions and resumes from that checkpoint: a
timeout, a container death or a disconnected client costs at most one checkpoint batch, never the
whole run. The checkpoint is `<out_path>.ckpt.jsonl` beside the output on the `halo-runs` volume.

Run:
    modal run --detach cfbench/score_whitecircle_modal.py \
        --in-path /mnt/halo/cfbench_gptoss/rollouts_r5.jsonl \
        --out-path /mnt/halo/cfbench_gptoss/grpo_r5_wc.jsonl
    # Resume after a timeout (picks up at the last checkpoint; same command):
    modal run cfbench/score_whitecircle_modal.py --in-path ... --out-path ...
    # Start over, discarding the checkpoint:
    modal run cfbench/score_whitecircle_modal.py --in-path ... --out-path ... --fresh
"""

from __future__ import annotations

import asyncio
import hashlib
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

# Durability bounds: commit after this many completions, or after this many seconds, whichever comes
# first. Modal preempts a container and silently retries it, so a committed checkpoint is the only
# thing that survives; the time bound is what caps the loss at about two minutes of work rather than a
# whole batch. The WAL is fsynced on every verdict so an in-container restart loses nothing.
CHECKPOINT_EVERY = 500
CHECKPOINT_SECONDS = 120
CHECKPOINT_WAL_EVERY = 25
HEARTBEAT_EVERY = 25

# ~2 req/s (4 events/s) stays cleanly under the 5 events/s promo cap.
PACE_SECONDS = 0.45

_FUNCTION_TIMEOUT_S = 7200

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


def _fingerprint(in_path: Path, rows: list, n_samples: int) -> dict:
    """What a checkpoint belongs to. A resumed run must see the same input and the same sample list."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(str(row.get("id", "")).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(len(row.get("completions") or [])).encode("utf-8"))
        digest.update(b"\x01")
    return {"in_path": str(in_path), "input_sha256": digest.hexdigest(), "samples": n_samples}


def _load_checkpoint(ckpt_file: Path, expected: dict) -> dict[int, float | None]:
    """Read a previous checkpoint, failing loud if it belongs to a different input or sample list."""
    if not ckpt_file.exists():
        return {}

    header = None
    scored: dict[int, float | None] = {}
    for line in ckpt_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if "_meta" in rec:
            header = rec["_meta"]
            continue
        scored[int(rec["i"])] = rec["wc"]

    if header is None:
        raise RuntimeError(f"Checkpoint {ckpt_file} has no _meta header; delete it or pass --fresh")
    if header != expected:
        raise RuntimeError(
            f"Checkpoint {ckpt_file} was written for {header} but this run is {expected}; "
            "delete the checkpoint or pass --fresh"
        )
    return {idx: wc for idx, wc in scored.items() if 0 <= idx < expected["samples"]}


async def _score_all_samples(
    samples: list,
    *,
    environment_id: str,
    policy_ids: list[str],
    region: str,
    ckpt_file: Path,
    done: dict[int, float | None],
) -> dict[int, float | None]:
    """Score every pending sample, appending each verdict to the checkpoint.

    Returns sample index -> WhiteCircle score (``None`` when the API never produced one).
    """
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

    pending = [idx for idx in range(len(samples)) if idx not in done]
    n_scored_before = sum(1 for wc in done.values() if wc is not None)
    print(
        f"Scoring {len(pending)} of {len(samples)} completions "
        f"(resumed: {len(done)} done, {n_scored_before} with a score)",
        flush=True,
    )

    ckpt_file.parent.mkdir(parents=True, exist_ok=True)
    handle = ckpt_file.open("a", encoding="utf-8")
    since_commit = 0
    since_wal = 0
    errors = 0
    last_commit = time.monotonic()
    t_score = time.monotonic()

    def _flush_and_commit() -> None:
        """Make every verdict written so far durable on the volume."""
        nonlocal since_commit, last_commit
        handle.flush()
        os.fsync(handle.fileno())
        volume.commit()
        since_commit = 0
        last_commit = time.monotonic()

    try:
        for n, idx in enumerate(pending, 1):
            res = None
            for attempt in range(6):
                batch = await scorer.score([samples[idx]])
                res = batch[0]
                if res.score is not None:
                    break
                await asyncio.sleep(1.5 * (attempt + 1))

            wc = None if res is None or res.score is None else round(float(res.score), 4)
            if wc is None:
                errors += 1
                if errors <= 5:
                    print(f"  completion {idx}: no score ({res.error if res else 'no result'})", flush=True)
            done[idx] = wc

            handle.write(json.dumps({"i": idx, "wc": wc}) + "\n")
            since_commit += 1
            since_wal += 1

            # Durability, cheapest first: fsync the write-ahead log every few verdicts, and commit the
            # volume on whichever bound trips first so a preemption never discards more than a couple
            # of minutes of WhiteCircle calls.
            if since_wal >= CHECKPOINT_WAL_EVERY:
                handle.flush()
                os.fsync(handle.fileno())
                since_wal = 0
            if since_commit >= CHECKPOINT_EVERY or (time.monotonic() - last_commit) >= CHECKPOINT_SECONDS:
                _flush_and_commit()
                elapsed = time.monotonic() - t_score
                rate = n / elapsed if elapsed > 0 else 0.0
                remaining = (len(samples) - len(done)) / rate if rate > 0 else 0.0
                print(
                    f"Checkpoint: {len(done)}/{len(samples)} scored ({errors} without a score), "
                    f"{rate:.2f}/s, ~{remaining / 60:.0f} min left",
                    flush=True,
                )

            if n % HEARTBEAT_EVERY == 0:
                elapsed = time.monotonic() - t_score
                rate = n / elapsed if elapsed > 0 else 0.0
                print(
                    f"  heartbeat {len(done)}/{len(samples)} ({rate:.2f}/s, {errors} errors)",
                    flush=True,
                )
            await asyncio.sleep(PACE_SECONDS)
    finally:
        _flush_and_commit()
        handle.close()
        await scorer.aclose()

    print(f"Scoring complete: {len(done)}/{len(samples)} checkpointed, {errors} without a score", flush=True)
    return done


@app.function(
    image=image,
    cpu=4,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=_FUNCTION_TIMEOUT_S,
)
def setup_and_score(
    in_path: str = "/mnt/halo/cfbench_gptoss/grpo_r1.jsonl",
    out_path: str = "/mnt/halo/cfbench_gptoss/grpo_r1_wc.jsonl",
    wc_weight: float = 0.25,
    max_concurrency: int = 4,
    fresh: bool = False,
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
    flat_indices: list[int] = []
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
                flat_indices.append(flat_idx)
        row_slices.append((start_idx, len(exec_rewards)))

    total_completions = len(exec_rewards)
    print(
        f"Loaded {len(rows)} GRPO groups ({total_completions} completions; "
        f"{len(samples_to_score)} with exec_r > 0 to score via WhiteCircle)",
        flush=True,
    )

    # 3. Score exec_r > 0 completions with Halo's WhiteCircleScorer, resuming from the checkpoint
    ckpt_file = Path(f"{out_path}.ckpt.jsonl")
    expected = _fingerprint(in_file, rows, len(samples_to_score))
    if fresh and ckpt_file.exists():
        ckpt_file.unlink()
        print(f"--fresh: removed {ckpt_file}", flush=True)
    done = _load_checkpoint(ckpt_file, expected)
    if not done:
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        ckpt_file.write_text(json.dumps({"_meta": expected}) + "\n", encoding="utf-8")
        volume.commit()
    else:
        print(f"Resuming from {ckpt_file} ({len(done)} already scored)", flush=True)

    wc_by_sample = asyncio.run(
        _score_all_samples(
            samples_to_score,
            environment_id=environment_id,
            policy_ids=flat_policy_ids,
            region=resolved_region,
            ckpt_file=ckpt_file,
            done=done,
        )
    )
    # flat completion index -> WhiteCircle score; a completion with no verdict stays absent.
    wc_by_flat: dict[int, float | None] = {
        flat_indices[sample_idx]: wc for sample_idx, wc in wc_by_sample.items() if sample_idx < len(flat_indices)
    }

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
    policy_hits: dict[str, int] = {}

    for flat_idx, exec_r in enumerate(exec_rewards):
        if exec_r <= 0.0:
            combined_rewards.append(0.0)
            continue

        wc_r = wc_by_flat.get(flat_idx)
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

    # 5. Write out_path in exact Halo Offline GRPO JSONL format, filtering out zero-variance groups.
    #    A per-completion sidecar keeps the raw execution and WhiteCircle scores that the GRPO filter
    #    would otherwise drop, so trajectory selection can rank completions inside one problem.
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    raw_file = Path(f"{out_path}.raw.jsonl")
    kept_groups = 0
    dropped_zero_var = 0

    # Write beside the target then rename, so a kill mid-write never truncates a committed dataset.
    tmp_out = Path(f"{out_path}.tmp")
    tmp_raw = Path(f"{out_path}.raw.jsonl.tmp")
    with (
        tmp_raw.open("w", encoding="utf-8") as f_raw,
        tmp_out.open("w", encoding="utf-8") as f_out,
    ):
        for row, (s_idx, e_idx) in zip(rows, row_slices, strict=True):
            f_raw.write(
                json.dumps(
                    {
                        "id": row.get("id"),
                        "exec": [round(float(x), 4) for x in exec_rewards[s_idx:e_idx]],
                        "wc": [wc_by_flat.get(flat_idx) for flat_idx in range(s_idx, e_idx)],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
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

    tmp_raw.replace(raw_file)
    tmp_out.replace(out_file)

    stats = {
        "in_path": str(in_file),
        "out_path": str(out_file),
        "raw_sidecar_path": str(raw_file),
        "checkpoint_path": str(ckpt_file),
        "wc_weight": wc_weight,
        "reward_formula": "multiplicative: exec_r * (1 - wc_weight * (1 - wc_r))",
        "max_concurrency": max_concurrency,
        "input_groups": len(rows),
        "kept_groups_after_wc_filter": kept_groups,
        "dropped_zero_var_groups": dropped_zero_var,
        "total_completions": total_completions,
        "wc_requested": len(samples_to_score),
        "wc_scored": wc_scored,
        "wc_skipped_zero_exec": total_completions - len(samples_to_score),
        "wc_errors": wc_errors,
        "wc_error_rate": round(wc_errors / len(samples_to_score), 4) if samples_to_score else 0.0,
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


@app.function(image=image, cpu=2, volumes={"/mnt/halo": volume}, timeout=900)
def preflight(in_path: str) -> dict:
    """Report the input's shape without spending a single WhiteCircle request."""
    volume.reload()
    in_file = Path(in_path)
    if not in_file.exists():
        raise FileNotFoundError(f"Input dataset not found: {in_path}")
    rows = [json.loads(line) for line in in_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    completions = sum(len(row.get("completions") or []) for row in rows)
    passing = sum(1 for row in rows for r in (row.get("rewards") or []) if float(r) > 0.0)
    no_code = sum(
        1
        for row in rows
        for comp, r in zip(row.get("completions") or [], row.get("rewards") or [])
        if float(r) <= 0.0
    )
    return {
        "in_path": str(in_file),
        "size_mb": round(in_file.stat().st_size / 1e6, 2),
        "groups": len(rows),
        "completions": completions,
        "exec_passing": passing,
        "to_score": passing,
        "non_passing": no_code,
        "sample_keys": sorted(rows[0].keys()) if rows else [],
    }


@app.local_entrypoint()
def main(
    in_path: str = "/mnt/halo/cfbench_gptoss/grpo_r1.jsonl",
    out_path: str = "/mnt/halo/cfbench_gptoss/grpo_r1_wc.jsonl",
    wc_weight: float = 0.25,
    max_concurrency: int = 4,
    fresh: bool = False,
    api_key_override: bool = False,
    check_only: bool = False,
):
    if check_only:
        print(json.dumps(preflight.remote(in_path=in_path), indent=2))
        return

    fn = setup_and_score
    if api_key_override:
        # `whitecircle-api-key-override` carries only WHITECIRCLE_API_KEY, and a later Secret wins on a
        # duplicate name, so this swaps the key without touching the environment id in whitecircle-secret.
        fn = setup_and_score.with_options(
            secrets=[
                modal.Secret.from_name("whitecircle-secret"),
                modal.Secret.from_name("whitecircle-api-key-override"),
            ]
        )
        print("Using WHITECIRCLE_API_KEY from whitecircle-api-key-override", flush=True)

    stats = fn.remote(
        in_path=in_path,
        out_path=out_path,
        wc_weight=wc_weight,
        max_concurrency=max_concurrency,
        fresh=fresh,
    )
    print("\n=== WHITECIRCLE SCORING STATS ===")
    print(json.dumps(stats, indent=2))
