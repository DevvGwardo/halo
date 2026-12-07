#!/usr/bin/env python3
"""Mine and execution-verify teacher solutions for the `r5` hard-band zero-pass problems (CPU-only).

Targets exactly the `1600-2400` problems where the `r5` fan-out produced no passing completion, so
teacher budget goes where the policy is actually failing. Each candidate is graded against the first
20 official tests at full depth (`stop_on_fail=False`), and only a clean full-depth pass is written.

Teacher text is stored verbatim. Nothing here runs `ast.unparse`, so any scratchpad the teacher emits
survives into the SFT data.

Run:
    modal run cfbench/gen_teacher_hardband_modal.py --provider nebius
    modal run cfbench/gen_teacher_hardband_modal.py --provider nebius --models-only
    modal run cfbench/gen_teacher_hardband_modal.py --provider openrouter
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal

CFBENCH_LOCAL = Path(__file__).resolve().parent
CFBENCH_CONTAINER = "/root/cfbench"

# provider -> (OpenAI-compatible base URL, secret holding the key, env var inside that secret)
PROVIDER_ENDPOINTS = {
    "openrouter": ("https://openrouter.ai/api/v1", "openrouter-secret", "OPENROUTER_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "mistral-secret", "MISTRAL_API_KEY"),
    "nebius": ("https://api.tokenfactory.nebius.com/v1", "nebius-secret", "NEBIUS_API_KEY"),
}
DEFAULT_MODELS = {
    "openrouter": "mistralai/mistral-large-4-0",
    "mistral": "mistral-large-4",
    "nebius": "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast",
}
# A reasoning model spends most of its budget on chain of thought, so its answer needs headroom a
# non-reasoning endpoint does not.
DEFAULT_MAX_TOKENS = {"openrouter": 8192, "mistral": 8192, "nebius": 32768}
PROVIDER_EXTRA_BODY: dict[str, dict[str, Any]] = {
    "nebius": {"reasoning_effort": "medium"},
}
# The budget a retry may escalate to when a run of thinking returns no answer.
MAX_TOKEN_CEILING = 65536

FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are an expert competitive programmer. For each problem, write:\n"
    "1. A brief 'Approach:' section of at most 5 concise bullet points (under 150 words total) "
    "stating the key observation, algorithm, time/space complexity, and critical edge cases.\n"
    "2. Immediately after, ONE complete, self-contained Python 3 solution inside a single "
    "```python fenced code block using only the Python standard library (stdin/stdout).\n"
    "Keep the entire response concise (under 700 words)."
)

HARD_BANDS = {"1600-1999", "2000-2400"}
FULL_GRADE_TESTS = 20


def _band_of(rating: int) -> str:
    """Rating band of a problem, in the same buckets the rollout files carry."""
    if rating < 1200:
        return "800-1199"
    if rating < 1600:
        return "1200-1599"
    if rating < 2000:
        return "1600-1999"
    return "2000-2400"

app = modal.App("halo-cfbench-teacher-hardband")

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


def _flatten_text(content: object) -> str:
    """All text a provider returned, in order.

    A reasoning model puts its chain of thought in a separate field, and some endpoints hand back
    `content` as typed blocks with thinking nested inside. Collecting every `text` field keeps the
    answer whether the endpoint returns a string or blocks.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        return "".join(_flatten_text(v) for v in content.values())
    if isinstance(content, list):
        return "".join(_flatten_text(item) for item in content)
    return ""


def _call_teacher(
    provider: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 8192,
    temperature: float = 0.2,
    max_retries: int = 6,
    extra_body: dict[str, Any] | None = None,
) -> tuple[str | None, str | None]:
    """One chat completion against an OpenAI-compatible endpoint, with backoff on 429/5xx."""
    url = f"{PROVIDER_ENDPOINTS[provider][0]}/chat/completions"
    request_body: dict[str, Any] = {}
    if extra_body:
        request_body.update(extra_body)
    request_body.update(
        {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    )
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    last_err = "unknown_error"
    for attempt in range(max_retries):
        payload = json.dumps(request_body).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            if not choices:
                return None, "empty_choices"
            choice = choices[0]
            content = _flatten_text((choice.get("message") or {}).get("content")).strip()
            if content:
                return content, None
            # A reasoning model can spend the whole budget on its chain of thought and return an
            # empty answer with `finish_reason: length`. Raising the budget is the only way it
            # reaches an answer, so the reason travels with the error and the retry gets headroom.
            finish = choice.get("finish_reason")
            if finish == "length" and request_body["max_tokens"] < MAX_TOKEN_CEILING and attempt + 1 < max_retries:
                request_body["max_tokens"] = min(int(request_body["max_tokens"]) * 2, MAX_TOKEN_CEILING)
                continue
            return None, f"empty_content(finish_reason={finish})"
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:250]
            except Exception:
                pass
            last_err = f"HTTP {exc.code}: {detail}"
            if exc.code in (429, 500, 502, 503, 504, 529) and attempt + 1 < max_retries:
                time.sleep(min(2.0 * (2**attempt) + random.uniform(0.0, 0.5), 25.0))
                continue
            return None, last_err
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < max_retries:
                time.sleep(min(2.0 * (2**attempt), 20.0))
                continue
            return None, last_err
    return None, last_err


def _target_ids(rollouts_path: Path) -> list[str]:
    """Hard-band problems with zero fully-passing completions, sorted so sharding is deterministic."""
    ids: list[str] = []
    for line in rollouts_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("band") or "") not in HARD_BANDS:
            continue
        if "passed" in (row.get("statuses") or []):
            continue
        pid = str(row.get("id") or "")
        if pid:
            ids.append(pid)
    return sorted(set(ids))


probe_image = modal.Image.debian_slim(python_version="3.12")


@app.function(
    image=probe_image,
    timeout=600,
    secrets=[
        modal.Secret.from_name("openrouter-secret"),
        modal.Secret.from_name("mistral-secret"),
        modal.Secret.from_name("nebius-secret"),
    ],
)
def list_models(provider: str = "nebius", base_url: str = "") -> dict[str, Any]:
    """List the model ids a provider's OpenAI-compatible `/models` route serves."""
    base, secret_name, env_name = PROVIDER_ENDPOINTS[provider]
    api_key = os.environ.get(env_name, "").strip()
    if not api_key:
        raise RuntimeError(f"{env_name} is missing from {secret_name}")
    url = f"{base_url or base}/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"}, method="GET")
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    ids = sorted(str(m.get("id")) for m in (body.get("data") or []) if m.get("id"))
    summary = {"url": url, "count": len(ids), "models": ids}
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=image,
    cpu=8,
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("openrouter-secret"),
        modal.Secret.from_name("mistral-secret"),
        modal.Secret.from_name("nebius-secret"),
    ],
    timeout=3600,
)
def mine_shard(
    shard_idx: int = 0,
    n_shards: int = 4,
    provider: str = "openrouter",
    teacher_model: str = "",
    rollouts_path: str = "/mnt/halo/cfbench/rollouts_r5.jsonl",
    out_dir: str = "/mnt/halo/cfbench",
    tag: str = "hardband_r5",
    max_workers: int = 8,
    limit: int = 0,
    max_tokens: int = 0,
) -> dict[str, Any]:
    """Generate and full-depth-verify teacher solutions for one deterministic shard of the targets."""
    sys.path.insert(0, "/root")

    from datasets import load_dataset

    from cfbench import verifier

    if provider not in PROVIDER_ENDPOINTS:
        raise ValueError(f"unknown provider {provider!r}")
    _, secret_name, env_name = PROVIDER_ENDPOINTS[provider]
    model = teacher_model or DEFAULT_MODELS[provider]
    budget = max_tokens or DEFAULT_MAX_TOKENS[provider]
    api_key = os.environ.get(env_name, "").strip()
    if not api_key:
        raise RuntimeError(f"{env_name} is missing from {secret_name}")

    volume.reload()
    t_start = time.time()

    targets = [pid for i, pid in enumerate(_target_ids(Path(rollouts_path))) if i % n_shards == shard_idx]
    out_file = Path(out_dir) / f"teacher_{tag}.shard{shard_idx}.jsonl"

    done: set[str] = set()
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(str(json.loads(line).get("id") or ""))
    todo = [pid for pid in targets if pid not in done]
    if limit > 0:
        todo = todo[:limit]
    print(f"[shard {shard_idx}/{n_shards}] targets={len(targets)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return {"shard": shard_idx, "targets": len(targets), "new": 0, "resumed": True}

    wanted = set(todo)
    rows: list[dict[str, Any]] = []
    for row in load_dataset("open-r1/codeforces", "verifiable", split="train"):
        pid = str(row.get("id") or "")
        if pid in wanted:
            rows.append(dict(row))
            if len(rows) == len(wanted):
                break
    missing = wanted - {str(r.get("id")) for r in rows}
    if missing:
        print(f"[warn] {len(missing)} target ids absent from the train split", flush=True)

    prompts = [verifier.build_prompt(row) for row in rows]
    completions: list[str] = [""] * len(rows)
    api_errors = 0

    def _gen(idx: int) -> tuple[int, str, str | None]:
        comp, err = _call_teacher(
            provider=provider,
            api_key=api_key,
            model=model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + prompts[idx],
            max_tokens=budget,
            extra_body=PROVIDER_EXTRA_BODY.get(provider),
        )
        return idx, comp or "", err

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_gen, i) for i in range(len(rows))]
        for fut in as_completed(futures):
            idx, comp, err = fut.result()
            completions[idx] = comp
            if err:
                api_errors += 1
                print(f"[warn] teacher error idx={idx} id={rows[idx].get('id')}: {err}", flush=True)

    verified: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        comp = completions[idx].strip()
        entry: dict[str, Any] = {
            "id": row.get("id"),
            "rating": int(row.get("rating") or 0),
            "chars": len(comp),
            "has_fence": bool(FENCE_RE.search(comp)) if comp else False,
        }
        if not comp:
            entry["outcome"] = "no_completion"
            diagnostics.append(entry)
            continue
        tests = (row.get("official_tests") or [])[:FULL_GRADE_TESTS]
        if not tests:
            entry["outcome"] = "no_tests"
            diagnostics.append(entry)
            continue
        grade = verifier.grade_completion(
            comp,
            tests,
            time_limit=min(float(row.get("time_limit") or 2.0), 2.0),
            max_tests=FULL_GRADE_TESTS,
            stop_on_fail=False,
        )
        entry["passed"] = int(grade.get("passed") or 0)
        entry["n_tests"] = len(tests)
        if not grade.get("passed_all") or entry["passed"] != len(tests):
            entry["outcome"] = "failed_tests"
            diagnostics.append(entry)
            continue
        entry["outcome"] = "verified"
        diagnostics.append(entry)
        verified.append(
            {
                "id": row.get("id"),
                "rating": int(row.get("rating") or 0),
                "band": _band_of(int(row.get("rating") or 0)),
                "provider": provider,
                "teacher_model": model,
                "prompt": prompts[idx],
                "completion": comp,
                "n_tests_passed": int(grade.get("passed") or 0),
                "n_tests": len(tests),
            }
        )

    if verified:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("a", encoding="utf-8") as f:
            for item in verified:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    volume.commit()
    summary = {
        "shard": shard_idx,
        "n_shards": n_shards,
        "provider": provider,
        "teacher_model": model,
        "max_tokens": budget,
        "targets": len(targets),
        "attempted": len(rows),
        "verified_full_depth": len(verified),
        "pass_rate": round(len(verified) / len(rows), 4) if rows else 0.0,
        "api_errors": api_errors,
        "elapsed_s": round(time.time() - t_start, 1),
        "shard_path": str(out_file),
        "diagnostics": diagnostics,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(image=image, cpu=2, volumes={"/mnt/halo": volume}, timeout=900)
def merge_shards(
    n_shards: int = 4,
    out_dir: str = "/mnt/halo/cfbench",
    tag: str = "hardband_r5",
) -> dict[str, Any]:
    """Concatenate every shard file into the final teacher dataset and write its summary."""
    volume.reload()
    out = Path(out_dir)
    merged_path = out / f"teacher_{tag}.jsonl"

    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    shard_stats: list[dict[str, Any]] = []
    for idx in range(n_shards):
        path = out / f"teacher_{tag}.shard{idx}.jsonl"
        if not path.exists():
            shard_stats.append({"shard": idx, "exists": False, "rows": 0})
            continue
        count = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pid = str(row.get("id") or "")
            if pid in seen:
                continue
            seen.add(pid)
            rows.append(row)
            count += 1
        shard_stats.append({"shard": idx, "exists": True, "rows": count})

    # The editorial pass writes its own file, so fold it in here too: a re-merge must never drop the
    # rows that pass added.
    editorial_path = out / f"teacher_{tag}.editorial.jsonl"
    editorial_rows = 0
    if editorial_path.exists():
        for line in editorial_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pid = str(row.get("id") or "")
            if pid in seen:
                continue
            seen.add(pid)
            rows.append(row)
            editorial_rows += 1

    with merged_path.open("w", encoding="utf-8") as f:
        for row in sorted(rows, key=lambda r: str(r.get("id") or "")):
            row["band"] = str(row.get("band") or "") or _band_of(int(row.get("rating") or 0))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_band: dict[str, int] = {}
    for row in rows:
        band = str(row.get("band") or "unknown")
        by_band[band] = by_band.get(band, 0) + 1

    summary = {
        "merged_path": str(merged_path),
        "rows": len(rows),
        "by_band": by_band,
        "editorial_rows": editorial_rows,
        "shards": shard_stats,
    }
    (out / f"teacher_{tag}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    provider: str = "openrouter",
    teacher_model: str = "",
    n_shards: int = 4,
    rollouts_path: str = "/mnt/halo/cfbench/rollouts_r5.jsonl",
    out_dir: str = "/mnt/halo/cfbench",
    tag: str = "hardband_r5",
    max_workers: int = 8,
    limit: int = 0,
    max_tokens: int = 0,
    models_only: bool = False,
    base_url: str = "",
) -> None:
    if models_only:
        print(json.dumps(list_models.remote(provider=provider, base_url=base_url), indent=2))
        return
    stats = list(
        mine_shard.map(
            list(range(n_shards)),
            kwargs={
                "n_shards": n_shards,
                "provider": provider,
                "teacher_model": teacher_model,
                "rollouts_path": rollouts_path,
                "out_dir": out_dir,
                "tag": tag,
                "max_workers": max_workers,
                "limit": limit,
                "max_tokens": max_tokens,
            },
        )
    )
    print(json.dumps(stats, indent=2), flush=True)
    print(json.dumps(merge_shards.remote(n_shards=n_shards, out_dir=out_dir, tag=tag), indent=2))
