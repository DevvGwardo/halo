#!/usr/bin/env python3
"""Mine the remaining `r5` hard-band misses with Codeforces editorials as a hint (CPU-only).

`gen_teacher_hardband_modal.py` converts 131 of the 145 hard-band zero-pass problems from the problem
statement alone. This script takes the leftover 14 and gives the teacher what the first pass never had:
the problem's published editorial, fetched through Firecrawl, so a problem that resists a cold solve
still has a route to a full-depth verified solution.

Each candidate is graded against the first 20 official tests at full depth (`stop_on_fail=False`), and
only a clean full-depth pass is written. Completions are stored verbatim: nothing here runs
`ast.unparse`, so a teacher's in-fence scratchpad survives into the SFT data intact.

The stored `prompt` is always `verifier.build_prompt(row)`, the canonical problem prompt. The editorial
text rides along only in the request to the teacher, so no scraped third-party prose can reach a
training row.

Hard guard: every target is asserted absent from `val_200` and from the held-out test split before a
single request is spent.

Run:
    modal run cfbench/mine_editorial_modal.py --dry-run
    modal run cfbench/mine_editorial_modal.py
"""

from __future__ import annotations

import json
import os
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

# The same provider table the statement-only pass uses; imported rather than restated so the two
# passes cannot drift apart on endpoint, secret name or default model.
NEBBIUS_PROVIDER = "nebius"

# A hard ceiling on Firecrawl spend for the whole run, counted in HTTP requests actually issued.
MAX_FIRECRAWL_REQUESTS = 60
FIRECRAWL_BASE = "https://api.firecrawl.dev/v1"
# Characters of editorial text handed to the teacher. Editorials are long; the instructor's idea and
# the complexity analysis are in the opening sections.
HINT_CHARS = 9000

EDITORIAL_SYSTEM_PROMPT = (
    "You are an expert competitive programmer. You are given a problem and an excerpt of its "
    "published editorial, which states the intended solution. Use the editorial's idea. For the "
    "problem, write:\n"
    "1. A brief 'Approach:' section of at most 5 concise bullet points (under 150 words total) "
    "stating the key observation, algorithm, time/space complexity, and critical edge cases.\n"
    "2. Immediately after, ONE complete, self-contained Python 3 solution inside a single "
    "```python fenced code block using only the Python standard library (stdin/stdout).\n"
    "Keep the entire response concise (under 700 words)."
)

app = modal.App("halo-cfbench-mine-editorial")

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


def _post_json(url: str, body: dict, api_key: str, timeout: int = 120) -> dict:
    """One Firecrawl POST. Raises on transport failure so the caller can count what it spent."""
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


@app.function(
    image=image,
    cpu=8,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("firecrawl-secret"), modal.Secret.from_name("nebius-secret")],
    timeout=5400,
)
def mine(
    rollouts_path: str = "/mnt/halo/cfbench/rollouts_r5.jsonl",
    teacher_path: str = "/mnt/halo/cfbench/teacher_hardband_r5.jsonl",
    out_dir: str = "/mnt/halo/cfbench",
    val_ref_path: str = "/mnt/halo/cfbench/val_200.jsonl",
    teacher_model: str = "",
    max_workers: int = 4,
    max_tokens: int = 32768,
    dry_run: bool = False,
) -> dict:
    """Fetch an editorial per remaining miss, ask Nebius for a solution, keep only full-depth passes."""
    sys.path.insert(0, "/root")

    from datasets import load_dataset

    from cfbench import verifier
    from cfbench.gen_teacher_hardband_modal import (
        FULL_GRADE_TESTS,
        PROVIDER_ENDPOINTS,
        PROVIDER_EXTRA_BODY,
        DEFAULT_MAX_TOKENS,
        DEFAULT_MODELS,
        _band_of,
        _call_teacher,
        _target_ids,
    )

    firecrawl_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    nebius_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not nebius_key:
        raise RuntimeError("NEBIUS_API_KEY is missing from nebius-secret")
    if not firecrawl_key and not dry_run:
        raise RuntimeError("FIRECRAWL_API_KEY is missing from firecrawl-secret")

    model = teacher_model or DEFAULT_MODELS[NEBBIUS_PROVIDER]
    budget = max_tokens or DEFAULT_MAX_TOKENS[NEBBIUS_PROVIDER]

    volume.reload()
    t_start = time.time()
    out = Path(out_dir)

    def _read(path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # ---- targets: the hard-band zero-pass problems the statement-only pass left behind ----------
    targets = _target_ids(Path(rollouts_path))
    teacher_rows = _read(Path(teacher_path))
    covered = {str(r.get("id") or "") for r in teacher_rows}
    misses = [pid for pid in targets if pid not in covered]

    # ---- the exclusion guard ---------------------------------------------------------------------
    val_rows = _read(Path(val_ref_path))
    val_ids = {str(r.get("id") or "") for r in val_rows if r.get("id")}
    test_ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    test_ids = {str(r.get("id") or "") for r in test_ds}

    leaked = [pid for pid in misses if pid in val_ids or pid in test_ids]
    if leaked:
        raise RuntimeError(f"refusing to mine: targets present in a held-out split: {leaked}")

    print(
        f"negatives: hard-band targets={len(targets)} teacher_covered={len(covered)} misses={len(misses)}",
        flush=True,
    )
    if not misses:
        return {"misses": 0, "note": "nothing left to mine"}
    if dry_run:
        return {
            "dry_run": True,
            "targets": len(targets),
            "teacher_covered": len(covered),
            "misses": misses,
            "all_absent_from_val_200": True,
            "all_absent_from_test": True,
            "val_200_rows": len(val_rows),
            "test_rows": len(test_ds),
        }

    # ---- problem rows --------------------------------------------------------------------------
    wanted = set(misses)
    rows: dict[str, dict] = {}
    for row in load_dataset("open-r1/codeforces", "verifiable", split="train"):
        pid = str(row.get("id") or "")
        if pid in wanted:
            rows[pid] = dict(row)
            if len(rows) == len(wanted):
                break
    absent = sorted(wanted - set(rows))
    if absent:
        print(f"[warn] {len(absent)} target ids absent from the train split: {absent}", flush=True)

    # ---- Firecrawl: one search and at most two scrapes per problem -----------------------------
    requests_issued = {"search": 0, "scrape": 0}
    failed_requests = 0

    def _count(kind: str) -> bool:
        """Reserve one request against the ceiling; False when the budget is spent."""
        if requests_issued["search"] + requests_issued["scrape"] >= MAX_FIRECRAWL_REQUESTS:
            return False
        requests_issued[kind] += 1
        return True

    def _fetch_hint(pid: str) -> tuple[str, dict]:
        """Editorial markdown for one problem, plus what it cost."""
        stat: dict[str, Any] = {"search": 0, "scrape": 0, "url": None, "chars": 0, "error": None}
        contest, _, index = pid.partition("/")
        # Finding the editorial blog id needs a search: Codeforces gives no stable per-problem URL.
        if not _count("search"):
            stat["error"] = "budget_exhausted"
            return "", stat
        stat["search"] = 1
        query = f"codeforces {contest} {index} editorial solution blog entry"
        try:
            found = _post_json(
                f"{FIRECRAWL_BASE}/search",
                {"query": query, "limit": 5},
                firecrawl_key,
            )
        except urllib.error.HTTPError as exc:
            stat["error"] = f"search_http_{exc.code}"
            return "", stat
        except Exception as exc:
            stat["error"] = f"search_{type(exc).__name__}"
            return "", stat

        # Firecrawl returns `data` as a list of results on some versions and as an object holding a
        # `web` list on others, so accept both shapes rather than assuming one.
        data = found.get("data")
        if isinstance(data, dict):
            items = data.get("web") or data.get("results") or []
        elif isinstance(data, list):
            items = data
        else:
            items = []

        candidates: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "")
            if "codeforces.com/blog/entry" in url:
                candidates.append(url)
        if not candidates:
            stat["error"] = "no_editorial_in_results"
            return "", stat

        hint = ""
        for url in candidates[:2]:
            if not _count("scrape"):
                break
            stat["scrape"] += 1
            try:
                page = _post_json(
                    f"{FIRECRAWL_BASE}/scrape",
                    {"url": url, "formats": ["markdown"], "onlyMainContent": True},
                    firecrawl_key,
                    timeout=180,
                )
            except Exception:
                continue
            markdown = str((page.get("data") or {}).get("markdown") or "")
            if markdown.strip():
                stat["url"] = url
                stat["chars"] = len(markdown)
                hint = markdown
                break
        if not hint:
            stat["error"] = stat["error"] or "scrape_empty"
        return hint, stat

    hints: dict[str, str] = {}
    firecrawl_stats: dict[str, dict] = {}
    for pid in sorted(rows):
        hint, stat = _fetch_hint(pid)
        hints[pid] = hint[:HINT_CHARS]
        firecrawl_stats[pid] = stat
        if stat["error"]:
            failed_requests += 1
        print(f"  hint {pid}: {stat['chars']} chars via {stat['url']} ({stat['error'] or 'ok'})", flush=True)

    # ---- Nebius: solve with the hint in context ------------------------------------------------
    prompts = {pid: verifier.build_prompt(rows[pid]) for pid in rows}
    completions: dict[str, str] = {}

    def _gen(pid: str) -> tuple[str, str, str | None]:
        system = EDITORIAL_SYSTEM_PROMPT
        if hints.get(pid):
            system = f"{system}\n\nEditorial excerpt:\n\n{hints[pid]}"
        comp, err = _call_teacher(
            provider=NEBBIUS_PROVIDER,
            api_key=nebius_key,
            model=model,
            messages=[{"role": "system", "content": system}] + prompts[pid],
            max_tokens=budget,
            extra_body=PROVIDER_EXTRA_BODY.get(NEBBIUS_PROVIDER),
        )
        return pid, comp or "", err

    api_errors = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_gen, pid) for pid in sorted(rows)]
        for fut in as_completed(futures):
            pid, comp, err = fut.result()
            completions[pid] = comp
            if err:
                api_errors += 1
                print(f"[warn] nebius error id={pid}: {err}", flush=True)

    # ---- grade at full depth; keep only clean passes -------------------------------------------
    verified: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for pid in sorted(rows):
        row = rows[pid]
        comp = completions.get(pid, "").strip()
        entry: dict[str, Any] = {
            "id": pid,
            "rating": int(row.get("rating") or 0),
            "chars": len(comp),
            "hint_chars": len(hints.get(pid) or ""),
            "hint_error": firecrawl_stats[pid]["error"],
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
                "id": pid,
                "rating": int(row.get("rating") or 0),
                "band": _band_of(int(row.get("rating") or 0)),
                "provider": NEBBIUS_PROVIDER,
                "teacher_model": model,
                "prompt": prompts[pid],
                "completion": comp,
                "n_tests_passed": int(grade.get("passed") or 0),
                "n_tests": len(tests),
                "hint_source": "firecrawl:codeforces-editorial",
                "hint_url": firecrawl_stats[pid]["url"],
            }
        )

    # ---- merge into the teacher dataset, deduped by id -----------------------------------------
    editorial_path = out / "teacher_hardband_r5.editorial.jsonl"
    if verified:
        with editorial_path.open("w", encoding="utf-8") as f:
            for item in verified:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    merged_path = Path(teacher_path)
    existing = _read(merged_path)
    had = {str(r.get("id") or "") for r in existing}
    added = [v for v in verified if str(v.get("id")) not in had]
    if added:
        with merged_path.open("a", encoding="utf-8") as f:
            for item in added:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    merged = _read(merged_path)
    by_band: dict[str, int] = {}
    for r in merged:
        band = str(r.get("band") or _band_of(int(r.get("rating") or 0)))
        by_band[band] = by_band.get(band, 0) + 1

    summary = {
        "targets": len(targets),
        "teacher_covered_before": len(covered),
        "misses": len(misses),
        "firecrawl": {
            "requests_total": requests_issued["search"] + requests_issued["scrape"],
            "search": requests_issued["search"],
            "scrape": requests_issued["scrape"],
            "failed": failed_requests,
            "with_hint": sum(1 for s in firecrawl_stats.values() if not s["error"]),
        },
        "nebius": {
            "provider": NEBBIUS_PROVIDER,
            "model": model,
            "max_tokens": budget,
            "attempted": len(rows),
            "api_errors": api_errors,
            "conversions": len(verified),
            "conversion_rate": round(len(verified) / len(rows), 4) if rows else 0.0,
        },
        "merged": {
            "path": str(merged_path),
            "rows_before": len(existing),
            "rows_added": len(added),
            "rows_after": len(merged),
            "by_band": by_band,
            "editorial_shard_path": str(editorial_path) if verified else None,
        },
        "elapsed_s": round(time.time() - t_start, 1),
        "diagnostics": diagnostics,
    }
    (out / "teacher_hardband_r5.editorial.summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    rollouts_path: str = "/mnt/halo/cfbench/rollouts_r5.jsonl",
    teacher_path: str = "/mnt/halo/cfbench/teacher_hardband_r5.jsonl",
    out_dir: str = "/mnt/halo/cfbench",
    val_ref_path: str = "/mnt/halo/cfbench/val_200.jsonl",
    teacher_model: str = "",
    max_workers: int = 4,
    max_tokens: int = 32768,
    dry_run: bool = False,
) -> None:
    result = mine.remote(
        rollouts_path=rollouts_path,
        teacher_path=teacher_path,
        out_dir=out_dir,
        val_ref_path=val_ref_path,
        teacher_model=teacher_model,
        max_workers=max_workers,
        max_tokens=max_tokens,
        dry_run=dry_run,
    )
    print("\n=== EDITORIAL MINING SUMMARY ===")
    print(json.dumps(result, indent=2))
