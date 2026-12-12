#!/usr/bin/env python3
"""Grade thinking-mode vLLM completions and write a rollout file in the gen_rollouts_brev format.

Input: ``<dir>/prompts.jsonl`` (from rollouts_vllm_think.py --step prep) and
``<dir>/completions.jsonl`` (from --step gen). Output rows carry the problem's prompt
messages, the k completions, their verifier grades and ``n_pass``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfbench import verifier


def _grade(job):
    idx, s_idx, comp, tests, tl, max_tests = job
    return idx, s_idx, verifier.grade_completion(comp, tests, time_limit=tl, max_tests=max_tests, stop_on_fail=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/data/roll_r7")
    ap.add_argument("--max-tests", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from datasets import load_dataset

    d = Path(args.dir)
    prompts = {json.loads(l)["idx"]: json.loads(l) for l in (d / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    comps = {}
    for l in (d / "completions.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            o = json.loads(l)
            comps[o["idx"]] = o["completions"]
    tests_by_id: dict[str, Any] = {}
    tl_by_id: dict[str, float] = {}
    for split in ("train", "test"):
        for row in load_dataset("open-r1/codeforces", "verifiable", split=split):
            tests_by_id[str(row.get("id", ""))] = row.get("official_tests") or []
            tl_by_id[str(row.get("id", ""))] = float(row.get("time_limit") or 2.0)

    jobs = []
    for idx, comp_list in comps.items():
        tests = tests_by_id.get(prompts[idx]["id"]) or []
        for s_idx, comp in enumerate(comp_list):
            jobs.append((idx, s_idx, comp, tests, tl_by_id.get(prompts[idx]["id"], 2.0), args.max_tests))

    grades: dict[int, list[dict[str, Any]]] = {idx: [{} for _ in c] for idx, c in comps.items()}

    t0 = time.time()
    # The verifier is Python-bound, so threads give no speed-up: use processes.
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(processes=args.workers) as pool:
        for n, (idx, s_idx, res) in enumerate(pool.imap(_grade, jobs, chunksize=16), 1):
            grades[idx][s_idx] = res
            if n % 2000 == 0:
                print(f"graded {n}/{len(jobs)} in {time.time() - t0:.0f}s", flush=True)

    out_path = Path(args.out or (d / "rollouts.jsonl"))
    n_pass_total = 0
    n_close = 0
    n_comp = 0
    with out_path.open("w", encoding="utf-8") as f:
        for idx in sorted(comps):
            p = prompts[idx]
            gs = grades[idx]
            n_pass = sum(1 for g in gs if g.get("passed_all"))
            n_pass_total += n_pass
            n_comp += len(gs)
            n_close += sum(1 for c in comps[idx] if "</think>" in c)
            rec = {
                "id": p["id"],
                "rating": p["rating"],
                "band": p["band"],
                "prompt": p["messages"],
                "completions": comps[idx],
                "grades": gs,
                "n_pass": n_pass,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    by_band: dict[str, list[int]] = {}
    for idx in sorted(comps):
        p = prompts[idx]
        b = by_band.setdefault(p["band"], [0, 0])
        b[0] += 1
        b[1] += 1 if grades[idx] and any(g.get("passed_all") for g in grades[idx]) else 0
    summary = {
        "problems": len(comps),
        "completions": n_comp,
        "passing_completions": n_pass_total,
        "completion_pass_rate": round(n_pass_total / max(1, n_comp), 4),
        "problems_with_pass": sum(1 for idx in comps if any(g.get("passed_all") for g in grades[idx])),
        "closed_think_rate": round(n_close / max(1, n_comp), 4),
        "by_band_problems_with_pass": {k: f"{v[1]}/{v[0]}" for k, v in by_band.items()},
        "grade_s": round(time.time() - t0),
    }
    (d / "rollout_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
