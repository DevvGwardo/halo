#!/usr/bin/env python3
"""Summarise why a policy fails: status histogram by rating band from a rollout file.

Pure stdlib, so it runs on the host. Reads ``<dir>/rollouts.jsonl`` written by
grade_vllm_think.py. With ``--dump DIR`` it also writes the failing completions of one
band to DIR for reading.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
from pathlib import Path

FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/data/roll_diag")
    ap.add_argument("--dump", default="")
    ap.add_argument("--dump-band", default="800-1199")
    ap.add_argument("--dump-status", default="wrong_answer")
    args = ap.parse_args()

    d = Path(args.dir)
    rows = [json.loads(l) for l in (d / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    status_by_band: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    partial: dict[str, list[float]] = collections.defaultdict(list)
    length_by_status: dict[str, list[int]] = collections.defaultdict(list)
    passed_tests_wrong: dict[str, list[int]] = collections.defaultdict(list)
    for r in rows:
        band = r["band"]
        for comp, g in zip(r["completions"], r["grades"]):
            st = g.get("status") or "?"
            status_by_band[band][st] += 1
            length_by_status[st].append(len(comp))
            tot = int(g.get("total") or 0)
            ps = int(g.get("passed") or 0)
            if tot and not g.get("passed_all"):
                partial[band].append(ps / tot)
                passed_tests_wrong[st].append(ps)
    for band in sorted(status_by_band):
        c = status_by_band[band]
        n = sum(c.values())
        probs = sum(1 for r in rows if r["band"] == band and r["n_pass"] > 0)
        tot_p = sum(1 for r in rows if r["band"] == band)
        line = " | ".join(f"{k}={v} ({100 * v / n:.1f}%)" for k, v in c.most_common())
        part = partial[band]
        part_s = f"mean tests passed when failing: {statistics.mean(part):.2f} (n={len(part)})" if part else ""
        print(f"[{band}] problems with >=1 pass: {probs}/{tot_p} | completions: {line} | {part_s}")
    print("--- completion chars by status (median, n)")
    for st, ls in sorted(length_by_status.items()):
        print(f"  {st}: median={int(statistics.median(ls))} n={len(ls)} max={max(ls)}")
    for st, ps in sorted(passed_tests_wrong.items()):
        c = collections.Counter(ps)
        print(f"--- tests passed on failing completions with status {st}: {sorted(c.items())[:8]}")
    if args.dump:
        out = Path(args.dump)
        out.mkdir(parents=True, exist_ok=True)
        k = 0
        for r in rows:
            if r["band"] != args.dump_band:
                continue
            if r["n_pass"] > 0:
                continue
            for comp, g in zip(r["completions"], r["grades"]):
                if (g.get("status") or "") != args.dump_status:
                    continue
                code = FENCE_RE.search(comp)
                k += 1
                rec = {
                    "id": r["id"],
                    "rating": r["rating"],
                    "passed": g.get("passed"),
                    "total": g.get("total"),
                    "error": str(g.get("error") or g.get("detail") or "")[:300],
                    "problem": "\n\n".join(m["content"] for m in r["prompt"] if m["role"] == "user")[:1800],
                    "code": code.group(1) if code else comp[-1500:],
                }
                (out / f"{k:03d}_{r['id']}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"dumped {k} completions to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
