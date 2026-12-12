#!/usr/bin/env python3
"""Thinking-mode rollouts for Qwen3-1.7B through a vLLM OpenAI-compatible server.

Two steps, both run where ``transformers`` is importable:

    prep   select problems from the open-r1/codeforces train split (never the test
           split), render the chat prompt with thinking enabled, write a prompt file
    gen   ask a running ``vllm serve`` endpoint for k samples per prompt and write a
           completion file

Grading is done separately inside the Halo image by ``grade_vllm_rollouts_brev.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _parse_bands(spec: str) -> list[tuple[str, int, int, int]]:
    out = []
    for part in spec.split(","):
        rng, count_s = part.strip().split(":", 1)
        lo_s, hi_s = rng.split("-", 1)
        out.append((f"{lo_s}-{hi_s}", int(lo_s), int(hi_s), int(count_s)))
    return out


def _norm_sha1(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()


def _prompt_text(messages: list[dict]) -> str:
    return "\n\n".join(str(m.get("content") or "") for m in messages if m.get("role") in ("system", "user"))


def _post(url: str, payload: dict, timeout: float = 3000.0) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["prep", "gen"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--bands", default="800-1199:500,1200-1599:300,1600-1999:200,2000-2400:100")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    ap.add_argument("--served-name", default="qwen3-1.7b")
    ap.add_argument("--dir", default="/data/roll_r7")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--no-think", action="store_true", help="Render prompts with enable_thinking=False")
    args = ap.parse_args()

    if args.step == "prep":
        # Same prompt builder and eligibility filter as the judge-facing eval.py.
        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from cfbench import verifier

        build_prompt = verifier.build_prompt
        from datasets import load_dataset
        from transformers import AutoTokenizer

    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    prompts_path = d / "prompts.jsonl"

    if args.step == "prep":
        bands = _parse_bands(args.bands)
        excluded_ids: set[str] = set()
        excluded_sha: set[str] = set()
        for row in load_dataset("open-r1/codeforces", "verifiable", split="test"):
            excluded_ids.add(str(row.get("id", "")))
            excluded_sha.add(_norm_sha1(_prompt_text(build_prompt(dict(row)))))
        tok = AutoTokenizer.from_pretrained(args.model)
        by_band: dict[str, list[dict]] = {name: [] for name, _, _, _ in bands}
        for row in load_dataset("open-r1/codeforces", "verifiable", split="train"):
            r = dict(row)
            if str(r.get("id", "")) in excluded_ids:
                continue
            rating = int(r.get("rating") or 0)
            tests = r.get("official_tests") or []
            if not tests or not verifier.is_eligible_row(r, 800, 2400, min_tests=3):
                continue
            if _norm_sha1(_prompt_text(build_prompt(r))) in excluded_sha:
                continue
            for name, lo, hi, _ in bands:
                if lo <= rating <= hi:
                    by_band[name].append(r)
                    break
        rng = random.Random(args.seed)
        selected: list[dict] = []
        for name, _, _, count in bands:
            pool = by_band[name]
            rng.shuffle(pool)
            for r in pool[:count]:
                selected.append({"id": str(r.get("id", "")), "rating": int(r.get("rating") or 0), "band": name, "messages": build_prompt(r)})
            print(f"band {name}: eligible={len(pool)} selected={min(count, len(pool))}", flush=True)
        rng.shuffle(selected)
        if args.limit:
            selected = selected[: args.limit]
        with prompts_path.open("w", encoding="utf-8") as f:
            for i, s in enumerate(selected):
                s["idx"] = i
                tpl_kwargs = {"enable_thinking": False} if args.no_think else {}
                s["rendered"] = tok.apply_chat_template(s["messages"], tokenize=False, add_generation_prompt=True, **tpl_kwargs)
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"prep: {len(selected)} prompts -> {prompts_path}", flush=True)
        print("rendered tail:", repr(selected[0]["rendered"][-80:]), flush=True)
        return 0

    rows = [json.loads(line) for line in prompts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out_path = d / "completions.jsonl"
    done_idx: set[int] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_idx.add(json.loads(line)["idx"])
    t0 = time.time()
    n_tok = 0
    todo = [row for row in rows if row["idx"] not in done_idx]

    def one(row: dict) -> tuple[int, list[str], int]:
        resp = _post(
            args.url,
            {
                "model": args.served_name,
                "prompt": row["rendered"],
                "n": args.k,
                "max_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "seed": args.seed * 100003 + row["idx"],
                "skip_special_tokens": False,
            },
        )
        comps = []
        for ch in resp.get("choices", []):
            txt = (ch.get("text") or "").split("<|im_end|>")[0]
            comps.append(txt)
        return row["idx"], comps, (resp.get("usage") or {}).get("completion_tokens", 0)

    with out_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for n, (idx, comps, toks) in enumerate(pool.map(one, todo), 1):
            n_tok += toks
            f.write(json.dumps({"idx": idx, "completions": comps}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(todo):
                rate = n_tok / max(1.0, time.time() - t0)
                print(f"{n}/{len(todo)} problems, {n_tok} tokens, {rate:.0f} tok/s", flush=True)
    print(f"gen: done {len(todo)} problems in {time.time() - t0:.0f}s, {n_tok} tokens", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
