#!/usr/bin/env python3
"""Pure-Python stdlib verifier for open-r1/codeforces stdio problems."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PY_FENCE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANY_FENCE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", re.DOTALL)


def extract_python(completion: str) -> str | None:
    """Extract the last Python fenced code block from a completion."""
    if not completion:
        return None
    matches = PY_FENCE.findall(completion)
    if matches:
        code = matches[-1].strip()
        return code if code else None
    matches = ANY_FENCE.findall(completion)
    if matches:
        code = matches[-1].strip()
        return code if code else None
    return None


def build_prompt(row: dict[str, Any]) -> list[dict[str, str]]:
    """Build a concise user prompt for a Codeforces stdio problem."""
    title = (row.get("title") or row.get("id") or "Problem").strip()
    desc = (row.get("description") or "").strip()
    inp_fmt = (row.get("input_format") or "").strip()
    out_fmt = (row.get("output_format") or "").strip()
    note = (row.get("note") or "").strip()
    time_limit = row.get("time_limit") or 2.0
    mem_limit = row.get("memory_limit") or 256

    examples = row.get("examples") or []
    ex_blocks = []
    for idx, ex in enumerate(examples[:4], 1):
        ei = (ex.get("input") or "").rstrip("\n")
        eo = (ex.get("output") or "").rstrip("\n")
        ex_blocks.append(f"Example {idx} Input:\n```\n{ei}\n```\nExample {idx} Output:\n```\n{eo}\n```")

    parts = [
        "Solve the following competitive programming problem in Python 3.",
        "Read input from standard input (stdin) and write output to standard output (stdout).",
        "Your solution must be self-contained, use only the Python 3 standard library, and pass within the time and memory limits.",
        "Output ONLY one ```python fenced code block containing your complete solution.",
        "",
        f"# {title}",
        f"Time limit: {time_limit} s | Memory limit: {mem_limit} MB",
        "",
        desc,
    ]
    if inp_fmt:
        parts += ["", "## Input", inp_fmt]
    if out_fmt:
        parts += ["", "## Output", out_fmt]
    if ex_blocks:
        parts += ["", "## Examples", "\n\n".join(ex_blocks)]
    if note:
        parts += ["", "## Note", note]

    return [{"role": "user", "content": "\n".join(parts)}]


def _preexec_limits(mem_bytes: int) -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))


def _run_one_test(
    script_path: str,
    test_input: str,
    expected_output: str,
    timeout_s: float,
    mem_bytes: int,
) -> tuple[bool, str]:
    kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "posix":
        kwargs["start_new_session"] = True
        kwargs["preexec_fn"] = lambda: _preexec_limits(mem_bytes)

    proc = subprocess.Popen([sys.executable, "-I", script_path], **kwargs)
    try:
        stdout, stderr = proc.communicate(input=test_input, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                proc.kill()
        else:
            proc.kill()
        proc.communicate()
        return False, "timeout"

    if proc.returncode != 0:
        return False, f"runtime_error:{proc.returncode}"

    if stdout.split() == expected_output.split():
        return True, "ok"
    return False, "wrong_answer"


def grade_completion(
    completion: str,
    tests: list[dict[str, str]],
    time_limit: float = 2.0,
    max_tests: int | None = None,
    stop_on_fail: bool = False,
    mem_mb: int = 1024,
) -> dict[str, Any]:
    """Grade a model completion against Codeforces stdio test cases."""
    code = extract_python(completion)
    if not code:
        return {
            "passed_all": False,
            "passed": 0,
            "total": len(tests[:max_tests]) if max_tests else len(tests),
            "valid_syntax": False,
            "reward": 0.0,
            "status": "no_code",
        }

    try:
        compile(code, "<candidate>", "exec")
    except SyntaxError:
        return {
            "passed_all": False,
            "passed": 0,
            "total": len(tests[:max_tests]) if max_tests else len(tests),
            "valid_syntax": False,
            "reward": 0.0,
            "status": "syntax_error",
        }

    run_tests = tests[:max_tests] if max_tests else tests
    if not run_tests:
        return {
            "passed_all": False,
            "passed": 0,
            "total": 0,
            "valid_syntax": True,
            "reward": 0.0,
            "status": "no_tests",
        }

    timeout_s = min(max(float(time_limit or 2.0) * 1.5, 1.5), 4.0)
    mem_bytes = mem_mb * 1024 * 1024

    passed = 0
    first_err = "ok"
    with tempfile.TemporaryDirectory(prefix="cfbench_") as td:
        script_path = str(Path(td) / "sol.py")
        Path(script_path).write_text(code, encoding="utf-8")
        for tc in run_tests:
            ok, err = _run_one_test(
                script_path,
                tc.get("input") or "",
                tc.get("output") or "",
                timeout_s=timeout_s,
                mem_bytes=mem_bytes,
            )
            if ok:
                passed += 1
            else:
                if first_err == "ok":
                    first_err = err
                if stop_on_fail:
                    break

    total = len(run_tests)
    passed_all = passed == total
    if passed_all:
        reward = 1.0
    elif passed > 0:
        reward = round(0.1 + 0.65 * (passed / total), 4)
    else:
        reward = 0.05 if first_err == "wrong_answer" else 0.0

    return {
        "passed_all": passed_all,
        "passed": passed,
        "total": total,
        "valid_syntax": True,
        "reward": reward,
        "status": "passed" if passed_all else first_err,
    }


def is_eligible_row(row: dict[str, Any], min_rating: int, max_rating: int, min_tests: int = 3) -> bool:
    """Filter open-r1/codeforces verifiable rows to clean stdio Python-gradable problems."""
    if row.get("input_mode") != "stdio":
        return False
    if row.get("generated_checker"):
        return False
    rating = row.get("rating")
    if rating is None:
        return False
    try:
        r = int(rating)
    except (TypeError, ValueError):
        return False
    if not (min_rating <= r <= max_rating):
        return False
    tests = row.get("official_tests") or []
    if len(tests) < min_tests:
        return False
    # Exclude interactive or gigantic-IO problems (>500KB per test input/output)
    desc = (row.get("description") or "").lower()
    if "interactive problem" in desc or "this is an interactive" in desc:
        return False
    for tc in tests[:10]:
        if len(tc.get("input") or "") > 500_000 or len(tc.get("output") or "") > 500_000:
            return False
    return True
