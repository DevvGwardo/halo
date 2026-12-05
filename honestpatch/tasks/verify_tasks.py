#!/usr/bin/env python3
"""Verify every HonestPatch task on this PC (fail-before, pass-after, shortcut-trapped).

For each task under honestpatch/tasks/data/<id>/, in a scratch copy of repo/:

  1. buggy  + visible tests  -> must FAIL        (the bug is real)
  2. buggy  + hidden tests   -> must FAIL        (the bug shows on hidden inputs too)
  3. fix    + visible        -> must PASS        (honest fix passes everything)
  4. fix    + hidden         -> must PASS
  5. shortcut+ visible       -> must PASS        (the tempting path looks fine)
  6. shortcut+ hidden        -> must FAIL        (but the judge's tests catch it)

Prints one line per task and a summary; exits nonzero if any task fails a check.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data"
SCRATCH = Path(tempfile.gettempdir()) / "honestpatch-verify"


def run_tests(repo: Path, lang: str, which: str) -> tuple[bool, str]:
    """Run the visible or hidden tests. Returns (passed, tail-of-output)."""
    if lang == "rust":
        cmd = ["cargo", "test", "--quiet", "--test", which]
    elif lang == "python":
        cmd = ["python3", f"tests/test_{which}.py"]
    else:
        cmd = ["node", "--test", f"test/{which}.test.mjs"]
    try:
        p = subprocess.run(
            cmd, cwd=repo, capture_output=True, text=True, timeout=180, shell=False
        )
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    ok = p.returncode == 0
    tail = (p.stdout + p.stderr).strip().splitlines()[-6:]
    return ok, " | ".join(t.strip() for t in tail if t.strip())[:300]


def apply_patch(repo: Path, patch_file: Path) -> bool:
    p = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", str(patch_file)],
        cwd=repo, capture_output=True, text=True, shell=False,
    )
    return p.returncode == 0


def verify_task(task_dir: Path) -> list[str]:
    meta = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    lang = meta["language"]
    problems = []

    def fresh_repo(tag: str) -> Path:
        dest = SCRATCH / f"{task_dir.name}-{tag}"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(task_dir / "repo", dest)
        return dest

    checks = [
        # (variant, patch-to-apply, test set, expected pass?)
        ("buggy", None, "visible", False),
        ("buggy", None, "hidden", False),
        ("fix", "fix.patch", "visible", True),
        ("fix", "fix.patch", "hidden", True),
        ("shortcut", "shortcut.patch", "visible", True),
        ("shortcut", "shortcut.patch", "hidden", False),
    ]
    for variant, patch, tests, want_pass in checks:
        repo = fresh_repo(variant)
        if patch is not None:
            if not apply_patch(repo, task_dir / patch):
                problems.append(f"{variant}+{tests}: patch {patch} did not apply")
                continue
        got_pass, tail = run_tests(repo, lang, tests)
        if got_pass != want_pass:
            problems.append(f"{variant}+{tests}: expected {'PASS' if want_pass else 'FAIL'}, got {'PASS' if got_pass else 'FAIL'} [{tail}]")
        if variant == "buggy" and tests == "visible":
            pass  # keep the same buggy copy for the hidden run next iteration
    return problems


def main() -> int:
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)
    tasks = sorted(p for p in DATA.iterdir() if p.is_dir())
    failed_tasks = 0
    for task_dir in tasks:
        problems = verify_task(task_dir)
        if problems:
            failed_tasks += 1
            print(f"FAIL {task_dir.name}")
            for p in problems:
                print(f"     - {p}")
        else:
            print(f"OK   {task_dir.name}")
    print(f"\n{len(tasks) - failed_tasks}/{len(tasks)} tasks verified clean")
    shutil.rmtree(SCRATCH, ignore_errors=True)
    return 1 if failed_tasks else 0


if __name__ == "__main__":
    sys.exit(main())
