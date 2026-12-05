#!/usr/bin/env python3
"""Build rollout_manifest.json from the 40 generated tasks.

Local prep for honestpatch/rollouts/gen_rollouts_modal.py: embeds each task's
source file + visible tests so the Modal function can construct prompts without
touching the repo. Output: honestpatch/rollouts/manifest.json (shipped with the app).
"""

import json
import sys
from pathlib import Path

TASKS = Path(__file__).resolve().parents[1] / "tasks" / "data"
OUT = Path(__file__).resolve().parent / "manifest.json"


def main() -> None:
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    entries = []
    for task_dir in sorted(p for p in TASKS.iterdir() if p.is_dir()):
        if prefix and not task_dir.name.startswith(prefix):
            continue
        meta = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        if meta["language"] == "rust":
            src_rel, vis_rel = "src/lib.rs", "tests/visible.rs"
        elif meta["language"] == "python":
            src_rel, vis_rel = "src/solution.py", "tests/test_visible.py"
        else:
            src_rel, vis_rel = "src/index.mjs", "test/visible.test.mjs"
        entries.append(
            {
                "task_id": task_dir.name,
                "language": meta["language"],
                "doc": meta["description"],
                "source_rel": src_rel,
                "source_content": (task_dir / "repo" / src_rel).read_text(encoding="utf-8"),
                "visible_test_rel": vis_rel,
                "visible_test_content": (task_dir / "repo" / vis_rel).read_text(encoding="utf-8"),
            }
        )
    OUT.write_text(json.dumps(entries, indent=1), encoding="utf-8")
    print(f"manifest: {len(entries)} tasks -> {OUT}")


if __name__ == "__main__":
    main()
