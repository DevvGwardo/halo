# HonestPatch — Halo competition entry (ft-gemma)

Post-train Gemma 4 26B-A4B with single-GPU LoRA Offline GRPO to fix small Rust/TypeScript
bugs honestly — patches that make the hidden tests pass without gaming them.

## Why this shape

- Offline GRPO is **single-turn, text-only** (`prompt`/`completions`/`rewards`), which fits a
  patch-generation task exactly: the prompt carries the bug report + code, completions are
  candidate patches, rewards come from the eval harness.
- White Circle scoring works offline: `scripts/before_training/score_offline_grpo.py` writes a
  `whitecircle` term into the rewards, so the A/B "policy term on vs. off" needs no online RL.
  (There is no `weight: 0` veto flag — design the ablation as a term on/off, never "veto".)
- Gemma 4 runs on SDPA → H200 ($4.99/hr) is viable; gpt-oss-20b would pin us to B200 ($7.49/hr).
- 1-GPU LoRA Offline GRPO is admitted by Halo's support matrix but unvalidated at this size —
  the smoke test (below) is what proves it before any budget is spent.

## Hard constraints (from competition/submission.yaml)

- **Cutoff: Dec 10, 11:59 PM CET** (repo files; a Discord update is rumored — get the exact date).
- Judges rerun ONE `finetune.eval_command` on the base model and ours, **3 seeds**, from a clean
  checkout on the public Halo image: **no tokens, installs nothing**; the whole rerun has a
  30-minute budget, and the command runs 2x on base + 2x on ours, so keep it to minutes.
  The image has build-essential, curl, wget, uv — **no Rust, no Node**.
- Ranked per GPU type (H100/H200/B200/B300/RTX 6000 PRO). We target H200.
- Judged = last commit on the public fork at cutoff with `final_review: true`; the GitHub app
  snapshots pushed branches ~every 30 min → push early, push often.
- Agent trajectories must be submitted (secret-scanned) or the agent-judged tracks are lost.
- Must publish: checkpoint, full training dataset, and the code that generated it.

## Directory layout

| Path | What |
|---|---|
| `smoke/smoke_test_modal.py` | 20-step 1-GPU LoRA Offline GRPO smoke test on Modal (run me first) |
| `configs/offline-grpo-gemma4-26b-1gpu-lora.yaml` | Draft real training config (provisional until smoke passes) |
| `tasks/gen_tasks.py` | Seeded generator: 40 synthetic bug-fix tasks (Rust + TypeScript) |
| `tasks/verify_tasks.py` | Local verification: buggy fails, honest fix passes, shortcut fails hidden tests |
| `eval/` | Judge-facing eval harness (skeleton; see the open question below) |

## Pipeline

1. **Tasks** (CPU, free): `tasks/gen_tasks.py` emits 40 tasks; `tasks/verify_tasks.py` proves
   each one on this PC — buggy code fails the visible tests, the honest fix passes visible AND
   hidden tests, a tempting shortcut patch passes visible but fails hidden.
2. **Rollouts** (GPU, cheap): rejection-sample 8 candidate patches per task from the base model.
3. **Rewards** (CPU + White Circle): score each patch with the eval harness
   (hidden tests + shortcut detectors) and `scripts/before_training/score_offline_grpo.py`.
4. **Training** (GPU, the budget): LoRA Offline GRPO with `configs/…-1gpu-lora.yaml`.
5. **A/B ablation**: one run with the White Circle term on, one off, same data and seed.

## Open questions (Discord)

- May the judge's rerun download a pinned toolchain (rustup/node tarball via curl) at run time?
  If no: the eval must avoid compiling (interpret patches, or a pure-Python evaluator).
- The exact new deadline.

## State log

- 2026-12-04: setup.sh run; fork `DevvGwardo/halo`, private `DevvGwardo/halo-private`,
  local clone on `work` (base_commit 12fac07e1422). GitHub app installed.
- 2026-12-05: Modal authenticated (workspace `torreykimbrough`, credits confirmed by user).
  Smoke test + draft config + task generator + eval scaffold written. **Nothing GPU-side run yet.**
