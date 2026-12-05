# Hydrogen consult result (2026-12-05, gemini-4-hydrogen-medium, agy)

VERDICT: **NO-GO on the plan as it stands** — base model solves 480/480 training rollouts
honestly, so there is no headroom to show improvement over baseline on the same-family eval.

## Blockers
1. Zero-headroom base model: all 480 base completions pass both suites (mean shaped reward
   0.9971); eval tasks are same-family c/d splits -> base will score ~100%, no measurable delta.
2. HF handle mismatch: DevvGwardo (README, two v's) vs DevGwardo (hardcoded in eval.py /
   upload_modal.py) — pushes or tokenless judge downloads fail if wrong.
3. eval.py hardcodes seed/temperature; judge contract needs 3-seed scoring (or be explicitly
   deterministic and documented as such).
4. submission.yaml still blank (track, run.*, result.*, finetune.*, writeup, final_review).

## Key risks
- R1 base saturates eval at 100% (both arms indistinguishable from base).
- R2 54/60 groups get contrast ONLY from injected patches -> memorizing fix.patch vs
  shortcut.patch on 10 toy functions, not general anti-hack behavior.
- R3 52 GB model x 6 loads (base+tuned, 3 seeds) can blow the 30-min judge rerun if not cached.
- R4 deadline unverified; trajectories must exist + be trufflehog-scanned.
- R5 control arm trains on synthetic shortcut.patch @ reward 1.0 — artificial, not natural
  model failure; README claims a White Circle score_offline_grpo.py term that train_modal.py
  does not implement (narrative mismatch).

## First move (executing now)
Run eval.py on the BASE model on Modal -> base_eval.json. If honest_rate >= 0.90,
stop training on these 10 toy families and generate genuinely hard tasks where the
base model actually fails or shortcuts.

## Not-today (per consult)
- No control-arm (--ablation) run or upload until tasks are hard enough (base < 60% honest).
- No more Rust/TS expansion; python-only eval is right for the judge image.
- No writeup/X until there's a non-trivial baseline->value delta.

## Operator decisions
- Verify real deadline on Discord.
- Confirm HF username (DevvGwardo vs DevGwardo).
- Pivot decision: harder/ambiguous python bugs with adversarial visible tests, or drop
  the anti-shortcut premise.
