# CFBench (`ft-gemma`) — Project State & Agent Handoff

> **Scope:** Working state ledger for our `ft-gemma` post-training submission (`google/gemma-4-26B-A4B-it` on Codeforces via WhiteCircle Halo 1.3.0).  
> **Competition rules:** Always follow the repository root [`AGENTS.md`](../AGENTS.md) and [`CLAUDE.md`](../CLAUDE.md) first; this file never overrides competition rules.  
> **Maintenance rule:** Update the **Current Status**, **Verified Leaderboard**, **Artifact Inventory**, and **Next Steps** sections at the end of every training, evaluation, merge, or publishing run.

---

## Current Status (Updated: 2026-12-07)

- **Track:** `ft-gemma` | **Base Model:** `google/gemma-4-26B-A4B-it` | **Hardware:** Modal `1x H200`
- **Partner Tracks:** `modal`, `white-circle`, `openrouter`, `lovable`
- **Team Lead (GitHub):** `@DevvGwardo` (verified via `gh api user`) | **HF Namespace:** `DevGwardo` (public repos live!)
- **Cutoff:** **Dec 13, 2026, 11:59 PM PT** (Dec 14, 7:59 AM UTC; extended from Dec 10 in `halo/competition` tip) — push nothing after cutoff to GitHub or HuggingFace.
- **Current Best Checkpoint:** **`sft-v7-onpolicy` Epoch 2 (`checkpoint-250`)**
  - **Primary Symmetric `2048`-Token 3-Seed Result:** **`48.81% ± 3.04%`** (`25/56`, `29/56 = 51.79%`, `28/56 = 50.00%`) vs. Base **`35.71% ± 1.46%`** (**`+13.10 pts`**)
    - `800–1199`: `91.11%` → **`100.00% ± 0.00%`** (`15/15` across all 3 seeds!)
    - `1200–1599`: `30.00%` → **`33.33%`** (`+3.33 pts`)
    - `1600–1999`: `23.81%` → **`52.38%`** (**`+28.57 pts`**, 2.2× Base!)
    - `2000–2400`: `0.00%` → **`9.80%`** (`+9.80 pts`, up to `3/17 = 17.65%`)
    - `no_code` Truncation: `60.12%` → **`39.29%`** (`-20.83 pts`)
  - **Compact `1536`-Token 3-Seed Result:** **`45.24% ± 3.67%`** (`23/56`, `28/56 = 50.00%`, `25/56`) vs. Base **`34.52% ± 0.84%`** (**`+10.72 pts`**; `no_code` `63.10% → 49.41%`)
  - **Merged Checkpoint (Modal):** `/mnt/halo/checkpoints/cfbench-sft-v7-merged` (verified `Gemma4ForConditionalGeneration` + `AutoProcessor` + `<|channel>thought\n<channel|>` chat template tail)
  - **Public HF Repos:** `https://huggingface.co/DevGwardo/gemma-4-26b-a4b-cfbench` & `https://huggingface.co/datasets/DevGwardo/halo-cfbench-gemma4-dataset`
  - **Data Integrity:** `contamination_audit_v7.json` = **`PASS`** (`0` exact matches, `0` 8-gram near-duplicates, `max_containment = 0.0` across all `1,018` rows vs. `56` held-out test problems)
  - **General-Capability Non-Regression (GSM8K `test`, `n=50`, greedy):** Base `96.0%` (`48/50`) | `sft-v4-merged` `96.0%` | `sft-v6-merged` `96.0%` | **`sft-v7-merged` `98.0%` (`49/50`, `+2.0 pts`, `gsm8k_sft_v7.json`)**

---

## Verified 3-Seed Evaluation Leaderboard (20 Runs)

Evaluation protocol: `56` unseen chronological Codeforces test problems (`open-r1/codeforces`, `verifiable`, `test` split, ratings `800–2400`, `min_tests=3`), `temperature=0.6`, `top_p=0.95`, `seeds=42,43,44`.

### A. Primary Symmetric `max_new_tokens=2048` Protocol

| Model / Run | Modal Eval JSON | Mean Pass Rate | `no_code` | Mean Toks | `800–1199` | `1200–1599` | `1600–1999` | `2000–2400` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Base (`google/gemma-4-26B-A4B-it`)** | `base_2048_eval_3seed.json` | `35.71% ± 1.46%` | `60.12%` | `1,659` | `91.11%` | `30.00%` | `23.81%` | `0.00%` |
| `sft-v6-onpolicy` Ep1 (`merged`) | `sft_v6_2048_eval_3seed.json` | `47.02% ± 2.23%` | `44.05%` | `1,482` | `93.33%` | `40.00%` | `45.24%` | `11.76%` |
| **WINNER: `sft-v7-onpolicy` Ep2 (`ckpt-250`)** | `sft_v7_ep2_2048_eval_3seed.json` | **`48.81% ± 3.04%`** | **`39.29%`** | **`1,457`** | **`100.00%`** | **`33.33%`** | **`52.38%`** | **`9.80%`** |

### B. Compact-Budget `max_new_tokens=1536` Protocol (Full Ablation Ladder)

| Model / Run | Modal Eval JSON | Mean Pass Rate | `no_code` | Mean Toks | `800–1199` | `1200–1599` | `1600–1999` | `2000–2400` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Base (`google/gemma-4-26B-A4B-it`)** | `base_eval_3seed.json` | `34.52% ± 0.84%` | `63.10%` | `1,288` | `88.89%` | `30.00%` | `21.43%` | `0.00%` |
| Ablation 1: Naive Exec-Only GRPO (`r1`) | `r1_eval_3seed.json` | `29.17% ± 1.68%` | `70.83%` | `1,314` | `73.33%` | `30.00%` | `16.67%` | `0.00%` |
| Ablation 2: Zero-Reasoning SFT (`sft-v1`) | `sft_v1_eval_3seed.json` | `25.00% ± 1.46%` | `0.60%` | `363` | `66.67%` | `20.00%` | `14.29%` | `0.00%` |
| Ablation 3: Soft-WC Offline GRPO (`r2-wc`) | `r2_wc_eval_3seed.json` | `32.74% ± 2.22%` | `61.90%` | `1,261` | `82.22%` | `30.00%` | `21.43%` | `0.00%` |
| Ablation 4: Teacher-Heavy Short SFT (`sft-v3-wc`) | `sft_v3_wc_eval_3seed.json` | `27.98% ± 1.68%` | `7.14%` | `545` | `71.11%` | `23.33%` | `19.05%` | `0.00%` |
| Ablation 5: AST-Stripped On-Policy SFT (`sft-v5` Ep1) | `sft_v5_ep1_eval_3seed.json` | `31.55% ± 3.37%` | `1.79%` | `407` | `77.78%` | `33.33%` | `14.29%` | `3.92%` |
| Ablation 6: AST-Stripped On-Policy SFT (`sft-v5` Ep2) | `sft_v5_ep2_eval_3seed.json` | `28.57% ± 3.86%` | `1.79%` | `424` | `68.89%` | `26.67%` | `21.43%` | `0.00%` |
| Ablation 7: Stage-2 WC Offline GRPO (`r3-wc-grpo` Ep1) | `r3_wc_grpo_ep1_eval_3seed.json` | `34.52% ± 2.23%` | `57.14%` | `1,240` | `82.22%` | `26.67%` | `26.19%` | `3.92%` |
| Ablation 8: Stage-2 WC Offline GRPO (`r3-wc-grpo` Ep2) | `r3_wc_grpo_ep2_eval_3seed.json` | `33.33% ± 0.84%` | `53.57%` | `1,238` | `80.00%` | `23.33%` | `23.81%` | `5.88%` |
| Compact-Reasoning SFT (`sft-v2`) | `sft_v2_eval_3seed.json` | `38.10% ± 3.03%` | `58.33%` | `~1,200` | `93.33%` | `30.00%` | `28.57%` | `1.96%` |
| `sft-v4-onpolicy` Epoch 1 (`ckpt-78`) | `sft_v4_ep1_eval_3seed.json` | `36.31% ± 0.84%` | `57.74%` | `1,250` | `88.89%` | `26.67%` | `26.19%` | `3.92%` |
| `sft-v4-onpolicy` Epoch 2 (`ckpt-156`) | `sft_v4_ep2_eval_3seed.json` | `39.29% ± 0.00%` | `56.55%` | `1,241` | `91.11%` | `30.00%` | `28.57%` | `7.84%` |
| `sft-v4-onpolicy` Epoch 3 (`ckpt-234`) | `sft_v4_ep3_eval_3seed.json` | `37.50% ± 3.86%` | `55.36%` | `1,234` | `77.78%` | `33.33%` | `33.33%` | `7.84%` |
| `sft-v6-onpolicy` Epoch 2 (`ckpt-196`) | `sft_v6_ep2_eval_3seed.json` | `40.48% ± 5.12%` | `55.95%` | `1,235` | `84.44%` | `33.33%` | `38.09%` | `7.84%` |
| `sft-v6-onpolicy` Epoch 1 (`ckpt-98`, HF repro exact) | `sft_v6_ep1_eval_3seed.json` | `41.07% ± 2.91%` | `51.79%` | `1,216` | `93.33%` | `40.00%` | `23.81%` | `9.80%` |
| `sft-v7-onpolicy` Epoch 1 (`ckpt-125`) | `sft_v7_ep1_eval_3seed.json` | `41.67% ± 0.84%` | `51.19%` | `1,218` | `91.11%` | `33.33%` | `33.33%` | `9.80%` |
| **WINNER (`1536`): `sft-v7-onpolicy` Ep2 (`ckpt-250`)** | `sft_v7_ep2_eval_3seed.json` | **`45.24% ± 3.67%`** | **`49.41%`** | **`1,227`** | **`97.78%`** | **`33.33%`** | **`42.86%`** | **`7.84%`** |

---

## Key Empirical Findings (Do Not Repeat Failed Regimes)

1. **Monotonic Iterative On-Policy STaR Scaling (3 Rounds):**
   - `Base 34.52% → sft-v2 38.10% → sft-v4 39.29% → sft-v6 41.07% → sft-v7 45.24%` (`+10.72 pts` at `1536`), and `Base 35.71% → sft-v6 47.02% → sft-v7 48.81%` (`+13.10 pts` at `2048`).
   - Round 3 (`r4`) rolled out `cfbench-sft-v6-merged` on `358` hard problems (`1200–2400`) × `8` = `2,864` completions graded at full `20`-test depth (`pass@1 = 76.36%`, `pass@8 = 85.75%`, `2000–2400 pass@8 = 67.80%`), plus `1,014 / 1,014` WhiteCircle-scored traces (`0` errors, `grpo_r4_wc.jsonl`).
2. **Controlled Causal Proof of Gemma 4's Native In-Fence Scratchpad (`sft-v5` vs. `sft-v6`):**
   - On identical `798` rows, AST-stripping in-fence comments/docstrings (`sft-v5`, `407` toks) collapsed pass rate to `31.55%` vs. `41.07%` (`+9.52 pts`) intact. Removing the remaining `ast.unparse()` on `wc_grpo_path` + raising `max_length: 4096` in `sft-v7` pushed `1600–1999` to `52.38%` (`2048`) and `42.86%` (`1536`).
3. **Offline GRPO Regressed Across All 3 Configurations:**
   - Even with `max_completion_length=2048`, `drop_degenerate_groups=true`, `best_completion_emphasis=2.0`, `quantile_norm`, `prob_weighted`, `kl_beta=0.02`, `lr=2e-6`, `r3-wc-grpo` regressed `41.07% → 34.52%` (Ep1) / `33.33%` (Ep2) due to off-policy negative gradients from older rollouts.

---

## Validation Harness: `val_200` + vLLM Fast Eval (Added 2026-12-07)

**Problem it fixes:** checkpoint/LR/soup selection ran on the 56 held-out problems at 39 min per 3-seed run, which is both slow and noisy (`n=56`, per-band `n` between 7 and 17).

### `val_200` — local selection split

- Files: `/mnt/halo/cfbench/val_200.jsonl` and `val_200_manifest.json`; built by `cfbench/build_val_split_modal.py` (CPU only, no GPU).
- 200 problems, `50` per band (`800-1199`, `1200-1599`, `1600-1999`, `2000-2400`), taken from the newest `35%` of each band of `open-r1/codeforces` `verifiable` / `train`, ordered by `contest_start`.
- Excludes every problem this project has ever generated data for, by id and by normalized prompt SHA-1 (`1,449` ids from `sft_sft-v*`, `rollouts_r*`, `grpo_r*`, `teacher_*`), plus all 56 held-out test ids. The post-write verification asserts row count, unique ids, band balance and zero id/prompt overlap; all six checks pass.
- Deterministic: consecutive builds write byte-identical files (`sha256 7f593f2b…` on the contest-number ordering, `e05d4989…` after the switch to `contest_start`).
- The 56 test problems stay untouched for final evaluation only.

### `cfbench/eval_vllm_modal.py` — selection-time fast eval

Separate from the judge-facing `cfbench/eval.py`, which stays HF-generate on the stock `halo:hopper-1.3.0` image and remains `run.command`. Same rows, prompts (it asserts the `<|channel>thought\n<channel|>` thinking-off tail and refuses any other rendering), sampling settings and full 20-test grading; only generation differs (vLLM instead of `model.generate`).

### Gate 1 — parity and speed (1× H200, `max_new_tokens=2048`, seeds `42,43,44`)

| Model | Split | vLLM | HF `eval.py` (ledger) | Δ |
|---|---|---:|---:|---:|
| `sft-v7-merged` | test_56 | `50.00% ± 1.46%` (`27,29,28`) | `48.81% ± 3.04%` (`25,29,28`) | `+1.19` |
| Base | test_56 | `39.29% ± 1.46%` (`22,23,21`) | `35.71% ± 1.46%` | `+3.58` |
| `sft-v7-merged` | val_200 | `77.50% ± 1.08%` | — | — |
| Base | val_200 | `68.17% ± 1.03%` | — | — |

- Seeds `43` and `44` reproduce the ledger exactly on test_56 (`29/56`, `28/56`), and `no_code` lands at `39.28%` vs `39.29%`: same problem set, same rendering, same grader.
- Speed: 3 seeds × 56 problems in `137.5s` generation+grading against `39 min` for `eval.py` (**17×**); `val_200` runs 200 problems × 3 seeds in `554s`. Model load is `~217s` once per container (`torch.compile` + CUDA graphs), amortized across every model and split in the same job.
- **vLLM reads `+1.2` to `+3.6` pts high, and the offset is not uniform**, so a vLLM delta understates the HF delta. vLLM numbers are for ranking only; every number that reaches the manifest still comes from `eval.py`.
- `val_200` by band — `sft-v7`: `98.00 / 88.67 / 76.67 / 46.67` vs Base `95.33 / 85.33 / 53.33 / 38.67`. The mid bands sit near ceiling, so selection sensitivity comes from `1600-1999` and `2000-2400`; read band deltas, not just the mean.

---

## Pre-Submission Compliance Checklist

- [x] **Eval Output Path:** `cfbench/eval.py` defaults `--out` to `/tmp/cfbench_eval_results.json`.
- [x] **Reproducible Training Defaults & YAML Recipe:** `cfbench/train_sft_modal.py` & `cfbench/configs/cfbench-sft-v7-onpolicy.yaml` match `sft-v7-onpolicy` verbatim.
- [x] **Contamination Audit:** `PASS` (`0` exact, `0` near-duplicates, `max_containment = 0.0` on all `1,018` rows).
- [x] **General Non-Regression Audit:** GSM8K improved — Base `96.0%` (`48/50`) → `sft-v7-merged` **`98.0%` (`49/50`)**.
- [x] **Acknowledgment & Private Push:** Confirmed `@DevvGwardo, 2026-12-06`; pushed to private `origin/work`.
- [x] **Public HuggingFace Repos:** `DevGwardo/gemma-4-26b-a4b-cfbench` & `DevGwardo/halo-cfbench-gemma4-dataset` live public (updating to `sft-v7-onpolicy`).
- [ ] **Final Submission Steps (before Dec 13, 11:59 PM PT / Dec 14, 7:59 AM UTC):**
  - Host updated `cfbench/writeup_explorer.html` on Lovable / HF Space → set `writeup`.
  - Post on X linking writeup → set `finetune.post`.
  - Flip `final_review: true` and push final commit to `public` fork (`git push public work`).
  - Optional second-track hedge: `ft-inkling` on `thinkingmachines/Inkling-2-Mini` (`1× H200`, Day-1 gate probe on branch `ft-inkling`) — **chosen 2026-12-07**, subject to Gate 4 throughput.
  - **Credit posture (2026-12-07):** low — one `1× H200` job at a time, smallest fan-out (`k=8`), no `4×`/`8×` multi-GPU runs, no Baseten deploy (so `baseten` stays out of `partner_tracks`).
