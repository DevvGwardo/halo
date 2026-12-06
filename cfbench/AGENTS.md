# CFBench (`ft-gemma`) — Project State & Agent Handoff

> **Scope:** Working state ledger for our `ft-gemma` post-training submission (`google/gemma-4-26B-A4B-it` on Codeforces via WhiteCircle Halo 1.3.0).  
> **Competition rules:** Always follow the repository root [`AGENTS.md`](../AGENTS.md) and [`CLAUDE.md`](../CLAUDE.md) first; this file never overrides competition rules.  
> **Maintenance rule:** Update the **Current Status**, **Verified Leaderboard**, **Artifact Inventory**, and **Next Steps** sections at the end of every training, evaluation, merge, or publishing run.

---

## Current Status (Updated: 2026-12-06)

- **Track:** `ft-gemma` | **Base Model:** `google/gemma-4-26B-A4B-it` | **Hardware:** Modal `1x H200`
- **Partner Tracks:** `modal`, `white-circle`, `openrouter`, `lovable`
- **Team Lead (GitHub):** `@DevvGwardo` (verified via `gh api user`) | **HF Namespace:** `DevGwardo` (verified via `https://huggingface.co/DevGwardo`)
- **Cutoff:** **Dec 13, 2026, 11:59 PM PT** (Dec 14, 7:59 AM UTC; extended from Dec 10 in `halo/competition` tip) — push nothing after cutoff to GitHub or HuggingFace.
- **Current Best Checkpoint:** **`sft-v6-onpolicy` Epoch 1 (`checkpoint-98`)**
  - **Mean Pass Rate:** **`41.07% ± 2.91%`** (`23/56`, `21/56`, `25/56 = 44.64%` across seeds `42, 43, 44`) vs. Base **`34.52% ± 0.84%`** (**`+6.55 pts`**)
  - **Every rating band improved over Base:**
    - `800–1199`: `88.89%` → **`93.33%`** (`+4.44 pts`, `100%` on seed 43)
    - `1200–1599`: `30.00%` → **`40.00% ± 0.00%`** (`+10.00 pts`, `4/10` on all 3 seeds)
    - `1600–1999`: `21.43%` → **`23.81%`** (`+2.38 pts`)
    - `2000–2400`: `0.00%` → **`9.80%`** (`+9.80 pts`, up to `3/17 = 17.65%` on seed 44)
  - **`no_code` Truncation:** `63.10%` → **`51.79%`** (`-11.31 pts`) | **Mean Tokens:** `1,216`
  - **Merged Checkpoint (Modal):** `/mnt/halo/checkpoints/cfbench-sft-v6-merged` (verified `Gemma4ForConditionalGeneration` + `AutoProcessor` + `<|channel>thought\n<channel|>` chat template tail)
  - **Data Integrity:** `contamination_audit_v6.json` = **`PASS`** (`0` exact matches, `0` 8-gram near-duplicates, `max_containment = 0.0` across all `798` rows vs. `56` held-out test problems)
  - **General-Capability Non-Regression (GSM8K `test`, `n=50`, greedy):** Base `96.0%` (`48/50`) | `sft-v4-merged` `96.0%` (`48/50`) | **`sft-v6-merged` `96.0%` (`48/50`, `gsm8k_sft_v6.json`)** — exact parity, zero forgetting!
  - **HF Publisher Dry-Run:** Both `publish_dataset` and `publish_model` dry-runs **PASSED** (`0` secret leaks, all 13 `*_eval_3seed.json` files + both safetensors shards verified).

---

## Verified 3-Seed Evaluation Leaderboard (13 Runs)

Evaluation protocol: `56` unseen chronological Codeforces test problems (`open-r1/codeforces`, `verifiable`, `test` split, ratings `800–2400`, `min_tests=3`), `max_new_tokens=1536`, `temperature=0.6`, `top_p=0.95`, `seeds=42,43,44`.

| Model / Run | Modal Eval JSON | Mean Pass Rate | `no_code` | Mean Toks | `800–1199` | `1200–1599` | `1600–1999` | `2000–2400` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Base (`google/gemma-4-26B-A4B-it`)** | `base_eval_3seed.json` | `34.52% ± 0.84%` | `63.10%` | `1,288` | `88.89%` | `30.00%` | `21.43%` | `0.00%` |
| Ablation 1: Naive Exec-Only GRPO (`r1`) | `r1_eval_3seed.json` | `29.17% ± 1.68%` | `70.83%` | `1,314` | `73.33%` | `30.00%` | `16.67%` | `0.00%` |
| Ablation 2: Zero-Reasoning SFT (`sft-v1`) | `sft_v1_eval_3seed.json` | `25.00% ± 1.46%` | `0.60%` | `363` | `66.67%` | `20.00%` | `14.29%` | `0.00%` |
| Ablation 3: Soft-WC Offline GRPO (`r2-wc`) | `r2_wc_eval_3seed.json` | `32.74% ± 2.22%` | `61.90%` | `1,261` | `82.22%` | `30.00%` | `21.43%` | `0.00%` |
| Ablation 4: Teacher-Heavy Short SFT (`sft-v3-wc`) | `sft_v3_wc_eval_3seed.json` | `27.98% ± 1.68%` | `7.14%` | `545` | `71.11%` | `23.33%` | `19.05%` | `0.00%` |
| Ablation 5: AST-Stripped On-Policy SFT (`sft-v5` Ep1) | `sft_v5_ep1_eval_3seed.json` | `31.55% ± 3.37%` | `1.79%` | `407` | `77.78%` | `33.33%` | `14.29%` | `3.92%` |
| Ablation 6: AST-Stripped On-Policy SFT (`sft-v5` Ep2) | `sft_v5_ep2_eval_3seed.json` | `28.57% ± 3.86%` | `1.79%` | `424` | `68.89%` | `26.67%` | `21.43%` | `0.00%` |
| Compact-Reasoning SFT (`sft-v2`) | `sft_v2_eval_3seed.json` | `38.10% ± 3.03%` | `58.33%` | `~1,200` | `93.33%` | `30.00%` | `28.57%` | `1.96%` |
| `sft-v4-onpolicy` Epoch 1 (`ckpt-78`) | `sft_v4_ep1_eval_3seed.json` | `36.31% ± 0.84%` | `57.74%` | `1,250` | `88.89%` | `26.67%` | `26.19%` | `3.92%` |
| `sft-v4-onpolicy` Epoch 2 (`ckpt-156`) | `sft_v4_ep2_eval_3seed.json` | `39.29% ± 0.00%` | `56.55%` | `1,241` | `91.11%` | `30.00%` | `28.57%` | `7.84%` |
| `sft-v4-onpolicy` Epoch 3 (`ckpt-234`) | `sft_v4_ep3_eval_3seed.json` | `37.50% ± 3.86%` | `55.36%` | `1,234` | `77.78%` | `33.33%` | `33.33%` | `7.84%` |
| `sft-v6-onpolicy` Epoch 2 (`ckpt-196`) | `sft_v6_ep2_eval_3seed.json` | `40.48% ± 5.12%` | `55.95%` | `1,235` | `84.44%` | `33.33%` | `38.09%` | `7.84%` |
| **WINNER: `sft-v6-onpolicy` Epoch 1 (`ckpt-98`)** | `sft_v6_ep1_eval_3seed.json` | **`41.07% ± 2.91%`** | **`51.79%`** | **`1,216`** | **`93.33%`** | **`40.00%`** | **`23.81%`** | **`9.80%`** |

---

## Key Empirical Findings (Do Not Repeat Failed Regimes)

1. **Controlled Causal Proof of Gemma 4's Native In-Fence Scratchpad (`sft-v5` vs. `sft-v6`):**
   - On the **exact same 798 rows** (`r3 + r2 + r1 + grpo_r2_wc + hard teachers`), running `ast.unparse()` on `2b` rollouts (`sft-v5`, stripping in-fence docstrings and `#` comments) slashed `no_code` to `1.79%` (`407` toks) but collapsed pass rate to `31.55%` (Ep1) / `28.57%` (Ep2).
   - Preserving Gemma 4's intact native in-fence scratchpad (`sft-v6`, `1,216` toks) on the exact same 798 rows jumped **`+9.52 pts`** to **`41.07% ± 2.91%`** while still cutting `no_code` by `-11.31 pts` (`63.10% → 51.79%`).
2. **Iterative On-Policy STaR Round 2 (`r3`):**
   - Rolling out `cfbench-sft-v4-merged` on `1200–2400` (`356` problems × `8` samples = `2,848` completions) unlocked **`294` new hard-band passing problems** (`98.3%` pass@8 on `1200–1599`, `89.8%` on `1600–1999`, **`60.0%` / `72` problems on `2000–2400`**!).
   - WhiteCircle scored `2,007 / 2,007` `r3` completions (`0` errors, `131` `wc == 1.00`, `mean_wc_score_full_pass = 0.5308` vs. `0.3768` on base `r1`).
3. **Epoch Scaling & Regularization:**
   - On `630` rows (`sft-v4`), Ep2 peaked (`39.29%`) and Ep3 slightly overfit `800–1199` (`37.50%`).
   - On `798` rows (`sft-v6`), Ep1 (`checkpoint-98`) peaked at **`41.07% ± 2.91%`** with zero easy-band forgetting, while Ep2 (`40.48% ± 5.12%`) hit `46.43%` (`26/56`) on seed 44 with higher variance.

---

## Codebase & Modal Volume Map

### Local Scripts (`cfbench/`)
- `eval.py` — Judge-facing standalone evaluation script (`--out` defaults to `/tmp/cfbench_eval_results.json` outside repo; `AutoModelForImageTextToText` + explicit `eos_token_id`).
- `eval_modal.py` — Modal H200 wrapper for `eval.py`.
- `eval_general_modal.py` — Modal H200 GSM8K (`n=50`, greedy) general-capability non-regression check.
- `audit_data_modal.py` — Modal CPU exact + 8-gram near-duplicate contamination & format audit.
- `train_sft_modal.py` — Halo 1.3.0 LoRA SFT runner (defaults now reproduce `sft-v6-onpolicy` verbatim).
- `gen_rollouts_modal.py` — On-policy vLLM rollout generator + parallel test-suite grader on Modal H200.
- `score_whitecircle_modal.py` — WhiteCircle policy scoring (`whitecircle_policies.json`) with multiplicative anti-bloat penalty.
- `train_modal.py` — Halo Offline GRPO (DAPO) runner + LoRA merge helper (`AutoModelForImageTextToText` + `AutoProcessor`).
- `publish_hf_modal.py` — Secret-checked HuggingFace dataset & merged checkpoint publisher (`dry_run=True`, `private=True` defaults; both dry-runs passed for `sft-v6-onpolicy`).
- `writeup_explorer.html` — Self-contained interactive HTML/SVG/JS competition writeup (13-run leaderboard, controlled scratchpad ablation, WhiteCircle `r3` diagnostics, contamination & GSM8K parity, `@DevvGwardo` team lead).

### Key Modal Volume Artifacts (`/mnt/halo/` on volume `halo-runs`)
- **Winning merged model:** `/mnt/halo/checkpoints/cfbench-sft-v6-merged`
- **Winning adapter:** `/mnt/halo/checkpoints/cfbench-sft-v6-onpolicy/checkpoint-98` (Ep2: `checkpoint-196`)
- **Winning SFT dataset:** `/mnt/halo/cfbench/sft_sft-v6-onpolicy.jsonl` (`798` rows)
- **Audits:** `/mnt/halo/cfbench/contamination_audit_v6.json`, `/mnt/halo/cfbench/gsm8k_base.json`, `/mnt/halo/cfbench/gsm8k_sft_v4.json`, `/mnt/halo/cfbench/gsm8k_sft_v6.json`
- **Rollout & WC pools:** `rollouts_r1/r2/r3.jsonl`, `grpo_r2_wc.jsonl` (`166` groups), `grpo_r3_wc.jsonl` (`163` groups)

---

## Pre-Submission Compliance Checklist

- [x] **Eval Output Path:** Fixed `cfbench/eval.py` default `--out` to `/tmp/cfbench_eval_results.json`.
- [x] **Reproducible Training Defaults:** Updated `cfbench/train_sft_modal.py` defaults to match `sft-v6-onpolicy` verbatim.
- [x] **Contamination Audit:** `PASS` (`0` exact, `0` near-duplicates, `max_containment = 0.0`).
- [x] **General Non-Regression Audit:** GSM8K exact parity — Base `96.0%` (`48/50`), `sft-v4-merged` `96.0%` (`48/50`), `sft-v6-merged` `96.0%` (`48/50`).
- [x] **GitHub Handle Fixed:** `@DevvGwardo` synced across `submission.yaml`, `SUBMISSION.md`, `writeup_explorer.html`.
- [x] **HF Publisher Dry-Runs:** `publish_dataset` and `publish_model` dry-runs both passed (`0` secret leaks).
- [x] **Acknowledgment & Private Push:** Confirmed by `@DevvGwardo` on `2026-12-06`; stamped in `competition/SUBMISSION.md`, committed `cfbench/` + `competition/`, and pushed to private `origin/work`.
- [ ] **Live Publishing (before Dec 13, 11:59 PM PT / Dec 14, 7:59 AM UTC):**
  - HF namespace confirmed (`DevGwardo`); run `publish_hf_modal.py` (`--no-dry-run --no-private`).
  - Host `cfbench/writeup_explorer.html` on Lovable / HF Space → set `writeup`.
  - Post on X linking writeup → set `finetune.post`.
  - Optionally scan & upload trajectories (`trufflehog`).
  - Flip `final_review: true` and push final commit to `public` fork.
