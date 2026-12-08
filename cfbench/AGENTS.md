# CFBench (`ft-gemma`) — Project State & Agent Handoff

> **Scope:** Working state ledger for our `ft-gemma` post-training submission (`google/gemma-4-26B-A4B-it` on Codeforces via WhiteCircle Halo 1.3.0).  
> **Competition rules:** Always follow the repository root [`AGENTS.md`](../AGENTS.md) and [`CLAUDE.md`](../CLAUDE.md) first; this file never overrides competition rules.  
> **Maintenance rule:** Update the **Current Status**, **Verified Leaderboard**, **Artifact Inventory**, and **Next Steps** sections at the end of every training, evaluation, merge, or publishing run.

---

## Current Status (Updated: 2026-12-08)

- **Track:** `ft-gemma` | **Base Model:** `google/gemma-4-26B-A4B-it` | **Hardware:** Modal `1x H200`
- **Partner Tracks:** `modal`, `white-circle`, `openrouter`, `lovable`, plus `firecrawl` and `nebius` earned in Phase 2 and now listed in `competition/submission.yaml` (see [Phase 2 → Gate 2 PASS](#phase-2--gate-2-pass-r5-scoring-editorial-mining-phase-3-datasets) and [Phase 5](#phase-5--baseten-blocked-writeup-trajectories-docs))
- **Team Lead (GitHub):** `@DevvGwardo` (verified via `gh api user`) | **HF Namespace:** `DevGwardo` (public repos live!)
- **Cutoff:** **Dec 13, 2026, 11:59 PM PT** (Dec 14, 7:59 AM UTC; extended from Dec 10 in `halo/competition` tip) — push nothing after cutoff to GitHub or HuggingFace.
- **Current Best Checkpoint:** **`sft-v8-onpolicy` Epoch 2 (`checkpoint-590`)** — promoted at Gate 3 on 2026-12-07; the previous champion `sft-v7-onpolicy` Ep2 (`checkpoint-250`) stays recorded below
  - **Primary Symmetric `2048`-Token 3-Seed Result (official `cfbench/eval.py`):** **`51.19% ± 2.23%`** (`27/56`, `29/56 = 51.79%`, `30/56 = 53.57%`) vs. Base **`35.71% ± 1.46%`** (**`+15.48 pts`**; `+2.38 pts` over `sft-v7`)
    - `800–1199`: `91.11%` → **`100.00% ± 0.00%`** (`15/15` on all 3 seeds)
    - `1200–1599`: `30.00%` → **`36.67%`**
    - `1600–1999`: `23.81%` → **`52.38%`**
    - `2000–2400`: `0.00%` → **`15.69%`** (vs. `sft-v7`'s `9.80%`)
    - `no_code` Truncation: `60.12%` → **`35.71%`** (`-24.41 pts`)
  - **Compact `1536`-Token 3-Seed Result:** **`42.86% ± 2.91%`** (`22/56`, `26/56`, `24/56`) vs. Base **`34.52% ± 0.84%`** (`+8.34 pts`) but **`-2.38 pts` below `sft-v7`'s `45.24%`** — the scaled set buys hard-band coverage at the cost of the tightest budget, and this is the number that keeps `sft-v7` the 1536-budget champion
  - **Merged Checkpoint (Modal):** `/mnt/halo/checkpoints/cfbench-sft-v8-merged` (verified `Gemma4ForConditionalGeneration` + `AutoProcessor` + `<|channel>thought\n<channel|>` chat template tail); previous champion at `cfbench-sft-v7-merged`
  - **Public HF Repos:** `https://huggingface.co/DevGwardo/gemma-4-26b-a4b-cfbench` & `https://huggingface.co/datasets/DevGwardo/halo-cfbench-gemma4-dataset` (both still hold the `sft-v7` artifacts; the `sft-v8` upload is unpublished until the participant approves it)
  - **Data Integrity:** `contamination_audit_v8_val200.json` and `contamination_audit_v8_test56.json` = **`PASS`** (`0` exact matches, `0` flagged 8-gram pairs, `max_containment = 0.0` across all `2,402` rows against both the `200`-problem selection split and the `56` held-out test problems)
  - **General-Capability Non-Regression (GSM8K `test`, `n=50`, greedy):** Base `96.0%` (`48/50`) | `sft-v4-merged` `96.0%` | `sft-v6-merged` `96.0%` | `sft-v7-merged` `98.0%` (`gsm8k_sft_v7.json`) | **`sft-v8-merged` `96.0%` (`48/50`, `gsm8k_sft_v8.json`)** — `2.0 pts` below `sft-v7`, equal to Base, and on the Gate 3 floor
  - **Rejected challenger (Step 3D, 2026-12-07):** `ab-arm-wc` Ep2 (`checkpoint-212`, `864` rows) merged at `/mnt/halo/checkpoints/cfbench-sft-v8-wc-merged` measures **`53.57% ± 2.52%`** at `2048` (**`+2.38 pts`** over the champion, `29/32/29`, exact parity with the unmerged adapter), **`40.48% ± 1.68%`** at `1536` (**`-2.38 pts`**), and GSM8K **`94.0%`** (`47/50`). It is the best `2048` number measured here but fails the `96.0%` general-capability floor, so **`sft-v8` stays champion** and no manifest field changed

---

## Verified 3-Seed Evaluation Leaderboard (24 Runs)

Evaluation protocol: `56` unseen chronological Codeforces test problems (`open-r1/codeforces`, `verifiable`, `test` split, ratings `800–2400`, `min_tests=3`), `temperature=0.6`, `top_p=0.95`, `seeds=42,43,44`.

### A. Primary Symmetric `max_new_tokens=2048` Protocol

| Model / Run | Modal Eval JSON | Mean Pass Rate | `no_code` | Mean Toks | `800–1199` | `1200–1599` | `1600–1999` | `2000–2400` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Base (`google/gemma-4-26B-A4B-it`)** | `base_2048_eval_3seed.json` | `35.71% ± 1.46%` | `60.12%` | `1,659` | `91.11%` | `30.00%` | `23.81%` | `0.00%` |
| `sft-v6-onpolicy` Ep1 (`merged`) | `sft_v6_2048_eval_3seed.json` | `47.02% ± 2.23%` | `44.05%` | `1,482` | `93.33%` | `40.00%` | `45.24%` | `11.76%` |
| `sft-v7-onpolicy` Ep2 (`ckpt-250`) | `sft_v7_ep2_2048_eval_3seed.json` | `48.81% ± 3.04%` | `39.29%` | `1,457` | `100.00%` | `33.33%` | `52.38%` | `9.80%` |
| **WINNER: `sft-v8-onpolicy` Ep2 (`ckpt-590`, 2,402 rows)** | `sft_v8_ep2_2048_eval_3seed.json` | **`51.19% ± 2.23%`** | **`35.71%`** | **`1,455`** | **`100.00%`** | **`36.67%`** | **`52.38%`** | **`15.69%`** |
| `ab-arm-wc` Ep2 (`ckpt-212`, 864 rows, merged) — best `2048` measured, **rejected on GSM8K** | `wc_merged_2048_eval_3seed.json` | `53.57% ± 2.52%` | `36.91%` | `1,440` | `97.78%` | `40.00%` | `57.14%` | `19.61%` |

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
| `sft-v8-onpolicy` Ep2 (`ckpt-590`, 2,402 rows) | `sft_v8_ep2_eval_3seed.json` | `42.86% ± 2.91%` | `51.79%` | `1,244` | `91.11%` | `36.67%` | `35.71%` | `9.80%` |
| `ab-arm-wc` Ep2 (`ckpt-212`, 864 rows, merged) | `wc_merged_1536_eval_3seed.json` | `40.48% ± 1.68%` | `51.79%` | `1,224` | `91.11%` | `30.00%` | `33.33%` | `7.84%` |

---

## Key Empirical Findings (Do Not Repeat Failed Regimes)

1. **Monotonic Iterative On-Policy STaR Scaling (3 Rounds):**
   - `Base 34.52% → sft-v2 38.10% → sft-v4 39.29% → sft-v6 41.07% → sft-v7 45.24%` (`+10.72 pts` at `1536`), and `Base 35.71% → sft-v6 47.02% → sft-v7 48.81%` (`+13.10 pts` at `2048`).
   - Round 3 (`r4`) rolled out `cfbench-sft-v6-merged` on `358` hard problems (`1200–2400`) × `8` = `2,864` completions graded at full `20`-test depth (`pass@1 = 76.36%`, `pass@8 = 85.75%`, `2000–2400 pass@8 = 67.80%`), plus `1,014 / 1,014` WhiteCircle-scored traces (`0` errors, `grpo_r4_wc.jsonl`).
2. **Controlled Causal Proof of Gemma 4's Native In-Fence Scratchpad (`sft-v5` vs. `sft-v6`):**
   - On identical `798` rows, AST-stripping in-fence comments/docstrings (`sft-v5`, `407` toks) collapsed pass rate to `31.55%` vs. `41.07%` (`+9.52 pts`) intact. Removing the remaining `ast.unparse()` on `wc_grpo_path` + raising `max_length: 4096` in `sft-v7` pushed `1600–1999` to `52.38%` (`2048`) and `42.86%` (`1536`).
3. **Offline GRPO Regressed Across All 3 Configurations:**
   - Even with `max_completion_length=2048`, `drop_degenerate_groups=true`, `best_completion_emphasis=2.0`, `quantile_norm`, `prob_weighted`, `kl_beta=0.02`, `lr=2e-6`, `r3-wc-grpo` regressed `41.07% → 34.52%` (Ep1) / `33.33%` (Ep2) due to off-policy negative gradients from older rollouts.
4. **Data scale still pays, and the budget it pays at is `2048`, not `1536`:**
   - `2,402` rows (`sft-v8`, same LoRA and `lr 1e-5`) reach `51.19% ± 2.23%` at `2048` (`+2.38 pts` over the `1,018`-row `sft-v7`) and lift `2000–2400` `9.80% → 15.69%`, but at `1536` the same checkpoint is `42.86%`, `-2.38 pts` below `sft-v7`'s `45.24%`: more rows buy hard-band coverage, not brevity.
5. **`lr 1e-5` is the local optimum at this data size, and soup does not help:**
   - Selection split `val_200`: `1e-5` `79.67%`, `2e-5` `77.67%`, `7e-6` `76.83%`; soups of the top checkpoints `78.17%` (`run1` Ep1+Ep2 and the three-LR final epochs alike), i.e. below the best single checkpoint — do not soup here.
6. **Ranking by WhiteCircle wins the official protocol and loses the selection split:**
   - Identical `864`-row arms, official `eval.py`: WC-ranked **`53.57% ± 2.52%`** (`no_code 36.91%`) vs uniform random exec-only `48.81% ± 0.84%` (`no_code 38.69%`) — `+4.76 pts` for ranking. The vLLM `test_56` run agrees (`48.81%` vs `45.83%`), and `val_200` reverses it (`77.50%` vs `79.83%`). Treat `val_200` as a checkpoint-ranking tool only, not as evidence about data quality.
7. **`gate_proj` / `down_proj` in `lora_target_modules` reaches Gemma 4's expert banks:**
   - Halo injects native expert LoRA (`experts.gate_up_proj_lora_A`, `experts.down_proj_lora_A`), trains `1,949M / 7.02%` of a `27.76B` model, and the result needs a streaming merge — it is a different artifact class from every checkpoint in this ledger, and it is not covered by `merge_ckpt_modal.py`.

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

## Phase 2 → Gate 2 PASS (`r5` scoring, editorial mining, Phase 3 datasets)

Completed 2026-12-07. Every number below is read from a Modal run artifact on `halo-runs`, not estimated.

### Step 2A — `r5` rollouts (done earlier, re-verified)

`/mnt/halo/cfbench/rollouts_r5.jsonl` — 805 groups / 6,440 completions, **4,911 with `exec_r > 0`**, 1,529 non-passing, 28.75 MB.

### Step 2B — hard-band teacher mining, Nebius Token Factory

- Statement-only pass: **131 / 145** hard-band zero-pass targets verified (**90.34%**) — 109 in `2000-2400`, 22 in `1600-1999`.
- Editorial pass (`cfbench/mine_editorial_modal.py`, new): the 14 misses, all asserted absent from `val_200` and the held-out `test` split before a request was spent. **4 more conversions** → **135 / 145 (93.10%)**, split 24 in `1600-1999` and 111 in `2000-2400`.
- `teacher_hardband_r5.jsonl`: 135 rows. Every row passes **every available official test** (capped at 20, `stop_on_fail=False`); the 20-test ceiling is not reached by all problems — the corpus is 51 rows at `n_tests = 20`, median 13, minimum 3. Text is stored verbatim: 46 rows carry in-fence `#` comments, so no scratchpad was AST-stripped.

| Partner | Evidence | Exact count |
|---|---|---:|
| Firecrawl (`firecrawl-secret`) | Codeforces editorial lookup for the 14 misses | **23 requests** (14 search + 9 scrape); 9 problems got an editorial, 4 searches returned HTTP 429, 1 had no editorial in the results |
| Nebius (`nebius-secret`, `DeepSeek-V4.1-Flash-1017-fast`) | hint-conditioned solve + full-depth grade | 14 attempts, **4 conversions (28.57%)**, 2 `empty_content(finish_reason=length)` |

Conversions: `1031/D` (9/9), `1626/E` (16/16), `1970/F3` (15/15), `1991/D` (8/8). Only `1031/D` and `1626/E` had an editorial hint, so the honest attribution is 2 of 4 from the editorial pass proper and 2 from a no-hint retry. Both `firecrawl` and `nebius` are earned for `partner_tracks` / `partner.used` on this evidence; the manifest itself is **not** edited here, because flipping submission fields is the participant's call.

### WhiteCircle scoring of `r5`

`grpo_r5_wc.jsonl` + `grpo_r5_wc.jsonl.raw.jsonl` (per-completion sidecar, the selection input) + `.stats.json`, from `cfbench/score_whitecircle_modal.py`.

- **4,911 / 4,911 scored, 0 errors** (0.0 error rate), 3,704.6 s wall, `wc_weight 0.25`, multiplicative penalty `exec_r * (1 - 0.25 * (1 - wc_r))`.
- Score histogram: `0.00` × 96, `0.50` × 4,529, `1.00` × 286. Flagged rate **94.18%**; mean score 0.5216 on full passes, 0.5033 on partial.
- GRPO filter kept **495 / 805 groups**, dropped 310 zero-variance.
- Policies `cfdb5db0-6a8d-42d0-a0a9-0ccf535a4b11`, `fe313341-98fd-456f-a3ed-2163435c1fd2`, environment `1f1819ad-bda2-4980-83b2-76a0586a4b27`, region `us`.

**Durability, because the previous attempt lost 4,350 completions to a 3,600 s timeout.** The function now runs with `timeout=7200`, resumes from `grpo_r5_wc.jsonl.ckpt.jsonl` (append-only, header pinned to an input fingerprint so a mismatched input fails loud instead of silently reusing), fsyncs every 25 verdicts, and `volume.commit()`s after 500 completions **or** 120 s, whichever comes first, with a heartbeat every 25. That bound was exercised for real: Modal preempted the first container and a manual stop ended another, and both recovered from the checkpoint (246 completions survived the stop). A run is now resumable with the same command, and `--fresh` discards the checkpoint.

### Phase 3 datasets

| Artifact | Path on `/mnt/halo/cfbench/` | Rows | Contents |
|---|---|---:|---|
| Arm WC | `ab_arm_wc.jsonl` | **864** | 432 problems × 2, top execution-passing completions ranked by WhiteCircle score (mean selected 0.5694) |
| Arm Exec-Only | `ab_arm_exec_only.jsonl` | **864** | same 432 problems × 2, uniform random passes, seed `20261207` |
| Full `sft-v8` | `sft_sft-v8-onpolicy.jsonl` | **2,402** | rebuilt in Phase 3 — see [Phase 3 → pre-step](#pre-step-sft-v8-was-too-small-rebuilt-on-cpu); the first Phase 2 build produced 405 rows and was superseded |

Manifest: `phase3_datasets_manifest.json`. The pair shares an identical problem set and row count by construction; **303 of 864 rows (35.0%)** resolve to the same `(prompt, completion)`, so the arms are a real contrast and not a duplicate — the remaining 65% differ.

**`val_200` exclusion bug found and fixed.** `build_datasets_modal.py` excluded `val_200` by id and exact prompt equality only, which misses Codeforces' **sibling testset pairs**: `val_200` holds `1185/C1` while the pool holds `1185/C2` with an effectively identical statement (0.95 8-gram containment). Five such pairs existed (`1185/C1↔C2`, `1384/B1↔B2`, `1614/D1↔D2`, `1582/F1↔F2`, `1968/G1↔G2`, containment 0.63–0.95), so a first build failed Gate 2 on `val_200`. The exclusion now reuses the audit's own 8-gram containment (template removed, flag at 0.30) by importing `_word_ngrams` / `_template_grams` / `NEAR_DUP_FLAG` from `audit_data_modal.py`, and reported **5 problems excluded**, 2 teacher rows dropped. This removes training rows rather than relaxing the check.

### Gate 2 — contamination audit, PASS

| Dataset | vs `val_200` (200 problems) | vs held-out `test` (56 problems) |
|---|---|---|
| `ab_arm_wc.jsonl` | **PASS** | **PASS** |
| `ab_arm_exec_only.jsonl` | **PASS** | **PASS** |
| `sft_sft-v8-onpolicy.jsonl` | **PASS** | **PASS** |

All six runs: **0** exact matches (normalized prompt, normalized problem, prompt SHA-1), **0** flagged 8-gram pairs, **0** failing pairs, **`max_containment = 0.0`**. Artifacts: `contamination_audit_arm_wc_{val200,test56}.json`, `contamination_audit_arm_exec_{val200,test56}.json`, `contamination_audit_v8_{val200,test56}.json`.

**Known caveat, pre-existing, not introduced here.** Probing `sft_sft-v7-onpolicy.jsonl` against `val_200` returns FAIL — 12 near-duplicate pairs, max containment 0.920 — from the same sibling-variant effect (`1628/D2`, `1846/E2`, `1254/B2`, `1967/B2`, `1264/C` against older hard-band `sft-v7` rows). All observed pairs are hard band (`rating` 1800–2400), none in `800–1199`, so the `sft-v8` replay slice does not inherit them, and `sft-v8` passes. But it means `val_200`-based ranking of the `sft-v7` checkpoint family carries mild optimism on `1600–2400`. Exact id and prompt-SHA-1 exclusion across `val_200` held, as its build asserted; near-duplicate siblings were never asserted.

### `train_sft_modal.py` backwards compatibility

Unchanged by this work, and verified: rendering its recipe f-string at the declared defaults reproduces the committed `cfbench/configs/cfbench-sft-v7-onpolicy.yaml` — **37 / 37 keys identical**, including `<|turn>model\n` template tail, `max_length 4096`, `lora_r 64` / `alpha 128` / rslora, `2.0` epochs, `lr 1e-5`, `test_size 0.02`, `eval_strategy "no"`. `sft-v8` is a `--tag sft-v8-onpolicy` run of the same builder.

---

## Phase 3 → Gate 3 PASS (`sft-v8` scaled, WhiteCircle A/B, val selection, souping)

Completed 2026-12-07. Every number is read from a Modal artifact on `halo-runs`; selection ran only on
`val_200`, and `test_56` was touched only for the official `cfbench/eval.py` runs quoted here.

### Pre-step: `sft-v8` was too small, rebuilt on CPU

The Phase 2 build shipped `405` rows because it kept only `wc >= 0.80` (which discards all `4,529`
`0.50`-scored passing `r5` completions) and replayed only the `800-1199` slice of `sft-v7`.
`cfbench/build_datasets_modal.py` now takes `r5` execution passes at `sft_wc_min = 0.50` ranked
`(-wc, chars)` with `sft_per_problem = 3`, keeps the verified teacher rows, and replays **all** of
`sft-v7` through the same `val_200` near-duplicate exclusion the audit applies, so the six
sibling-variant rows `val_200` owns are dropped and every `800-1199` and clean `r1-r4` row is kept. The
`800-1199` index and its `datasets` download are gone.

| Artifact | Rows | Composition |
|---|---:|---|
| `ab_arm_wc.jsonl` | 864 | unchanged: 432 problems × 2, WC-ranked, mean selected score `0.5694` |
| `ab_arm_exec_only.jsonl` | 864 | unchanged: same problems, uniform random passes, seed `20261207` |
| `sft_sft-v8-onpolicy.jsonl` | **2,402** | `1,267` `r5` (`wc >= 0.50`) + `123` teacher + `1,012` clean `sft-v7` replay |

Gate 2 (`audit_data_modal.py`) on the rebuilt set: **PASS** against both `val_200` (200 problems) and
the held-out `test` split (56) — `0` exact prompt/problem/SHA-1 matches, `0` flagged 8-gram pairs,
`max_containment = 0.0`; `1,917` rows keep their in-fence comments/docstrings and `0` rows are missing a
fence. Artifacts: `contamination_audit_v8_val200.json`, `contamination_audit_v8_test56.json`.

### Step 3A — controlled WhiteCircle A/B (864 rows per arm, nothing else differs)

Same base, LoRA `q/k/v/o_proj`, `r=64`, `alpha=128`, `rslora`, `max_length=4096`, `lr=1e-5` cosine,
2 epochs, `212` steps, one `1x H200` each. Only the selection rule that produced the 864 rows differs.

| Arm | train loss | `val_200` (vLLM) | `test_56` (vLLM) | `no_code` | bands (vLLM test) |
|---|---:|---:|---:|---:|---|
| **WhiteCircle-ranked** | 0.1209 | `77.50% ± 0.71%` | `48.81% ± 0.84%` | **`38.10%`** | `91.11 / 36.67 / 50.00 / 17.65` |
| Exec-only (uniform random) | 0.1223 | **`79.83% ± 2.49%`** | `45.83% ± 0.84%` | `43.45%` | `93.33 / 33.33 / 45.24 / 11.76` |

On the judge-facing protocol the same two checkpoints separate further, in the WC arm's favour:

| Arm | `eval.py` `test_56` `2048` | seeds | `no_code` | mean toks |
|---|---|---:|---:|---:|
| **WhiteCircle-ranked** | **`53.57% ± 2.52%`** | `29/32/29` | `36.91%` | `1,440` |
| Exec-only (uniform random) | `48.81% ± 0.84%` | `27/28/27` | `38.69%` | `1,457` |

So the two splits disagree flatly: WC selection is `-2.33 pts` on `val_200` and `+2.98 pts` (vLLM) /
`+4.76 pts` (official `eval.py`) on `test_56`. Both are inside per-split noise at `n=56`, but the
official direction matches the `no_code` advantage (`5.35 pts` lower for the WC arm), and `val_200`'s
ordering is the outlier. The defensible claim: WC ranking buys concision and hard-band coverage, and the
official protocol agrees; the selection split does not reproduce it.

**Flagged for the participant.** The `53.57%` arm is a *higher* official number than the promoted
champion's `51.19%`, on `864` rows instead of `2,402`. The `1.33`-problem mean gap (`29/32/29` vs
`27/29/30`) is not separable at `n=56`. The result argues that the `r5` block should be *ranked* the way
the WC arm ranks it, which is a rebuild of `sft-v8`'s first 1,267 rows and a retrain — a decision for the
next session, not something to switch on this evidence. Artifacts: `ab_arm_wc_2048_eval_3seed.json`,
`ab_arm_exec_2048_eval_3seed.json`.

### Step 3D — `ab-arm-wc` closed out on the merged checkpoint, **not promoted**

Completed 2026-12-07. The `53.57%` was measured on the *unmerged* LoRA adapter
(`--adapter .../cfbench-ab-arm-wc/checkpoint-212`), so it needed a merged artifact to be a promotable
checkpoint. `cfbench/merge_ckpt_modal.py --tag sft-v8-wc-merged --adapters
/mnt/halo/checkpoints/cfbench-ab-arm-wc/checkpoint-212` wrote
`/mnt/halo/checkpoints/cfbench-sft-v8-wc-merged` (`Gemma4ForConditionalGeneration`, `AutoProcessor` loads,
`<|channel>thought\n<channel|>` tail, `115` adapted modules, `51.61 GB`, `25.4 s` load / `0.8 s` merge /
`48.9 s` save).

**Merged parity is exact.** Re-running official `eval.py` on the merged directory reproduces the adapter
number to the digit — `53.57% ± 2.52%` (`29/32/29`), `no_code 36.91%`, and identical per-seed mean tokens
(`1,456.6 / 1,410.2 / 1,454.3`) and per-band values. The adapter merge inside `eval.py` and
`merge_ckpt_modal.py` therefore agree, and the `53.57%` is a property of the checkpoint, not of the
harness.

| Protocol (`test_56`, seeds `42/43/44`) | Base | `sft-v7` Ep2 | `sft-v8` Ep2 | **`ab-arm-wc` Ep2** | Δ vs `sft-v8` |
|---|---:|---:|---:|---:|---:|
| `max_new_tokens=2048` | `35.71%` | `48.81%` | `51.19%` | **`53.57% ± 2.52%`** (`29/32/29`) | **`+2.38`** |
| `max_new_tokens=1536` | `34.52%` | `45.24%` | `42.86%` | `40.48% ± 1.68%` (`22/24/22`) | **`-2.38`** |
| GSM8K (`n=50`, greedy) | `96.0%` | `98.0%` | `96.0%` | **`94.0%`** (`47/50`) | **`-2.0`** |

`2048` bands: `97.78 / 40.00 / 57.14 / 19.61`, `no_code 36.91%`, `1,440` mean tokens — i.e. `-2.22 pts`
on `800–1199` (`44/45` seed-problem pairs vs `45/45`) and `+3.33 / +4.76 / +3.92` on `1200–1599 /
1600–1999 / 2000–2400` against the champion. `1536` bands: `91.11 / 30.00 / 33.33 / 7.84`,
`no_code 51.79%`, `1,224` mean tokens, equal on `800–1199` and worse on every band above it.

**Verdict: do not promote. `sft-v8-onpolicy` Ep2 (`51.19%`) stays champion.** The arm now has every
number it was missing, and it fails the general-capability floor (`94.0% < 96.0%`, three genuine misses
at `idx` `8/12/43` — `pred 4` vs gold `45` is an arithmetic error, not an extraction artifact). Its
`2048` gain and its `1536` loss are the same `2.38 pts`, and `800–1199` gives back a point, so the
checkpoint trades one budget for the other rather than raising the floor; with GSM8K also down, there is
no configuration in which it beats the champion across all three gates. Recorded rather than hidden: the
`864`-row WC-ranked arm is the best `2048` number this project has measured, and it is the evidence for
ranking the `r5` block on a rebuilt `2,402`-row set — a retrain, not a manifest switch. Artifacts:
`wc_merged_2048_eval_3seed.json`, `wc_merged_1536_eval_3seed.json`, `gsm8k_wc_merged.json`. Merged:
`/mnt/halo/checkpoints/cfbench-sft-v8-wc-merged`; recipe `/mnt/halo/configs/cfbench-ab-arm-wc.yaml`
(`train_sft_modal.py --prebuilt-dataset /mnt/halo/cfbench/ab_arm_wc.jsonl --tag ab-arm-wc --epochs 2`).

### Step 3B/3C — `sft-v8` sweep, val selection, soup

All runs on the `2,402`-row set; everything selected on `val_200` (vLLM, 3 seeds, `2048`).

| Run | Config | Ckpt | `val_200` | seeds |
|---|---|---|---:|---|
| run1 (anchor) | `lr 1e-5`, attention LoRA | Ep1 `295` | `78.50% ± 0.41%` | 158/157/156 |
| **run1 (anchor)** | `lr 1e-5`, attention LoRA | **Ep2 `590`** | **`79.67% ± 0.85%`** | 157/161/160 |
| run2 | `lr 2e-5` | Ep1 `295` | `75.83% ± 1.70%` | — |
| run2 | `lr 2e-5` | Ep2 `590` | `77.67% ± 1.03%` | 153/155/158 |
| run3 | `lr 7e-6` | Ep1 `295` | `77.67% ± 2.25%` | — |
| run3 | `lr 7e-6` | Ep2 `590` | `76.83% ± 0.85%` | 152/153/156 |
| soup A | run1 Ep1+Ep2 (`0.5/0.5`) | — | `78.17% ± 0.62%` | 155/158/156 |
| soup B | run1/run2/run3 Ep2 (`0.5/.25/.25`) | — | `78.17% ± 1.93%` | 151/160/157 |

- `lr 1e-5` is the local optimum here: `2e-5` (`-2.00 pts`) and `7e-6` (`-2.83 pts`) both lose to the
  anchor, and `2e-5` is already worse at Epoch 1.
- Neither soup beats the best single checkpoint, so **no soup ships**.
- The capacity run (`q/k/v/o + gate/up/down_proj`) is refused by design in this project: naming
  `gate_proj` / `down_proj` reaches Gemma 4's expert banks, so Halo injects native expert LoRA
  (`experts.gate_up_proj_lora_A`, `experts.down_proj_lora_A`; `1,949M / 7.02%` trainable of `27.76B`).
  That is a different artifact class needing a streaming merge, so it was stopped six minutes in and the
  third run was spent on the lower-LR direction instead. Recorded as finding 7.

### `cfbench/merge_ckpt_modal.py` (new)

Merges one LoRA checkpoint, or a weighted soup of several, as `W += (B @ A) * alpha / sqrt(r)` per
checkpoint in fp32 and cast back to bf16 — a soup averages the deltas exactly, with no SVD truncation.
It refuses to finish unless the output carries the `Gemma4ForConditionalGeneration` architecture, a
loading `AutoProcessor`, and the `<|channel>thought\n<channel|>` thinking-off tail.

Proved against the project's earlier tooling: re-merging `sft-v7` `checkpoint-250` and comparing it with
`cfbench-sft-v7-merged` gives **16/16 sampled adapted attention tensors bit-identical**
(`--verify-against`). A single-adapter merge takes `2.5 min` on one H200 (`37 s` load, `1.6 s` delta
application, `87 s` save, `51.6 GB` in 2 shards); a 3-way soup costs the same.

### Gate 3 — official `eval.py`, 3 seeds, `test_56`

| Protocol | Base | `sft-v7` Ep2 | **`sft-v8` Ep2** | Δ vs base | Δ vs `sft-v7` |
|---|---:|---:|---:|---:|---:|
| `max_new_tokens=2048` | `35.71% ± 1.46%` | `48.81% ± 3.04%` | **`51.19% ± 2.23%`** (`27/29/30`) | **`+15.48`** | **`+2.38`** |
| `max_new_tokens=1536` | `34.52% ± 0.84%` | `45.24% ± 3.67%` | `42.86% ± 2.91%` (`22/26/24`) | `+8.34` | **`-2.38`** |
| GSM8K (`n=50`, greedy) | `96.0%` | `98.0%` | `96.0%` | `0.0` | `-2.0` |

`2048` bands for the winner: `100.00 / 36.67 / 52.38 / 15.69`, `no_code 35.71%` (`1,455` mean tokens).
`1536` bands: `91.11 / 36.67 / 35.71 / 9.80`, `no_code 51.79%`.

**Verdict: promote `sft-v8-onpolicy` Ep2 (`checkpoint-590`).** It clears the Gate 3 bar (`48.81%` at
`2048`: `51.19%`, `+2.38 pts`), holds GSM8K at the `96.0%` floor, and has Gate 2 `PASS` on both splits.
The `1536` regression is recorded rather than hidden: `sft-v7` remains the correct pick if the budget is
`1536`, which is why both protocols stay in the manifest and in the leaderboard.

Artifacts: `sft_v8_ep2_2048_eval_3seed.json`, `sft_v8_ep2_eval_3seed.json`, `gsm8k_sft_v8.json`,
`fast_eval/{v8r1,v8r2,v8r3}-ep{1,2}_val200_2048_fast.json`, `fast_eval/{soupAB,soupLR}_val200_2048_fast.json`,
`fast_eval/ab-{wc,exec}_{val200,test}_2048_fast.json`. Merged: `/mnt/halo/checkpoints/cfbench-sft-v8-merged`.
Recipe: `cfbench/configs/cfbench-sft-v8-onpolicy.yaml`, rendered from `train_sft_modal.py --tag
sft-v8-run1` and identical to the `sft-v7` recipe except dataset and output dir (verified by diff).

The competing `ab-arm-wc` arm was then taken through the same three gates on its merged checkpoint
(Step 3D): `53.57% ± 2.52%` at `2048` (**`+2.38 pts`** over the champion, reproduced exactly on the
merged directory), `40.48% ± 1.68%` at `1536` (**`-2.38 pts`**), and GSM8K **`94.0%`** (`-2.0 pts`, below
the floor). It clears the `2048` bar and fails general non-regression, so **`sft-v8` keeps the title**.
Artifacts: `wc_merged_2048_eval_3seed.json`, `wc_merged_1536_eval_3seed.json`, `gsm8k_wc_merged.json`;
merged `/mnt/halo/checkpoints/cfbench-sft-v8-wc-merged`.

---

## Phase 5 → Baseten blocked, writeup, trajectories, docs

Completed 2026-12-08. No number here is estimated: the permission errors were observed live, and the archive measurements are byte counts.

### Baseten deployment (blocked at account permissions, 0 GPU consumed)

- Credentials: `baseten-secret` (`BASETEN_API_KEY`) on Modal; no key is written to any file.
- Readable: `GET /v1/organizations/me` → org `DevGwardo` (`BnE3bZq`); `GET /v1/teams` → `DevGwardo` (`31vg213`); `GET /v1/models` → `{"models": []}`.
- Denied with `403 PERMISSION_DENIED: Authorization error`: `GET /v1/instance_types`, `GET /v1/instance_type_prices`, `GET /v1/secrets`, `POST /v1/secrets`.
- A minimal CLI push was attempted to separate "no quota" from "no permission": Baseten CLI `v1.10.0` (Linux binary) in a Modal container, a public `Qwen/Qwen2.5-0.5B-Instruct` vLLM Truss on one L4. It fails before scheduling:
  `prepare model upload: baseten API error (HTTP 403): {"code": "PERMISSION_DENIED", "message": "You do not have permission to manage models in this team."}`
- Consequence: **no deployment, no endpoint URL, no smoke test**. `baseten` stays out of `partner_tracks` / `partner.used`; the writeup's live tester ships with verified pre-loaded outputs and a client-side endpoint/key form. To unblock, the team needs a key with model-management permission (and secret-creation permission for the private weights auth).
- Nothing was faked or pre-filled: the merged checkpoint was not staged to Hugging Face, because a private-weights deployment cannot exist without the denied secret.

### Interactive writeup (`cfbench/writeup_explorer.html`)

- Rebuilt as a self-contained page (inline CSS/JS, no external dependencies) around the Phase 4 results: the `sft-v8` champion at `2048` and the `1536` trade-off, the monotonic STaR ladder, the `sft-v5` vs `sft-v6` scratchpad proof, the three offline-GRPO negatives, the `val_200` + vLLM Gate 1 harness table, the controlled WhiteCircle A/B with the honest non-promotion of `ab-arm-wc`, and the Track 2 cross-architecture summary (`gpt-oss-20b` + the Inkling Gate 4 failure).
- Interactive: protocol toggle (`2048`/`1536`), overall/band chart modes, run spotlighting, tooltips, light/dark theme, and a **Base vs fine-tuned tester** with pre-loaded real completions plus a live OpenAI-compatible endpoint form. The API key field is client-side only: nothing is embedded, stored or logged.
- Verified: JS parses (`node --check`), and a headless Chromium QA run (Playwright via the `qa` tool) over HTTP confirms the bar chart, scatter, ladder, table and the `2048`→`1536` toggle all render with **no console errors and no failed network requests**.

### Agent trajectories (`trajectories.tar.gz`)

- **17 files** (16 session JSONL + README): 14 T3 Code threads from `statev2.sqlite` (the White Circle Halo main thread, its two continuation threads including this Phase 5 session, and 11 delegated-task threads from Antigravity / Mistral Vibe / OpenCode / DeepSeek) + 2 OpenCode sessions from `opencode.db`.
- Compact export: header, user/assistant messages, reasoning summaries and tool calls with truncated inputs/outputs. Encrypted reasoning blobs and bookkeeping are dropped.
- Redaction: credential prefix families (`hf_`, `b10_`, `wc-`, `fc-`, `sk-`, `ak-`, `as-`, `nvapi-`, `v1.`, GitHub/GitLab/AWS/GCP/Slack/Stripe), bearer headers, private-key blocks, key/token/password assignments and e-mail addresses. The public Halo base-commit SHA is also replaced, because trufflehog's Circle detector reads any 40-hex string as a key.
- `trufflehog filesystem` on the staged directory: **0 findings** (the only earlier hits were the two base-commit false positives). Independent regex verification pass: **0 matches**.
- Archive: **`trajectories.tar.gz` 427,452 bytes** (< 10 MB, committed directly), **17 files**, extract-and-compare verified with **0 hash mismatches**.

### Manifest & docs

- `competition/submission.yaml`: `nebius` and `firecrawl` added to `partner_tracks`; `partner.used` names Nebius Token Factory and Firecrawl; `agents` gains `{name: "OpenCode", model: "SubQ Savant 1.4 Free"}`; `trajectories: ["trajectories.tar.gz"]`; `final_review` stays **`false`**; `writeup` stays empty until the page is hosted.
- This file and `competition/SUBMISSION.md` carry the same Phase 5 facts.

---

## Pre-Submission Compliance Checklist

- [x] **Eval Output Path:** `cfbench/eval.py` defaults `--out` to `/tmp/cfbench_eval_results.json`.
- [x] **Reproducible Training Defaults & YAML Recipe:** `cfbench/train_sft_modal.py` renders `cfbench/configs/cfbench-sft-v8-onpolicy.yaml` — byte-identical to the `sft-v7` recipe except dataset and output dir — and its `--prebuilt-dataset` path trains on a `build_datasets_modal.py` set unchanged.
- [x] **Contamination Audit:** `PASS` against both `val_200` and `test_56` (`0` exact, `0` near-duplicates, `max_containment = 0.0` on all `2,402` rows).
- [x] **General Non-Regression Audit:** GSM8K at the floor — Base `96.0%` (`48/50`) → `sft-v8-merged` `96.0%` (`48/50`), i.e. `2.0 pts` below `sft-v7`'s `98.0%` but unchanged from Base.
- [x] **Acknowledgment & Private Push:** Confirmed `@DevvGwardo, 2026-12-06`; pushed to private `origin/work`.
- [x] **Agent Trajectories:** `trajectories.tar.gz` (17 files, 427,452 bytes), `trufflehog` 0 findings, regex pass 0 matches, extract-and-hash verified.
- [x] **Interactive Writeup Source:** `cfbench/writeup_explorer.html` rebuilt through Phase 4 and self-contained; hosting on Lovable/HF Space is still pending.
- [ ] **Baseten (blocked):** key cannot manage models in the team (`HTTP 403`); no compute consumed, no endpoint. Needs a key with model-management permission.
- [x] **Public HuggingFace Repos:** `DevGwardo/gemma-4-26b-a4b-cfbench` & `DevGwardo/halo-cfbench-gemma4-dataset` live public, still holding the `sft-v7` artifacts. The `sft-v8` upload is **not** published: that is the participant's call.
- [ ] **Final Submission Steps (before Dec 13, 11:59 PM PT / Dec 14, 7:59 AM UTC):**
  - Publish `sft-v8-onpolicy` Ep2 to `DevGwardo/gemma-4-26b-a4b-cfbench` and the 2,402-row set to the dataset repo, on the participant's word (`cfbench/publish_hf_modal.py`).
  - Host updated `cfbench/writeup_explorer.html` on Lovable / HF Space → set `writeup`.
  - Post on X linking writeup → set `finetune.post`.
  - Flip `final_review: true` and push final commit to `public` fork (`git push public work`).
  - Optional second-track hedge: `ft-inkling` on `thinkingmachines/Inkling-2-Mini` (`1× H200`, Day-1 gate probe on branch `ft-inkling`) — **chosen 2026-12-07**, subject to Gate 4 throughput.
  - **Credit posture (2026-12-07):** low — one `1× H200` job at a time, smallest fan-out (`k=8`), no `4×`/`8×` multi-GPU runs, no Baseten deploy (so `baseten` stays out of `partner_tracks`) — the Phase 5 Baseten attempt was blocked by account permissions, not skipped ([Phase 5](#phase-5--baseten-blocked-writeup-trajectories-docs)).
