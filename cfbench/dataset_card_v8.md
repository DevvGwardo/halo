---
tags:
  - halo
  - gemma-4
  - codeforces
  - grpo
  - whitecircle
---

# CFBench Codeforces dataset for Gemma 4 26B-A4B-it

Post-training data for `google/gemma-4-26B-A4B-it` on Codeforces-style competitive
programming problems, produced in two stages:

1. **Iterative on-policy STaR compact-reasoning SFT (stage 1).** Execution-verified,
   concise Gemma 4 trajectories plus hard-band teacher solutions, replayed across rounds.
2. **WhiteCircle-scored Offline GRPO (stage 2).** Rollouts scored against the
   WhiteCircle policies in `whitecircle_policies.json`, formatted as offline GRPO groups.

Submitted to the **White Circle Halo Competition** (post-training track `ft-gemma`).

## Files

| file | rows |
|---|---:|
| `sft_sft-v8-onpolicy.jsonl` (final submission SFT set) | 2402 |
| `sft_sft-v7-onpolicy.jsonl` | 1018 |
| `grpo_r3_wc.jsonl` | 163 |
| `grpo_r4_wc.jsonl` | 148 |
| `whitecircle_policies.json` | policies used for scoring |
| `contamination_audit_v7.json` | v7 contamination audit (PASS: 0 exact, 0 8-gram near-duplicates) |
| `contamination_audit_v8_test56.json`, `contamination_audit_v8_val200.json` | v8 audits vs the held-out test split and the selection split (PASS) |
| `contamination_audit_arm_wc_test56.json`, `contamination_audit_arm_wc_val200.json` | WC-arm audits (PASS) |
| `README.md` | this card |

`sft_sft-v8-onpolicy.jsonl` is the 2,402-row `sft-v8-onpolicy` set: 1,267 on-policy
Gemma 4 completions that passed execution at full test depth and cleared the WhiteCircle
policy floor of 0.50 (top 3 per problem, ranked by score then length, scratchpad intact),
123 verified hard-band 1600-2400 teacher solutions, and the full clean 1,012-row
`sft-v7` replay so earlier rounds are not trained away.

## Final verified results (56 unseen chronological Codeforces test problems, 800-2400, T=0.6, seeds=42,43,44)

### Symmetric `max_new_tokens=2048` (Primary Headline)

| Run | Pass rate (3-seed mean ± std) | No-code | Mean toks | 800-1199 | 1200-1599 | 1600-1999 | 2000-2400 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`google/gemma-4-26B-A4B-it`) | 35.71% ± 1.46% | 60.12% | 1659 | 91.11% | 30.00% | 23.81% | 0.00% |
| **`sft-v8-onpolicy` Ep2 (`checkpoint-590`, winner)** | **51.19% ± 2.23%** | **35.71%** | **1455** | **100.00%** | **36.67%** | **52.38%** | **15.69%** |
| WC-ranked A/B arm, merged (not promoted) | 53.57% ± 2.52% | 36.91% | 1440 | 97.78% | 40.00% | 57.14% | 19.61% |

### Compact-Budget `max_new_tokens=1536`

| Run | Pass rate (3-seed mean ± std) | No-code | Mean toks | 800-1199 | 1200-1599 | 1600-1999 | 2000-2400 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`google/gemma-4-26B-A4B-it`) | 34.52% ± 0.84% | 63.10% | 1288 | 88.89% | 30.00% | 21.43% | 0.00% |
| **`sft-v8-onpolicy` Ep2 (`checkpoint-590`, winner)** | **42.86% ± 2.91%** | **51.79%** | **1244** | **91.11%** | **36.67%** | **35.71%** | **9.80%** |
| WC-ranked A/B arm, merged (not promoted) | 40.48% ± 1.68% | 51.79% | 1224 | 91.11% | 30.00% | 33.33% | 7.84% |

Winner vs base: **51.19% ± 2.23%** vs **35.71% ± 1.46%** (**+15.48 pts** at `max_new_tokens=2048`; 27/56, 29/56, 30/56 on seeds 42, 43, 44) and **42.86% ± 2.91%** vs **34.52% ± 0.84%** (**+8.34 pts** at `max_new_tokens=1536`).
GSM8K general non-regression (`test`, `n=50`, greedy): **96.0%** (48/50) at `max_new_tokens=512`, equal to Base, and **98.0%** (49/50) at `max_new_tokens=1024`. The WC-ranked arm scores **94.0%** (47/50) at 512, **98.0%** (49/50) at 1024 (`n=50`) and **97.5%** (195/200) at 1024 (`n=200`).
Contamination audit: **PASS** (0 exact matches, 0 8-gram near-duplicates, `max_containment=0.0`).
Training: LoRA `r=64`, `lora_alpha=128`, `use_rslora=true` on `q/k/v/o_proj`, lr=1e-5 cosine, max_length=4096, 2 epochs, 590 steps.

## Why the WC-ranked arm is not promoted

`sft-v8` ranks higher on the local `val_200` selection split (79.67% vs 77.50%), the WC arm loses 2.38 pts at the 1536-token budget, and the +2.38-pt 2048 difference is inside the arms' combined spread (±2.52 vs ±2.23). GSM8K does not separate them at `max_new_tokens=1024`; the 94.0% figure is at the 512-token protocol on which the 96.0% base floor was measured.

## Evaluation (3 seeds unless noted)

- `base_eval_3seed.json`, `base_2048_eval_3seed.json`
- `r1_eval_3seed.json`, `r2_wc_eval_3seed.json`, `r3_wc_grpo_ep1_eval_3seed.json`, `r3_wc_grpo_ep2_eval_3seed.json`
- `sft_v1_eval_3seed.json` … `sft_v6_ep2_eval_3seed.json`, `sft_v6_2048_eval_3seed.json`
- `sft_v7_ep1_eval_3seed.json`, `sft_v7_ep2_eval_3seed.json`, `sft_v7_ep2_2048_eval_3seed.json`
- `sft_v8_ep2_eval_3seed.json` (1536), `sft_v8_ep2_2048_eval_3seed.json` (2048)
- `wc_merged_1536_eval_3seed.json`, `wc_merged_2048_eval_3seed.json`
- `hf_public_repro_eval_3seed.json`
- `gsm8k_base.json`, `gsm8k_sft_v4.json`, `gsm8k_sft_v6.json`, `gsm8k_sft_v7.json`, `gsm8k_sft_v8.json`, `gsm8k_sft_v8_1024.json`, `gsm8k_wc_merged.json`, `gsm8k_wc_merged_1024.json`, `gsm8k_wc_merged_1024_n200.json`
