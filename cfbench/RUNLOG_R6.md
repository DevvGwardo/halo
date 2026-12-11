# Run log — Qwen3-1.7B round 6: Gemma-4 teacher distillation (Brev `zaya-test`, 1× H200 SXM)

> **Status.** **Gate FAILED.** Neither epoch of Gemma-4 26B teacher distillation cleared the
> replacement gate (`>= 12.5%` pass rate, `<= 3.57%` `no_code`, `>= 70%` GSM8K), so the submitted
> checkpoint `DevGwardo/qwen3-1.7b-cfbench` remains unchanged and nothing was published to
> Hugging Face or pushed to `DevvGwardo/halo`.

Every Codeforces evaluation below uses `cfbench/eval.py` on the 56 held-out problems of
`open-r1/codeforces` (verifiable, test split), `max_new_tokens=2048`, `temperature=0.6`,
`top_p=0.95`, `enable_thinking=false`, `max_tests=20`, **seeds 42–46** (5 seeds), `batch_size=56`.

## Dataset & Contamination Audit

- **Source:** `DevGwardo/halo-cfbench-gemma4-dataset` (`sft_sft-v8-onpolicy.jsonl`, 2,402 rows from
  our 51.19% Gemma 4 26B champion `DevGwardo/gemma-4-26b-a4b-cfbench`).
- **Builder:** `cfbench/build_qwen3_distill.py` — excluded test split hashes, verified Python
  fenced code block, enforced `<= 2048` answer tokens and `<= 4096` total sequence tokens under
  `Qwen/Qwen3-1.7B` (`enable_thinking=false`), and deduplicated to at most 2 shortest unique
  completions per problem.
- **Output:** `/data/sft_qwen3_distill.jsonl` — **1,999 rows** from **1,567 unique problems**
  (`9,779,262` bytes / `9.326 MB`; `skipped_test=0`, `skipped_no_fence=0`, `skipped_answer_len=0`,
  `skipped_seq_len=0`).
- **Contamination audit (`cfbench/audit_data_brev.py`):** **PASS** — `0` exact matches against
  `test_56`, `max_containment=0.495` (`< 0.50`).

## SFT Training

- **Config:** `cfbench/configs/cfbench-qwen3-1.7b-distill-sft.yaml` (all-linear LoRA `r=32`,
  `lora_alpha=64`, `use_rslora=true`, `q/k/v/o/gate/up/down_proj`, `lr=1.5e-5` cosine,
  `max_length=4096`, `2.0` epochs, `per_device_train_batch_size=2`, `gradient_accumulation_steps=4`).
- **Run:** `490` steps in `469.8s` (`train_loss=0.6023`, epoch-2 `mean_token_accuracy=0.8431`).
- **Merged checkpoints:** `checkpoint-245` → `/data/models/qwen3-1.7b-distill-ep1`,
  `checkpoint-490` → `/data/models/qwen3-1.7b-distill-ep2`.

## Results (5 seeds: 42–46)

| arm | pass rate % | ± | no_code % | 800–1199 | 1200–1599 | 1600–1999 | 2000–2400 | GSM8K (`n=50`) |
|---|---|---|---|---|---|---|---|---|
| base `Qwen/Qwen3-1.7B` (from `RUNLOG_R5.md`) | 10.35 | 0.71 | 8.21 | 21.33 | 8.00 | 5.71 | 5.88 | 70.0% (35/50) |
| champion `DevGwardo/qwen3-1.7b-cfbench` (from `RUNLOG_R5.md`) | 10.00 | 2.14 | 3.57 | 20.00 | 8.00 | 5.71 | 5.88 | 70.0% (35/50) |
| `qwen3-1.7b-distill-ep1` (245 steps) | 7.14 | 1.13 | 18.93 | 20.00 | 10.00 | 0.00 | 0.00 | — |
| `qwen3-1.7b-distill-ep2` (490 steps) | 8.57 | 1.34 | 15.36 | 25.33 | 8.00 | 0.00 | 1.18 | 76.0% (38/50) |

Per-seed Codeforces pass rates (`42,43,44,45,46`):
- `qwen3-1.7b-distill-ep1`: `7.14%, 8.93%, 7.14%, 5.36%, 7.14%` (`4, 5, 4, 3, 4 / 56`),
  `no_code`: `19.64%, 16.07%, 16.07%, 19.64%, 23.21%`, `mean_toks`: `1057.5, 1072.3, 1019.3, 1140.6, 1079.4`.
- `qwen3-1.7b-distill-ep2`: `7.14%, 10.71%, 8.93%, 7.14%, 8.93%` (`4, 6, 5, 4, 5 / 56`),
  `no_code`: `14.29%, 8.93%, 16.07%, 17.86%, 19.64%`, `mean_toks`: `973.1, 982.1, 1017.2, 1143.1, 1106.1`.

## Gate & Follow-up Decisions

- **Offline GRPO (Step B.5):** Skipped because the better SFT epoch (`ep2` at `8.57%`) was below
  the `12.0%` threshold.
- **Gate Check (Step C):**
  - Pass rate `>= 12.5%`: **FAIL** (`8.57%` vs `12.5%` bar).
  - `no_code <= 3.57%`: **FAIL** (`15.36%` vs `3.57%` bar). Distilling from Gemma 4 26B shifted
    generation length upward (`mean_toks` ~973–1143), causing higher truncation without code.
  - GSM8K `n=50 >= 70%`: **PASS** (`76.0%`, `38/50` in `48.9s`).
- **Verdict:** Keep `DevGwardo/qwen3-1.7b-cfbench` as the submitted checkpoint.
