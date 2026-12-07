# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal, white-circle, openrouter, lovable
- Team lead: @DevvGwardo
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained `google/gemma-4-26B-A4B-it` with WhiteCircle Halo 1.3.0 using three rounds of iterative on-policy STaR compact-reasoning SFT (`sft-v7-onpolicy` Epoch 2, `checkpoint-250`, 1,018 examples = 904 intact native Gemma 4 concise passing trajectories across `r4 + r3 + r2 + r1 + grpo_r3_wc + grpo_r2_wc` with `r4` verified at full 20-test depth + 114 hard-band 1600-2400 Mistral/OpenRouter compact-plan teachers; LoRA `r=64`, `lora_alpha=128`, `use_rslora=true` on `q/k/v/o_proj`, `lr=1e-5` cosine, `max_length=4096`, 2 epochs), published publicly as `DevGwardo/gemma-4-26b-a4b-cfbench` with full training data and eval logs at `DevGwardo/halo-cfbench-gemma4-dataset`.

Controlled ablations established why this works: (1) on identical 798 rows, AST-stripping in-fence comments/docstrings (`sft-v5`) collapsed pass rate to 31.55% while preserving Gemma 4's native in-fence scratchpad (`sft-v6`) reached 41.07% (+9.52 pts); (2) three Offline GRPO ablations (`r1` 29.17%, `r2-wc` 32.74%, `r3-wc-grpo` 34.52%/33.33%) regressed under off-policy negative gradients, whereas iterative on-policy STaR SFT climbed monotonically every round (`34.52% → 38.10% → 39.29% → 41.07% → 45.24%` at 1536 tokens, and `35.71% → 47.02% → 48.81%` at 2048 tokens). Contamination audit passed with 0 exact matches and 0 8-gram near-duplicates (`max_containment = 0.0`). GSM8K general-capability non-regression (`test`, `n=50`, greedy) improved from 96.0% (48/50) to 98.0% (49/50).

Modal ran all training, rollout, and evaluation compute; WhiteCircle Halo ran training and policy scoring across `r2`/`r3`/`r4`; OpenRouter and Mistral supplied hard-band compact-plan teachers; Lovable hosts the interactive writeup.

## Result

Held-out Codeforces pass rate (percent) on 56 unseen chronological test problems (`800–2400`, `temperature=0.6`, `top_p=0.95`, `seeds=42,43,44`, `batch-size=8`, repeats 3):
- **Primary (`max_new_tokens=2048`, symmetric):** Base **35.71% ± 1.46%** → Winner **48.81% ± 3.04%** (**+13.10 pts**; `25/56`, `29/56`, `28/56`; `no_code` `60.12% → 39.29%`).
  - `800–1199`: `91.11%` → **`100.00%`** (`15/15` on all 3 seeds)
  - `1200–1599`: `30.00%` → **`33.33%`**
  - `1600–1999`: `23.81%` → **`52.38%`** (`+28.57 pts`)
  - `2000–2400`: `0.00%` → **`9.80%`**
- **Compact budget (`max_new_tokens=1536`, symmetric):** Base **34.52% ± 0.84%** → Winner **45.24% ± 3.67%** (**+10.72 pts**; `no_code` `63.10% → 49.41%`).

## How to reproduce

```bash
python3 cfbench/eval.py --model DevGwardo/gemma-4-26b-a4b-cfbench --max-new-tokens 2048 --seeds 42,43,44 --temperature 0.6 --batch-size 8
```

Substitute `--model google/gemma-4-26B-A4B-it` for the base model. Runs on 1 GPU (`H200`); 39 minutes.

## What it builds on

- google/gemma-4-26B-A4B-it
- open-r1/codeforces
- WhiteCircle Halo 1.3.0

## Limits

The `2000–2400` band remains hardest at `9.80%` despite improving from `0.00%`. Truncation is still `39.29%` `no_code` at `max_new_tokens=2048` (vs `60.12%` base), so remaining hard-band errors are primarily incomplete reasoning rather than wrong code. Single base model and single 56-problem held-out set (`800–2400`), so per-band estimates carry wider variance than the `±3.04 pt` overall 3-seed spread.

## Acknowledgment

- Rules read and accepted by: @DevvGwardo, 2026-12-06
