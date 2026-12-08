# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal, white-circle, openrouter, nebius, firecrawl
- Team lead: @DevvGwardo
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained `google/gemma-4-26B-A4B-it` with WhiteCircle Halo 1.3.0 using four rounds of iterative on-policy STaR compact-reasoning SFT, scaled to **2,402 examples** (`sft-v8-onpolicy` Epoch 2, `checkpoint-590`): 1,267 on-policy Gemma 4 completions that passed execution at full test depth and cleared the WhiteCircle policy floor of `0.50` (top 3 per problem, ranked by score then length, scratchpad intact), 123 verified hard-band `1600–2400` teacher solutions, and the full clean 1,012-row `sft-v7` replay so earlier rounds are not trained away. LoRA `r=64`, `lora_alpha=128`, `use_rslora=true` on `q/k/v/o_proj`, `lr=1e-5` cosine, `max_length=4096`, 2 epochs, 590 steps, 22 minutes on one H200. Training data and eval logs are public at `DevGwardo/halo-cfbench-gemma4-dataset`.

A controlled A/B on 864 rows per arm showed what WhiteCircle ranking buys. On the judge-facing protocol the ranked arm reached **`53.57% ± 2.52%`** (`29/32/29`, `no_code 36.91%`) against the uniform-random execution arm's `48.81% ± 0.84%` (`27/28/27`, `no_code 38.69%`), i.e. **+4.76 pts** for ranking the same rows. That arm is a higher official number than the promoted 2,402-row champion, so it was merged and taken through the full gate rather than left as a bare number: on the merged checkpoint it reproduces `53.57% ± 2.52%` exactly, but it falls to **`40.48% ± 1.68%`** (`22/24/22`) at 1536 tokens and to **`94.0%`** (`47/50`) on GSM8K at the 512-token protocol on which the base floor was set (it is `98.0%` at n=50 and `97.5%` at n=200 with 1024 tokens). It also ranks below `sft-v8` on the `val_200` selection split (`77.50%` vs `79.67%`), and its 2048 edge sits inside the two arms' combined spread. It is therefore recorded as a measured, rejected challenger and the fully evaluated 2,402-row configuration stays promoted. The local selection split reverses the ordering (`77.50%` vs `79.83%`), which is why selection is treated as a checkpoint-ranking tool and not as evidence about data quality. Learning-rate was the sensitive knob at this data size (`1e-5` `79.67%`, `2e-5` `77.67%`, `7e-6` `76.83%` on the selection split) and neither checkpoint soup (`78.17%`) beat the best single checkpoint, so no soup ships. Contamination was audited against both the selection split and the held-out test set: `PASS`, 0 exact matches, 0 8-gram near-duplicates, `max_containment = 0.0`. GSM8K general-capability non-regression (`test`, `n=50`, greedy) is `96.0%`, equal to the base model.

Modal ran all training, rollout and evaluation compute; WhiteCircle Halo ran training and policy scoring across `r2`/`r3`/`r4`/`r5`; OpenRouter and Mistral supplied hard-band compact-plan teachers; Nebius Token Factory supplied hint-conditioned solves on zero-pass hard problems (14 attempts, 4 conversions); Firecrawl fetched Codeforces editorials for the misses (23 requests); Hugging Face Spaces hosts the interactive writeup at `https://huggingface.co/spaces/DevGwardo/halo-cfbench-writeup`. Baseten was attempted for the live writeup tester, but the available key cannot manage models in the team (`HTTP 403`), so no Baseten compute was used. Agent session trajectories are submitted as `trajectories.tar.gz` (16 sessions, secret-scanned).

## Result

Held-out Codeforces pass rate (percent) on 56 unseen chronological test problems (`800–2400`, `temperature=0.6`, `top_p=0.95`, `seeds=42,43,44`, repeats 3), measured with the judge-facing `cfbench/eval.py`:
- **Primary (`max_new_tokens=2048`, symmetric):** Base **35.71% ± 1.46%** → Winner **51.19% ± 2.23%** (**+15.48 pts**; `27/56`, `29/56`, `30/56`; `no_code` `60.12% → 35.71%`).
  - `800–1199`: `91.11%` → **`100.00%`** (all 3 seeds)
  - `1200–1599`: `30.00%` → **`36.67%`**
  - `1600–1999`: `23.81%` → **`52.38%`**
  - `2000–2400`: `0.00%` → **`15.69%`**
- **Compact budget (`max_new_tokens=1536`, symmetric):** Base **34.52% ± 0.84%** → Winner **42.86% ± 2.91%**. This is **2.38 pts below** the previous 1,018-row champion (`sft-v7-onpolicy`, `45.24% ± 3.67%`): the scaled set buys hard-band coverage at the cost of the tightest budget, and we report it rather than hide it.

## How to reproduce

```bash
python3 cfbench/eval.py --model DevGwardo/gemma-4-26b-a4b-cfbench --max-new-tokens 2048 --seeds 42,43,44 --temperature 0.6 --batch-size 8
```

Substitute `--model google/gemma-4-26B-A4B-it` for the base model. Runs on 1 GPU (`H200`); 39 minutes. Training: `cfbench/configs/cfbench-sft-v8-onpolicy.yaml` via `modal run cfbench/train_sft_modal.py --prebuilt-dataset /mnt/halo/cfbench/sft_sft-v8-onpolicy.jsonl --tag sft-v8-onpolicy --epochs 2 --lr 1e-5`.

## What it builds on

- google/gemma-4-26B-A4B-it
- open-r1/codeforces
- WhiteCircle Halo 1.3.0

## Limits

At `max_new_tokens=1536` the champion is `42.86% ± 2.91%` against `sft-v7-onpolicy`'s `45.24% ± 3.67%` (`-2.38 pts`), so the gain is specific to the 2048 budget, where `no_code` is still `35.71%`. GSM8K drops 2.0 pts from `sft-v7` (`98.0%`) back to the base `96.0%`. The 864-row WhiteCircle-ranked arm that leads on the 2048 protocol was merged and fully gated as well, and it is the sharper warning: `53.57%` at 2048, but `40.48%` at 1536 and `94.0%` on GSM8K, so a higher headline number on one budget can still come with a worse floor, which is why it was not promoted. The `2000–2400` band is still the hardest at `15.69%`, up from `9.80%`. Checkpoint selection ran only on the local `val_200` split, whose mid bands sit near ceiling: it ranks checkpoints within about 1 pt, so the 2 pt spread of the learning-rate sweep is only partly separable from noise. Training data was generated by earlier checkpoints of this same project, so `sft-v8` inherits their distribution, and nothing here tests a second base model or a different problem source. The public HuggingFace model repository `DevGwardo/gemma-4-26b-a4b-cfbench` now holds the `sft-v8` merged weights, and the dataset repository `DevGwardo/halo-cfbench-gemma4-dataset` holds `sft_sft-v8-onpolicy.jsonl` with the v8 evaluation files.

## Acknowledgment

- Rules read and accepted by: @DevvGwardo, 2026-12-06
