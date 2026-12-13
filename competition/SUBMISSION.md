# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-1.7B`
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: `modal`, `white-circle`
- Team lead: `@DevvGwardo`
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why

After establishing in Rounds 1–7 (`RUNLOG_R5.md`–`RUNLOG_R7.md`) that `Qwen/Qwen3-1.7B` without thinking sits at a ~10% capacity floor on Codeforces, we pivoted `ft-hf` to **pure on-policy two-stage post-training on GSM8K** (`openai/gsm8k`, `main` train split minus 500 dev rows and 4 13-word-gram near-matches with test):

1. **Why on-policy matters (ablation):** Off-policy full-FT SFT on GSM8K's terse human-written answers (`build_gsm8k_sft.py`) overwrote Qwen3's native step-by-step CoT and dropped 3-seed test accuracy from `77.41%` to `62.62%` (`-14.78 pts`).
2. **Stage 1 — On-Policy Goldilocks STaR LoRA SFT:** Sampled `k=4` completions from `Qwen/Qwen3-1.7B` across 3,500 clean train prompts (`build_gsm8k_onpolicy.py`), keeping 1,569 passing completions (all 745 frontier Goldilocks problems with 1–3/4 passes + 824 all-pass replay rows). Epoch 1 improved dev (`n=500`) from `81.20%` to `83.80%` and full test (`n=1319`, 3 seeds) from `77.41%` to `78.52%` (`+1.11 pts`).
3. **Stage 2 — Length-Matched On-Policy DPO:** Sampled `k=4` from Stage 1 across 3,469 disjoint clean train prompts (`build_gsm8k_dpo.py`), building 700 `(chosen=shortest pass, rejected=closest-length fail)` pairs. One epoch of Halo LoRA DPO (`beta=0.1`, `lr=5e-6`) lifted dev accuracy to `87.20%` (`+3.40 pts` over Stage 1) and full test accuracy to **`81.70%`** (`+4.30 pts` over base).

The submitted checkpoint is `DevGwardo/qwen3-1.7b-gsm8k-halo`.

## Result

Full `openai/gsm8k` (`main`, `test` split, **1,319 problems**), `max_new_tokens=1024`, `temperature=0.6`, `top_p=0.95`, `enable_thinking=false`, **seeds 42–44**, 1× H200 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:

| | base `Qwen/Qwen3-1.7B` | submitted (`DevGwardo/qwen3-1.7b-gsm8k-halo`) |
|---|---|---|
| GSM8K test 3-seed (`T=0.6`, `n=1319`) | 77.41% | **81.70%** (**+4.30 pts**, 95% CI `+2.80 to +5.79`) |
| Per-seed accuracy (`42, 43, 44`) | 76.65%, 77.86%, 77.71% | **81.43%, 81.50%, 82.18%** |
| GSM8K test greedy (`T=0.0`, `n=1319`) | 77.41% (1021/1319) | **81.58%** (1076/1319, **+4.17 pts**) |
| GSM8K dev greedy (`n=500`) | 81.20% | **87.20%** (+6.00 pts) |
| Truncation rate (3-seed) | 4.12% | **1.84%** (−2.28 pts) |
| `google/IFEval` strict (`n=404`, greedy) | 67.08% | **67.57%** (+0.50 pts, non-regression) |
| `google/IFEval` loose (`n=404`, greedy) | 71.78% | **72.77%** (+0.99 pts) |

## How to reproduce

```bash
python3 cfbench/eval_gsm8k.py --models Qwen/Qwen3-1.7B DevGwardo/qwen3-1.7b-gsm8k-halo \
  --seeds 42,43,44 --temperature 0.6 --batch-size 128 --out /tmp/gsm8k_eval.json
```

Runs on 1× H200 in ~14 minutes (both models) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
Training reproduces with `cfbench/build_gsm8k_onpolicy.py`, `scripts/training/sft.py cfbench/configs/cfbench-qwen3-1.7b-gsm8k-onpolicy.yaml`, `cfbench/build_gsm8k_dpo.py`, and `scripts/training/preference/dpo.py cfbench/configs/cfbench-qwen3-1.7b-gsm8k-dpo.yaml`. Full logs in `cfbench/RUNLOG_R8.md`.

## What builds on

- `Qwen/Qwen3-1.7B`
- `openai/gsm8k`
- `WhiteCircle Halo 1.3.0`

## Limits

Evaluated with `enable_thinking=false` and `max_new_tokens=1024`. Prior Codeforces rounds (`RUNLOG_R5.md`–`RUNLOG_R7.md`) and negative Round 8 ablations (`RUNLOG_R8.md`) are preserved in the repository for transparency.

## Acknowledgment

- Rules read and accepted by: `@DevvGwardo`, 2026-12-06
