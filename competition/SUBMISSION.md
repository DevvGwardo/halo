# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal, white-circle, openrouter, lovable
- Team lead: @DevvGwardo
- Branch of the public fork that holds the final code: (to be set on push)

## What changed and why

We post-trained google/gemma-4-26B-A4B-it with sft-v6-onpolicy Epoch 1 (checkpoint-98, 798 examples = 684 intact native Gemma 4 concise passing trajectories across r3 + r2 + r1 + grpo_r2_wc including 72 in the 2000-2400 band + 114 hard-band 1600-2400 Mistral/OpenRouter compact-plan teachers, LoRA r=64, lora_alpha=128, use_rslora=true on q/k/v/o_proj, lr=1e-5 cosine, max_length=3072, 2 epochs), published as DevGwardo/gemma-4-26b-a4b-cfbench with training data at DevGwardo/halo-cfbench-gemma4-dataset. Epoch 2 (checkpoint-196) reached 40.48% ± 5.12%, and Epoch 1 delivered the best result. A contamination audit passed with 0 exact matches and 0 8-gram near-duplicates (max_containment 0.0). On-policy compact reasoning keeps generations in the sweet spot: long enough to plan, short enough to emit complete code, instead of truncating or under-reasoning. Modal ran training and eval compute, WhiteCircle Halo scored and shaped traces, OpenRouter and Mistral supplied compact-plan teachers, and Lovable hosts the writeup.

## Result

Held-out Codeforces pass rate (percent): base 34.52% ± 0.84% → winner 41.07% ± 2.91% (+6.55 pts). Conditions: 56 unseen chronological Codeforces test problems, 800-2400, max_new_tokens=1536, temperature 0.6, seeds 42,43,44, batch-size 8, repeats 3; base 34.52% ± 0.84%, winner 41.07% ± 2.91% (+6.55 pts).

- 800-1199: 88.89% → 93.33%
- 1200-1599: 30.00% → 40.00%
- 1600-1999: 21.43% → 23.81%
- 2000-2400: 0.00% → 9.80%

## How to reproduce

```bash
python3 cfbench/eval.py --model DevGwardo/gemma-4-26b-a4b-cfbench --seeds 42,43,44 --temperature 0.6 --batch-size 8
```

Runs on 1 GPU (H200); 31 minutes.

## What it builds on

- google/gemma-4-26B-A4B-it
- open-r1/codeforces
- WhiteCircle Halo 1.3.0

## Limits

The 2000-2400 band remains hardest at 9.80% despite improving from 0.00%. Truncation is still the dominant failure at 51.79% no-code (vs 63.10% base), so most remaining errors are incomplete generations rather than wrong answers. Single base model and single 56-problem held-out set (800-2400), so per-band estimates carry wide uncertainty despite 3 repeats; the 3-seed spread is ±2.91 pts overall but wider in narrow bands.

## Acknowledgment

- Rules read and accepted by: @DevvGwardo, 2026-12-06
