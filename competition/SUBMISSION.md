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

We post-train `Qwen/Qwen3-1.7B` with WhiteCircle Halo 1.3.0 on Codeforces, then average the
weights of two independently trained arms into one checkpoint. The submitted model is a 0.65/0.35
blend of the round-4 all-linear LoRA SFT arm (q/k/v/o/gate/up/down, `r=32`, `lora_alpha=64`,
`use_rslora=true`, lr 1.5e-5 cosine, 2 epochs) and a round-5 offline GRPO arm trained on the
published champion with a verifier reward.

Baseline probing set the protocol: with the default `enable_thinking=auto`, 91.07% of completions
truncate inside `</think>` at 2048 tokens, so both sides are evaluated with `--enable-thinking false`.

Two findings drove the final choice.

First, **pass rate on this 56-problem set sits at a capacity floor for 1.7B without thinking.**
Six arms — the original champion, four SFT variants (attention-only vs all-linear adapters, 381 vs
1,069 deduped rows, epoch 1 vs 2) and a GRPO arm — all land between 8.93% and 10.71%, against a
10.35% base. Scaling the rollout pool 4× moved nothing. We report that rather than the 3-seed
number that flattered the champion.

Second, **what training does move reliably is whether the model emits code at all.** Truncation
without code falls from 8.21% (base) to 3.57% (champion), 0.00% (GRPO alone) and 1.07% (the blend).
The blend keeps the base pass rate exactly, so the truncation gain costs nothing measurable.

## Result

Codeforces held-out pass rate and `no_code` truncation, 56 unseen chronological problems
(`open-r1/codeforces`, verifiable, test split, 800–2400), `temperature=0.6`, `top_p=0.95`,
`max_new_tokens=2048`, `enable_thinking=false`, `max_tests=20`, **seeds 42–46**, 1× H200.

| | base | submitted blend |
|---|---|---|
| Pass rate | 10.35% ± 0.71 | **10.35% ± 0.71** |
| `no_code` truncation | 8.21% | **1.07%** |
| 800–1199 | 21.33% | 22.67% |
| 1200–1599 | 8.00% | **10.00%** |
| 1600–1999 | 5.71% | 1.43% |
| 2000–2400 | 5.88% | 7.06% |
| GSM8K (`n=50`, greedy) | 70.0% (35/50) | **72.0%** (36/50) |

Per-seed pass rates, base: 10.71, 8.93, 10.71, 10.71, 10.71. Blend: 10.71, 10.71, 10.71, 10.71, 8.93.
The blend is reported at parity on pass rate, not as a gain: +0.00 points, well inside the ±0.71 spread.

## How to reproduce

```bash
python3 cfbench/eval.py --model DevGwardo/qwen3-1.7b-cfbench-soup --max-new-tokens 2048 \
  --seeds 42,43,44,45,46 --temperature 0.6 --batch-size 56 --enable-thinking false
```

Runs on 1× H200 in about 8 minutes inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
Substitute `--model Qwen/Qwen3-1.7B` for the base rows. The blend itself is rebuilt from the two
arms with `python3 cfbench/make_soup_r5.py --out <dir>` (weight average, no training, ~2 minutes).

## What it builds on

- `Qwen/Qwen3-1.7B`
- `open-r1/codeforces`
- `WhiteCircle Halo 1.3.0`

## Limits

The 56-problem set resolves roughly ±1–2 points per arm at 5 seeds, so no arm in this work,
including the submitted blend, demonstrates a pass-rate gain. The blend is at parity overall and
trades the hardest band for the easier ones: 1600–1999 falls from 5.71% to 1.43% while 1200–1599
rises from 8.00% to 10.00%. Truncation, not capability, is what the post-training changes.
Observations this round: 600 problems produced 932 passing completions (19.4%) and 381 deduped
rows; 2,423 problems produced 1,623 passing completions (16.7%) and 1,069 rows. Contamination
audit PASS, 0 exact matches against the held-out split.

## Acknowledgment

- Rules read and accepted by: `@DevvGwardo`, 2026-12-06
