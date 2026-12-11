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

We post-train `Qwen/Qwen3-1.7B` with WhiteCircle Halo 1.3.0 on Codeforces with on-policy STaR LoRA
SFT: completions sampled from our own policy, graded against the full official tests, deduplicated
per problem, then used as the SFT target. The submitted checkpoint is the published
`DevGwardo/qwen3-1.7b-cfbench`.

Baseline probing set the protocol: with the default `enable_thinking=auto`, 91.07% of completions
truncate inside the reasoning block at 2048 tokens, so both sides are evaluated with
`--enable-thinking false`.

This revision re-measures the submission at **five seeds instead of three** and reports what that
shows. At three seeds the checkpoint read 10.72% ± 2.53% against a 10.12% ± 0.84% base; at five seeds
it reads 10.00% ± 2.14% against 10.35% ± 0.71%, because the seed-42 draw of 14.29% carried the earlier
mean. We also trained four further arms under the same protocol — all-linear rather than
attention-only adapters, 1,069 rows rather than 381, epoch 1 rather than epoch 2, and an offline
GRPO stage — and every one lands between 8.93% and 10.71%. Pass rate on this 56-problem set is at a
capacity floor for 1.7B without thinking, and we say so rather than claim a gain.

What the training does move reliably is **whether the model emits code at all**: completions with no
code fall from 8.21% (base) to 3.57% (submitted). That effect is roughly seven times the width of
the pass-rate noise band and reproduces seed to seed.

## Result

56 unseen chronological Codeforces problems (`open-r1/codeforces`, verifiable, test split, 800–2400),
`max_new_tokens=2048`, `temperature=0.6`, `top_p=0.95`, `enable_thinking=false`, `max_tests=20`,
**seeds 42–46**, 1× H200:

| | base `Qwen/Qwen3-1.7B` | submitted |
|---|---|---|
| Pass rate | 10.35% ± 0.71 | 10.00% ± 2.14 |
| Per-seed pass rate | 10.71, 8.93, 10.71, 10.71, 10.71 | 14.29, 8.93, 8.93, 8.93, 8.93 |
| `no_code` truncation | 8.21% | **3.57%** |
| 800–1199 | 21.33% | 20.00% |
| 1200–1599 | 8.00% | 8.00% |
| 1600–1999 | 5.71% | 5.71% |
| 2000–2400 | 5.88% | 5.88% |
| GSM8K (`n=50`, greedy) | 70.0% (35/50) | 70.0% (35/50) |

The pass-rate difference is −0.35 points, inside both spreads: we report parity, not a gain. The
measured contribution is the truncation reduction of 4.64 points.

## How to reproduce

```bash
python3 cfbench/eval.py --model DevGwardo/qwen3-1.7b-cfbench --max-new-tokens 2048 \
  --seeds 42,43,44,45,46 --temperature 0.6 --batch-size 56 --enable-thinking false
```

Runs on 1× H200 in about 8 minutes inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
Substitute `--model Qwen/Qwen3-1.7B` for the base rows. Training reproduces with
`python3 scripts/training/sft.py cfbench/configs/cfbench-qwen3-1.7b-sft.yaml` after
`cfbench/gen_rollouts_brev.py` and `cfbench/build_qwen3_dataset_brev.py` regenerate the dataset;
`cfbench/RUNLOG_R5.md` records the round-5 arms, their data volumes and every number above.

## What builds on

- `Qwen/Qwen3-1.7B`
- `open-r1/codeforces`
- `WhiteCircle Halo 1.3.0`

## Limits

The 56-problem set resolves about ±1–2 points per arm at five seeds. No arm we trained — including
this checkpoint and a GRPO stage whose truncation reached 0.00% — clears that bar on pass rate, so
the honest claim here is unchanged capability with less wasted budget, not a better solver. The
1600–2400 bands are at the capacity floor for 1.7B without thinking. Round-5 artifacts (four extra
arms, a weight blend that measured 10.35% ± 0.71% with 1.07% truncation) were produced on a Brev
H200 that was released before they could be published, so they are reported as measurements in
`cfbench/RUNLOG_R5.md` and are not part of the submitted checkpoint.

## Acknowledgment

- Rules read and accepted by: `@DevvGwardo`, 2026-12-06
