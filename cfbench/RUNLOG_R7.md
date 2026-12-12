# RUNLOG R7 (ft-hf, Qwen3-1.7B) - thinking-mode route, on-policy DPO, full fine-tune

Eval protocol unless stated: the submission's eval command (5 seeds 42-46, T=0.6, top_p=0.95,
max_new_tokens=2048, max_tests=20, enable_thinking=false). Reference: base Qwen3-1.7B
10.35 +/- 0.71, champion 10.00 +/- 2.14 (R5, 5 seeds).

## 1. Thinking-mode rollouts (H200, vLLM, Qwen/Qwen3-1.7B)

- 1000 problems (bands 800-1199:500, 1200-1599:300, 1600-1999:150, 2000-2400:50), k=16,
  T=1.0, max 2048 tokens: 32.1M tokens in 1778 s (18k tok/s).
- 1,031/16,000 passing completions (6.4%); 117/1000 problems with >=1 pass (109 of them in
  800-1199, 8 in 1200-1599, none above 1600). 7.0% of completions closed `</think>`.
- Non-degenerate GRPO groups (any closed completion with code): 119/1000. Closure and pass
  almost coincide (closed -> 92% pass), so "think shorter" has no reward signal that is not
  already "solve more".

## 2. Thinking-mode SFT warm start (211 rows, shortest passing completions)

- LoRA r32 all-linear, 2 epochs, 2048 max length: loss 0.17.
- 3 seeds: 8.93%, no_code 91.07%. The think prior is unchanged by 211 rows.

## 3. Thinking-mode GRPO on top of the warm start (119 groups, 232 steps)

- 3 seeds: 8.93%, no_code 91.07%. No change again. Thinking route closed.

## 4. Failure diagnosis (champion, no-think, 500 held-out train problems 800-1599, k=8)

- 19.05% completion pass, 163/500 problems with pass (800-1199: 116/250, 1200-1599: 47/250).
- Failing completions: wrong answers dominate, and 77% of wrong answers pass 0 tests
  (wrong algorithm, not mechanics). runtime_error 5-12%, timeout 2.5-4%, no_code 2-5%.
- Conclusion: no systematic mechanical failure to fix; the gap is algorithmic reasoning.

## 5. On-policy DPO (length-matched pairs)

- 1200 problems (800-1199:700, 1200-1599:500), k=16, T=0.7: 19,200 completions, 21.57% pass,
  506 problems with pass. Pairs: chosen = shortest pass, rejected = failing with code and
  length within [0.6, 1.6] x chosen, up to 2 per problem -> 638 pairs.
- Base = champion, LoRA r32 all-linear (incl. MLP), beta 0.1, lr 5e-6, 1 epoch, 79 steps,
  loss 0.686, entropy 0.059.
- 5 seeds: 9.64% +/- 0.87, no_code 5.00%. No gain over base or champion.

## 6. Full fine-tune (no LoRA) on on-policy passing rollouts

- 1,211 rows (2 per problem, shortest passing completions from the DPO and diag rollouts),
  lr 1e-5, 2 epochs, batch 8 x grad-accum 4, max length 3072, mean_token_accuracy 0.98.
- 5 seeds: 6.07% +/- 0.87, no_code 7.50%. Clearly worse than base: overfitting drift.

## Verdict

Twelve arms (nine no-think from R3-R5, three thinking/DPO/full-FT here) all sit at or below the
10.35% base rate. The 1.7B Qwen3 student is at its capacity on this benchmark; every available
post-training lever has now been tried at least once, including thinking-mode rollouts and
training, preference optimization and full-parameter fine-tuning. The submission keeps the
champion checkpoint (parity with base, truncation 8.21% -> 3.57%).
