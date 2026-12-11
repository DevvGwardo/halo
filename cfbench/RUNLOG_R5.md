# Run log — Qwen3-1.7B round 5 (Brev `halo-gemma-r2`, 1× H200 SXM)

> **Status.** The submitted checkpoint is the published `DevGwardo/qwen3-1.7b-cfbench`, re-measured
> here at five seeds. The round-5 arms below were measured on the Brev instance named above, which was
> released before their adapters, rollouts and the blend could be published; the numbers stand as
> measurements and none of them is part of the submission. The champion is the only arm whose weights
> are public, so it is the only one the judges can rerun.

Every number below comes from `cfbench/eval.py` on the 56 held-out problems of
`open-r1/codeforces` (verifiable, test split), `max_new_tokens=2048`, `temperature=0.6`,
`top_p=0.95`, `enable_thinking=false`, `max_tests=20`, **seeds 42–46** (5 seeds), `batch_size=56`.
The submitted writeup used 3 seeds; this round re-measures everything at 5 so the arms can be compared.

## Why the protocol changed to 5 seeds

At 3 seeds the champion arm read 10.72% ± 2.53% against a 10.12% ± 0.84% base. At 5 seeds the
same checkpoint reads 10.00% ± 2.14% against a 10.35% ± 0.71% base: its seed-42 draw of 14.29%
was the outlier that carried the 3-seed mean. The 56-problem set gives roughly ±1–2 points per
arm at 5 seeds, so no arm in this round, and none in the original submission, clears that bar
on pass rate.

## Arms, all at 5 seeds

| arm | pass rate % | ± | no_code % | 800–1199 | 1200–1599 | 1600–1999 | 2000–2400 |
|---|---|---|---|---|---|---|---|
| base `Qwen/Qwen3-1.7B` | 10.35 | 0.71 | 8.21 | 21.33 | 8.00 | 5.71 | 5.88 |
| champion `DevGwardo/qwen3-1.7b-cfbench` | 10.00 | 2.14 | 3.57 | 20.00 | 8.00 | 5.71 | 5.88 |
| round-4 all-linear SFT, epoch 1 (381 rows) | 9.64 | 0.87 | 7.86 | 18.67 | 8.00 | 5.71 | 5.88 |
| round-4 all-linear SFT, epoch 2 (381 rows) | 10.71 | 1.13 | 8.93 | 22.67 | 10.00 | 4.28 | 5.88 |
| round-5 all-linear SFT, epoch 1 (1,069 rows) | 10.36 | 2.08 | 6.79 | 24.00 | 4.00 | 5.71 | 5.88 |
| round-5 all-linear SFT, epoch 2 (1,069 rows) | 10.00 | 1.82 | 5.36 | 22.67 | 6.00 | 5.71 | 4.70 |
| round-5 GRPO on the champion policy | 8.93 | 2.99 | 0.00 | 20.00 | 6.00 | 7.14 | 2.35 |
| round-5 soup: 0.65 × r4-epoch2 + 0.35 × (champion + GRPO) | 10.35 | 0.71 | 1.07 | 22.67 | 10.00 | 1.43 | 7.06 |

Per-seed pass rates: base 10.71/8.93/10.71/10.71/10.71; soup 10.71/10.71/10.71/10.71/8.93.
GSM8K (`n=50`, greedy): base 35/50 = 70.0%, soup 36/50 = 72.0%.

The soup was built and evaluated twice, independently, and returned identical numbers both times
(10.35% ± 0.71%, no_code 1.07%), which is expected for a weight average with no sampling in the
blend itself.

## What the round produced

- **Training data, round 4:** policy = champion. Bands 800–1199:300, 1200–1499:200, 1500–1799:100,
  k=8. 600 problems → 4,800 completions → 932 passing (19.4%), 219/600 problems with ≥1 pass.
  381 deduped SFT rows (≤2 per problem, shortest unique passing completions).
- **Training data, round 5:** same policy, every eligible problem. 2,423 problems → 9,692 completions
  → 1,623 passing (16.7%), 646/2,423 problems with ≥1 pass. 1,069 deduped SFT rows.
  Problem-level solve rate by band: 800–1199 52.0%, 1200–1499 28.0%, 1500–1799 7.0%.
- **Contamination audit:** PASS both rounds, 0 exact matches against test_56,
  `max_containment` 0.371 (round 4).
- **GRPO:** 2,149 group rows built from both rollout pools with no-think reward shaping
  (pass +0.1 brevity bonus, `no_code` −0.5, partial tests up to +0.6), 874 degenerate groups
  dropped, 2,106 trained across 1,290 steps, `loss_type=dapo`, `kl_beta=0.05`, lr 3e-6.

## Findings

1. **Pass rate is at the capacity floor.** Four SFT arms (attention-only before, all-linear now,
   381 and 1,069 rows, epoch 1 and 2) and one GRPO arm all land in 8.93–10.71%, i.e. within
   the ±1–2 point band of the 10.35% base. Scaling the rollouts 4× (381 → 1,069 rows) moved
   nothing. Treat Qwen3-1.7B without thinking as solving ~10% of this 56-problem set, and any
   claim below ~2 points as noise.
2. **What training does move is `no_code` truncation.** Base 8.21% → champion 3.57% →
   GRPO 0.00%. The GRPO arm makes every sampled completion contain code, and pays for it in
   pass rate (8.93%). The soup keeps the base pass rate and holds truncation at ~1%.
3. **Per-band effects are mixed and must be reported as such.** Round-4 epoch 2 lifts
   1200–1599 from 8.00% to 10.00% and 800–1199 from 21.33% to 22.67%, while giving back
   1.43 points at 1600–1999. No arm improves every band.

## Cost

1× H200 SXM at $6.48/hr, stoppable, instance `halo-gemma-r2`. Rollout generation and grading
dominate: 9,692 completions took 72 min to generate and ~40 min to grade.
