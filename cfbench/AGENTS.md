# CFBench (`ft-gpt-oss`) — Project State & Agent Handoff

> **Scope:** Working state ledger for the `ft-gpt-oss` post-training submission: `openai/gpt-oss-20b`
> trained with Halo 1.3.0 to solve Codeforces problems, scored by `cfbench/eval.py`.
> **Competition rules:** the repository root [`AGENTS.md`](../AGENTS.md) and [`CLAUDE.md`](../CLAUDE.md)
> decide every competition question; this file never overrides them.
> **Maintenance:** update **Current Status**, **Leaderboard**, **Artifact Inventory** and **Next Steps**
> after every training, evaluation, merge or publishing run.

---

## Current Status

- **Track:** `ft-gpt-oss` | **Base model:** `openai/gpt-oss-20b` | **Hardware:** Modal `1x B200`
- **Branch/worktree:** `ft-gpt-oss` at `C:\Users\torre\halo-setup\halo-gpt-oss`, from `base_commit`
  `12fac07e14228bdd873c2dd06283f4f0325bb36f`. The `ft-gemma` track's `work` branch in
  `halo-private` is untouched, as are its `honestpatch/` and `sqlbench/` checkouts.
- **Volume layout:** one `halo-runs` volume, this track under `/mnt/halo/cfbench_gptoss/`,
  `/mnt/halo/checkpoints_gptoss/` and `/mnt/halo/configs_gptoss/`; the shared read-only HF cache is
  `/mnt/halo/hf`. Nothing here can collide with `ft-gemma`'s paths.
- **Cutoff:** Dec 13, 2026, 11:59 PM PT. Nothing is pushed to `public` and `final_review` stays
  `false` in this branch.
- **Credit posture:** one GPU job at a time; `1x B200`; rollouts at `k=8` over `500` problems.
- **Shipped checkpoint:** `run1-wc` Epoch 2 (`checkpoint-182`), LoRA merged into
  `/mnt/halo/checkpoints_gptoss/cfbench-run1-wc-merged`.
- **Headline:** held-out `test_56`, 3 seeds, `2048` tokens: base **`32.74% ± 3.37%`** →
  **`35.12% ± 2.23%`** (**`+2.38 pts`**), `no_code` `32.74% → 20.83%`, GSM8K `96.0% → 98.0%`.

## Gate 4 — day-1 throughput and baseline gate

| Candidate | Image / GPU | Loads | Base `test_56`, 3 seeds | Protocol wall time | Verdict |
|---|---|---|---|---|---|
| `thinkingmachines/Inkling-2-Mini` | `halo:hopper-1.3.0` / `1x H200` | yes (`AutoModelForImageTextToText`, `eager`, 26.39B params, 19.5 s) | not measurable | **>= 240 s per problem**; 8 problems unfinished after 32 min | **FAIL: throughput** |
| **`openai/gpt-oss-20b`** | `halo:blackwell-1.3.0` / `1x B200` | yes (`AutoModelForCausalLM`, `eager`, 21.6 s) | **`32.74% ± 3.37%`** (`17/17/21` of 56) | **`1,099.8 s`** (`~18.3 min`) | **PASS** |

Inkling-2-Mini's measured decode rate was `5.6 tok/s` at batch 1, `23.8` at 4, `42.5` at 8, and
batch 16 ran out of memory inside eager attention (15.34 GiB for one softmax). Stock transformers
5.24 refuses `sdpa` for both families, so `eager` is the only judge-side path; Inkling's 48 layer
calls per token make it the wrong side of the budget. The pivot to `gpt-oss-20b` follows the
project's fallback rule, and `ft-inkling` stays a record of the probe, not a submission.

Base `test_56` bands (`max_new_tokens=2048`, `T=0.6`, `top_p=0.95`, seeds `42,43,44`, 20-test
grading, `Reasoning: low`): `800-1199` `68.89%`, `1200-1599` `23.33%`, `1600-1999` `26.19%`,
`2000-2400` `11.76%`; `no_code` `32.74%` — at the default `Reasoning: medium` the model spends the
whole 2048-token budget in its analysis channel (`no_code` `75%` on an 8-problem probe), so `low` is
the rendering both sides are scored under.

## Rendering, masking and the eval protocol

- **Eval rendering:** each conversation goes through the release's own harmony template with
  `add_generation_prompt=True` (which appends `<|start|>assistant`) and `reasoning_effort` filling the
  system turn's `Reasoning:` line. `cfbench/eval.py` is judge-facing: stdlib + torch + transformers,
  no tokens, no installs, output under `/tmp`.
- **Batch size 32 is the whole throughput story.** At batch 16 the same 3-seed protocol did not
  finish in 78 minutes; at 32 it takes 18.3.

  | Batch | Per-seed generation | 3-seed protocol |
  |---|---|---|
  | 16 | not completed in 78 min | fail |
  | 32 | `347-358 s` | `1,099.8 s` |

- **Training span:** `assistant_message_template: <|start|>assistant<|channel|>final<|message|>`. On
  the image's Halo 1.3.0 the resolved span for a real row is the final channel and its code fence
  (20 of 115 tokens on the synthetic probe row), and the analysis channel stays masked context.
  Verified by `cfbench/probe_gptoss_modal.py::check_spans`.
- **Sinks:** `reset_sinks: false` (live, frozen). The eval loads the base through stock transformers,
  whose sinks are live, so neutralizing them at load would score the adapter against a different
  model than the base it is compared with.

## Data pipeline

- **`val_200`** (`build_val_split_modal.py`): 200 problems, 50 per band, newest 35% of each band of
  `open-r1/codeforces` `verifiable`/`train`. Excludes all 56 held-out `test` problems and every
  problem either track has generated data for, by id and normalized-prompt SHA-1. All six
  post-write checks pass.
- **Rollouts** (`gen_rollouts_modal.py`, `tag=r1`): vLLM on one B200, `k=8`, `T=1.0`, `top_p=0.95`,
  `max_tokens=2048`, `Reasoning: low`, 20-test grading.

  | Metric | Value |
  |---|---|
  | problems / completions | `500` / `4,000` |
  | excluded as held out | `200` by id or prompt SHA-1, `11` by 8-gram containment (`>= 0.30`) |
  | pass@1 / pass@8 | `53.45%` / `77.60%` |
  | `no_code` | `18.42%` |
  | bands `pass@1` | `83.0 / 66.4 / 41.9 / 22.5` |
  | generation / grading | `292.8 s` GPU / `1,621.5 s` CPU |

  Generation and grading are separate functions: grading spawns one interpreter per test, and doing
  that inside the training image pays its site-packages import cost on tens of thousands of spawns.
- **Completions were sampled with `skip_special_tokens=True`** (vLLM's default), which drops the
  harmony markers but keeps their own pieces, so a completion reads
  `analysis<thinking>assistantfinal<answer>`. 3,597 of 4,000 hold that boundary exactly once and none
  holds it twice, so `build_datasets_modal.split_harmony` reads it there and reads the markers when a
  later run keeps them (`skip_special_tokens=False` is now set).

## Leaderboard

Protocol: `56` held-out `test` problems, `max_new_tokens=2048`, `T=0.6`, `top_p=0.95`, seeds
`42,43,44`, full 20-test grading, `cfbench/eval.py` on `1x B200`.

| Model | `test_56` | seeds | `no_code` | bands `800-1199 / 1200-1599 / 1600-1999 / 2000-2400` |
|---|---|---|---|---|
| Base `openai/gpt-oss-20b` | **`32.74% ± 3.37%`** | `17/17/21` | `32.74%` | `68.89 / 23.33 / 26.19 / 11.76` |
| `run0-exec` Ep2 (`checkpoint-182`, 740 rows, uniform passing picks) | `38.69% ± 0.84%` | `22/22/21` | `17.86%` | `80.00 / 26.67 / 35.71 / 11.76` |
| **`run1-wc` Ep2 (`checkpoint-182`, 738 rows, WhiteCircle-ranked) — SHIPPED** | **`35.12% ± 2.23%`** | `20/18/21` | **`20.83%`** | `73.33 / 23.33 / 26.19 / 15.69` |

GSM8K (`openai/gsm8k` `main`/`test`, first `n=50`, greedy, `max_new_tokens=1024`,
`Reasoning: low`): Base `96.0%` (`48/50`); `run1-wc` merged **`98.0%`** (`49/50`) — no general
regression.

**Selection split.** `val_200`, 1 seed, same rendering: `run0-exec` `49.00%` (`no_code` `11.0%`,
bands `84/56/32/24`), `run1-wc` **`50.50%`** (`no_code` `10.0%`). The arm is chosen on this split, not
on the held-out 56: `run1-wc` leads here and trails on `test_56` (`35.12%` vs `38.69%`), so both are
reported and the exec-only arm is the ablation. Artifacts: `val200_exec_seed42.json`,
`val200_wc_seed42.json`.

**Shipped:** `run1-wc` Epoch 2 (`checkpoint-182`, 738 rows), merged at
`/mnt/halo/checkpoints_gptoss/cfbench-run1-wc-merged` — `GptOssForCausalLM`, `96` adapted modules,
`41.83 GB`, `<|start|>assistant` template tail, resolved by `merge_ckpt_modal.py`'s own verification.

## Artifact Inventory

| Artifact | Path on `halo-runs` |
|---|---|
| Gate 4 tokenizer/template inspection | `/mnt/halo/cfbench_gptoss/gate4_tokenizer_inspect.json` |
| Gate 4 batched timing probe | `/mnt/halo/cfbench_gptoss/gate4_decode_rate.json` |
| Base 3-seed eval | `/mnt/halo/cfbench_gptoss/base_2048_eval_3seed.json` |
| GSM8K base | `/mnt/halo/cfbench_gptoss/gsm8k_base.json` |
| `val_200` + manifest | `/mnt/halo/cfbench_gptoss/val_200.jsonl`, `val_200_manifest.json` |
| Rollouts (raw, gen manifest, graded, manifest) | `/mnt/halo/cfbench_gptoss/rollouts_r1_raw.jsonl`, `rollouts_r1_gen_manifest.json`, `rollouts_r1.jsonl`, `rollouts_r1_manifest.json` |
| WhiteCircle scores (2941/2941, 0 errors) | `/mnt/halo/cfbench_gptoss/grpo_r1_wc.jsonl.raw.jsonl`, `grpo_r1_wc.jsonl.stats.json` |
| SFT datasets + manifests | `/mnt/halo/cfbench_gptoss/sft_run0-exec.jsonl`, `sft_run1-wc.jsonl`, `datasets_*_manifest.json` |
| Gate 2 audits (4) | `/mnt/halo/cfbench_gptoss/contamination_audit_run{0,1}_{val200,test56}.json` |
| Runs, merged checkpoints | `/mnt/halo/checkpoints_gptoss/cfbench-run{0-exec,1-wc}{,-merged}` |
| 3-seed evals | `base_2048_eval_3seed.json`, `run0_exec_2048_eval_3seed.json`, `run1_wc_2048_eval_3seed.json`, `gsm8k_base.json`, `gsm8k_run1_wc.json` |

## Next Steps

1. Publish the merged checkpoint and the 738-row dataset to HuggingFace and point `run.command` at the
   public repository: both are staged on the volume, and this branch publishes nothing without the
   participant's word.
2. The exec-only ablation measured `38.69%` on `test_56` against the shipped arm's `35.12%`, so the next
   experiment is an arm that keeps WhiteCircle ranking *and* a larger row budget (`per_problem` 3),
   selected on `val_200` with more seeds before `test_56` is touched again.
3. Only one submission per track is judged: this branch is a hedge and `final_review` stays `false`
   until the participant says otherwise.
