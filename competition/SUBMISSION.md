# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Best-use tracks: `modal`, `white-circle`
- Team lead: `@DevvGwardo`
- Branch of the public fork that holds the final code: `ft-gpt-oss` (private copy: `DevvGwardo/halo-private`)

## What changed and why

This is the project's second post-training track. It post-trains `openai/gpt-oss-20b` on Codeforces
with Halo 1.3.0 on one B200, on data the model generated itself: `k=8` sampled completions on 500
unseen training problems, every completion graded at full 20-test depth, and the passing ones ranked
by a WhiteCircle policy score. 738 rows keep the highest-scoring passing solution per problem with
its harmony `analysis` channel intact. Nothing was AST-stripped or rewritten.

Two rendering facts fix the measurement. Stock transformers 5.24 refuses `sdpa` for this
architecture, so the judge-side eval runs `eager`; and at the release's default reasoning effort the
model, as a reasoning model, spends the whole 2048-token budget inside its analysis channel and
never emits code. Both sides are therefore scored at `reasoning_effort=low`, 2048 new tokens, three
seeds. The trained span is the harmony `final` channel — `assistant_message_template` is its marker
— while the analysis channel stays as masked context, which `cfbench/probe_gptoss_modal.py::check_spans`
proves on a real row against Halo 1.3.0: the span resolves to the final channel and its code fence,
20 of 115 tokens on that row.

## Result

`56` held-out Codeforces problems, `rating 800-2400`, `max_new_tokens=2048`, `temperature 0.6`,
`top_p=0.95`, seeds `42,43,44`, full 20-test grading, one B200, `reasoning_effort=low`.

| | base `openai/gpt-oss-20b` | fine-tuned | Δ |
|---|---:|---:|---:|
| held-out pass rate | `32.74% ± 3.37%` (`17/17/21` of 56) | **`35.12% ± 2.23%`** (`20/18/21`) | **`+2.38`** |
| `no_code` truncation | `32.74%` | `20.83%` | `-11.91` |
| `800-1199` | `68.89%` | `73.33%` | `+4.44` |
| `1200-1599` | `23.33%` | `23.33%` | `0.00` |
| `1600-1999` | `26.19%` | `26.19%` | `0.00` |
| `2000-2400` | `11.76%` | `15.69%` | `+3.93` |
| GSM8K (`n=50`, greedy) | `96.0%` | `98.0%` | `+2.0` |

Contamination audit: **PASS** against both the `val_200` selection split and the held-out `test`
split — `0` exact matches, `0` flagged 8-gram pairs, `max_containment = 0.0` over all 738 rows.

## How to reproduce

```bash
python3 cfbench/eval.py --model DevGwardo/gpt-oss-20b-cfbench \
    --max-new-tokens 2048 --seeds 42,43,44 --temperature 0.6 --top-p 0.95 \
    --batch-size 32 --reasoning-effort low
```

One B200; `18.3` minutes for the three seeds, plus the model load. Subtracting
`--model openai/gpt-oss-20b` gives the base side. `--batch-size` matters more than anything else
here: the same protocol at batch 16 did not finish in 78 minutes.

## What it builds on

`openai/gpt-oss-20b` (the base model), `open-r1/codeforces` (problems and official tests) and
WhiteCircle Halo 1.3.0 (training, the policy scorer and the eval harness). Nothing else.

## Limits

The gain is modest and sits inside one standard deviation of the base's spread; the two middle bands
are unchanged, so it comes from the easiest and hardest bands and from far less truncation. The arm
shipped here was chosen on the local `val_200` split, where it scores `50.50%` against `49.00%` for an
otherwise identical arm built from uniformly chosen passing completions — and on the held-out split
that exec-only ablation measures `38.69% ± 0.84%`, i.e. `3.57` points better than what ships. Both
numbers are reported. Only 500 problems and 738 rows train, because the untuned model passes 53.45%
at `k=8`; 113 problems produced no passing completion. The merged checkpoint is public at
`DevGwardo/gpt-oss-20b-cfbench` (41.8 GB) and the dataset and every evaluation JSON at
`DevGwardo/halo-cfbench-gptoss-dataset`. The interactive writeup is at
`https://huggingface.co/spaces/DevGwardo/halo-cfbench-gptoss-writeup`.
