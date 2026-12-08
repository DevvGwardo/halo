# CFBench (`ft-inkling`) — Gate 4 probe, not a submission

> **Competition rules:** the repository root [`AGENTS.md`](../AGENTS.md) and [`CLAUDE.md`](../CLAUDE.md)
> decide every competition question; this file never overrides them.

This branch records the project's first choice for its second post-training track —
`thinkingmachines/Inkling-2-Mini` on `1x H200` — and why it was abandoned at Gate 4, the day-1
throughput and baseline gate, before any training data was generated. The track that shipped is
`ft-gpt-oss` on branch `ft-gpt-oss`; its ledger is `cfbench/AGENTS.md` there.

## Gate 4 result: FAIL on throughput

| Check | Result |
|---|---|
| Loads in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on `1x H200` | **yes** — `AutoModelForImageTextToText`, 26.39B params, 52.8 GB bf16, 19.5 s |
| Chat template, EOS, thinking tokens | **inspected** — see *What the probe found* |
| Base 3-seed pass rate on `test_56` | **not measurable** — the protocol does not finish |
| Judge rerun budget for 3 seeds x 56 x 2048 | **not met** |

Only `eager` is available: transformers 5.24 raises
`Inkling2LoopForConditionalGeneration does not support an attention implementation through
torch.nn.functional.scaled_dot_product_attention yet`. Measured decode rates on one H200, stock
`model.generate`, `max_new_tokens` small:

| Batch | Tokens/s | Seconds per sequence |
|---|---|---|
| 1 | 5.6 | 5.71 |
| 1 (64 tokens) | 6.5 | 9.81 |
| 4 | 23.8 | 2.69 |
| 8 | 42.5 | 1.51 |
| 16 | **out of memory** | eager attention asked for 15.34 GiB in one softmax |

At batch 8 — the largest that fits — 344,064 tokens (3 seeds x 56 problems x 2048) is about 135
minutes, roughly twice the 45-60 minute budget the gate sets. A real run confirmed it: 8 held-out
problems at `max_new_tokens=2048` had not produced a single seed after 32 minutes. Mixed 4x and 8x
jobs are refused by the project's credit posture, so the shape cannot be widened to compensate.

## What the probe found

`thinkingmachines/Inkling-2-Mini` is `Inkling2LoopForConditionalGeneration` (`inkling2_loop`), 24
layers with layers 6-17 looped three times per forward, so a token costs 48 layer calls. Its chat
template reads no `add_generation_prompt` and appends nothing, so a caller must add the
`<|message_model|>` assistant opener itself; it opens every assistant turn with that one-token marker
and renders a reply as `<|content_thinking|>reasoning<|end_message|><|message_model|>
<|content_text|>answer<|end_message|><|content_model_end_sampling|>`. EOS is
`<|content_model_end_sampling|>` (200006), pad `<|endoftext|>` (199999). A system turn emitting
`Thinking effort level: <effort>` precedes the conversation, defaulting to `0.9`.

`cfbench/eval.py` on this branch is that rendering: it renders each conversation through the
template, appends `--assistant-turn-prefix <|message_model|>`, and passes `--reasoning-effort`
through, with `--attn-implementation eager`. `cfbench/probe_inkling_modal.py` holds the two
inspection functions (`inspect` on CPU, `gate4_generate` and `decode_rate` on the GPU) that produced
every number above. `cfbench/audit_data_modal.py` and `verifier.py` are the track-independent
reusable pieces.

## Next steps for this model

Halo trains it at EP1 on one card, and its `halo:vllm-0.1.dev25249` engine serves Inkling 2, so a
served-engine eval rather than HF `generate` is the path that could bring the protocol inside budget.
That is a different harness from the judge-facing `cfbench/eval.py`, and it is untested here.
