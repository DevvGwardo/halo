# Track 3 pivot: `ft-inkling` → `ft-hf` on Qwen3-1.7B

Status: **started, Gate 4 passed for the new model**. The Inkling submission is dead; this is the
replacement plan.

## 1. Why Inkling is out (do not debug it)

`Inkling-2-Mini` cannot be served by the competition's vLLM image
`public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249`:

- `gate4_vllm_probe.json`: every `vllm serve` attempt dies at model-config validation,
  `model type 'inkling2_loop' but Transformers does not recognize this architecture`
  (three attempts: `inkling2-quant`, `inkling2-quant-mm0`, `auto-quant`; startup never reached `/health`).
- The stock-transformers path works but is far too slow for the 3-seed × 56-problem × 2048-token
  protocol: 6.5 tok/s at batch 1, 42.5 tok/s at batch 8, OOM at batch 16 (eager attention only).

The task instruction is explicit: do not spend time debugging vLLM for Inkling-2-Mini.

## 2. Pivot candidates and the Gate 4 result

The Halo repo supports the Qwen3 family (`halo/models`, `examples/`, `agent-docs`), and
`AGENTS.md` says a supported model with no named partner track competes in the HuggingFace
track (`ft-hf`).

| Candidate | Size | Gate 4 result |
|---|---:|---|
| `Qwen/Qwen3.5-2B` | 2B | **FAIL on H200.** Starts, then the Gated-DeltaNet warmup kernel dies: `CUDA error: no kernel image is available for execution on the device` (`cfbench_qwen35/gate4_vllm_server_plain.log` on the volume). |
| `Qwen/Qwen3-1.7B` | 1.7B | **PASS on B200.** Serves with plain `vllm serve`, real sampled output, full benchmark below. |

Two infrastructure facts learned the hard way, both worth keeping:

1. The vLLM image is **Blackwell-targeted**. On H200 the FA3 op `_vllm_fa3_C.fwd` also raises
   `no kernel image is available`; the project's successful vLLM rollouts ran on a B200.
2. Qwen3.5's hybrid GDN layers are not usable in this image even on Hopper; classic Qwen3 has
   no such kernel dependency.

### Gate 4 numbers for Qwen3-1.7B (`cfbench/gate4_qwen3_vllm_probe.json`)

`vllm serve` on 1× B200, 128 fixed decode tokens (`ignore_eos`), 4.1 GB weights, startup healthy:

| batch | tokens/s | per-sequence s |
|---:|---:|---:|
| 1 | 348.4 | 0.367 |
| 8 | 2,054.2 | 0.062 |
| 32 | 7,340.7 | 0.017 |
| 56 | 11,499.8 | 0.011 |

For comparison, Inkling's transformers path peaked at 42.5 tok/s at batch 8: the pivot is
~48× faster at the same batch, so the 3-seed evaluation is minutes, not hours.

## 3. The plan

Track: **`ft-hf`** (post-training a HuggingFace model), model `Qwen/Qwen3-1.7B`,
base commit `12fac07e14228bdd873c2dd06283f4f0325bb36f` (same Halo competition branch).

Pipeline, reusing the CFBench scripts already in this repo (`cfbench/eval.py`,
`cfbench/audit_data_modal.py`, `cfbench/verifier.py`, `whitecircle_policies.json`):

0. **Gate 4 (done).** `modal run cfbench/probe_qwen3_vllm.py` → serves on B200 at 11.5k tok/s
   batch 56. Weights are cached on the `halo-runs` volume at
   `hf/hub/models--Qwen--Qwen3-1.7B`.
1. **Base line.** `python3 cfbench/eval.py --model Qwen/Qwen3-1.7B --max-new-tokens 2048
   --seeds 42,43,44 --temperature 0.6 --batch-size 8` on the 56 held-out problems, 1× B200.
   Expect a low pass rate (1.7B, 2048 tokens, thinking model); record it before training.
2. **On-policy rollouts.** k=8 completions on the 500 training problems with vLLM
   (`cfbench/probe_qwen3_vllm.py`'s serving block + the rollout loop from the sibling
   tracks' `gen_rollouts_modal.py`), graded at full 20-test depth by `cfbench/verifier.py`.
3. **WhiteCircle scoring.** Same policy set (`whitecircle_policies.json`); keep the top-2
   passing completions per problem by score then length.
4. **SFT.** Halo LoRA SFT, template `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` with
   `model_name_or_path: Qwen/Qwen3-1.7B`, `max_length: 4096`, 2 epochs, lr 1e-5 cosine.
5. **Merge + eval + audit.** Merge LoRA, rerun the judge-facing eval, contamination audit
   against `val_200` and `test_56`.
6. **Publish.** Model on HF, dataset on HF, writeup Space, fill `competition/submission.yaml`
   (`track: "ft-hf"`, `extra: {model: "Qwen/Qwen3-1.7B"}`), push the `ft-hf` branch to the
   public fork.

## 4. Why 1.7B and not 4B

The task bounds Track 3 at **<4B**. `Qwen3-4B-Instruct-2507` is exactly 4B, has official Halo
SFT/GRPO/WhiteCircle examples and would score better on Codeforces, but it violates the bound.
If the bound is a preference rather than a rule, switching the model id to
`Qwen/Qwen3-4B-Instruct-2507` is a one-line change and the same pipeline applies; 1.7B is the
compliant pick.

## 5. Risks and open questions

- **Thinking budget.** Qwen3 is a reasoning model. Like gpt-oss, at 2048 tokens it may spend the
  budget in `think` and emit no code. The eval should record `no_code`; if it dominates, fix the
  reasoning budget (Qwen3's chat template supports `enable_thinking`) and state the setting for
  both base and fine-tuned sides.
- **Capacity.** 1.7B is small for Codeforces; the expected gain is on the easy bands and
  truncation, not on 2000-2400.
- **Selection discipline.** Use `val_200` for checkpoint selection only; report `test_56`
  once, at the end, exactly as the other tracks do.
- **Time.** Rollouts + SFT + eval on one B200 are a few GPU-hours; the competition cutoff is
  Dec 13, so this is feasible if run next.
