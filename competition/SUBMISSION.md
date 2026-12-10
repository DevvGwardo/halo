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

Following the Gate 4 pivot from `thinkingmachines/Inkling-2-Mini`, we post-trained `Qwen/Qwen3-1.7B` (`<4B`) with WhiteCircle Halo 1.3.0 on Codeforces using two rounds of pure on-policy STaR LoRA SFT (`405` verified passing completions sampled at `k=4` across 500 unseen `800–1599` training problems, graded at full 20-test depth). Baseline probing showed default `enable_thinking=auto` spends the 2048-token budget inside `<think>` (`91.07%` `no_code` truncation, `8.93%` pass rate), so both base and fine-tuned models are evaluated with `--enable-thinking false` (`8.93%` base truncation, `10.12% ± 0.84%` base pass rate). Training with attention-only LoRA (`r=32`, `lora_alpha=64`, `use_rslora=true` on `q/k/v/o_proj`, `lr=1.5e-5` cosine, Epoch 2 `checkpoint-100`) lifts held-out Codeforces pass rate to **`10.72% ± 2.53%`** (`8/56`, `5/56`, `5/56`), cuts `no_code` truncation in half (`8.93% → 4.17%`), and lifts `800–1199` from `20.00%` to **`24.45%`** (`+4.45 pts`) while preserving GSM8K (`70.0%` vs `70.0%` base). Model, dataset, and interactive writeup are public at `DevGwardo/qwen3-1.7b-cfbench`, `DevGwardo/halo-cfbench-qwen3-dataset`, and `https://huggingface.co/spaces/DevGwardo/halo-cfbench-qwen3-writeup`.

## Result

Held-out Codeforces pass rate (percent) on 56 unseen chronological test problems (`800–2400`, `temperature=0.6`, `top_p=0.95`, `seeds=42,43,44`, `enable_thinking=false`, 1× H200, `cfbench/eval.py`):

- **Overall:** Base `10.12% ± 0.84%` (`6/56`, `5/56`, `6/56`) → Fine-tuned **`10.72% ± 2.53%`** (`8/56`, `5/56`, `5/56`, `+0.60 pts`)
- **`no_code` truncation:** `8.93%` → **`4.17%`** (`-4.76 pts`)
- **`800–1199`:** `20.00%` → **`24.45%`** (`+4.45 pts`)
- **`1200–1599`:** `6.67%` → `6.67%`
- **`1600–1999`:** `7.14%` → `4.76%`
- **`2000–2400`:** `5.88%` → `5.88%`
- **GSM8K (`n=50`, greedy):** `70.0%` (`35/50`) → `70.0%` (`35/50`)

## How to reproduce

```bash
python3 cfbench/eval.py --model DevGwardo/qwen3-1.7b-cfbench --max-new-tokens 2048 --seeds 42,43,44 --temperature 0.6 --batch-size 56 --enable-thinking false
```

Runs on 1× H200 in ~4 minutes inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Substitute `--model Qwen/Qwen3-1.7B` for the base model.

## What it builds on

- `Qwen/Qwen3-1.7B`
- `open-r1/codeforces`
- `WhiteCircle Halo 1.3.0`

## Limits

At `1.7B` parameters without thinking, Codeforces `1600–2400` remains near the capacity floor (`1600–1999`: `4.76%` vs `7.14%` base; `2000–2400`: `5.88%`), and the `+0.60 pt` overall gain sits within the 3-seed spread (`± 2.53%`). Controlled ablations showed that distilling from 26B Gemma-4 solutions (`8.33%`), AST-stripping reasoning (`5.36%`), Epoch 3 (`8.93%`), and Stage 2 DPO (`9.52%`) all underperformed Epoch 2 pure on-policy STaR (`10.72%`).

## Acknowledgment

- Rules read and accepted by: `@DevvGwardo`, 2026-12-06
