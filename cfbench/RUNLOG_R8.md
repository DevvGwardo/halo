# RUNLOG R8 (ft-hf, Qwen3-1.7B) — IFEval & GSM8K Pivot

All evaluations below ran inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1× H200 SXM (`enable_thinking=false`).

## 1. IFEval on-policy SFT ablation (negative result)

- Sampled `k=4` on 9,834 `allenai/RLVR-IFeval` prompts (`<= 2048` prompt tokens), dropped 13-word-gram overlaps with `google/IFEval` (`audit_ifeval_overlap.py`) → **4,936 clean SFT rows** (`250` dev rows).
- Full-FT SFT (`cfbench-qwen3-1.7b-ifeval-fullft.yaml`, 2 epochs, 288 steps):
  - `ifeval_dev.jsonl` (`n=250`, greedy): Base `64.00%` → Ep1 `68.00%` → **Ep2 `68.80%` (`+4.80 pts`)**.
  - `google/IFEval` (`404` portable prompts, 3 seeds `42,43,44`, `T=0.6`): Base `68.07%` → Ep2 `67.08%` (`-0.99 pts`, 95% CI `-3.47 to +1.48`). Greedy: `67.08%` → `68.32%` (`+1.24 pts`).
  - **Finding:** Single-constraint `RLVR-IFeval` gains did not transfer reliably to multi-constraint `google/IFEval`.

## 2. Off-policy GSM8K full-FT ablation (negative result)

- `build_gsm8k_sft.py`: 6,969 clean train rows (`500` dev rows held out, 0 exact matches, 4 13-word-gram near-matches dropped).
- Full-FT SFT (`cfbench-qwen3-1.7b-gsm8k-fullft.yaml`, 3 epochs):
  - `openai/gsm8k` test (`n=1319`, 3 seeds `42,43,44`, `T=0.6`): Base `77.41%` → Ep2 (`checkpoint-432`) **`62.62%` (`-14.78 pts`)**.
  - `google/IFEval` (`n=404`, greedy): `67.08%` → `53.96%` (`-13.12 pts`).
  - **Finding:** Imitating GSM8K's terse human-written answers (`<<...>>` stripped) overwrote Qwen3's native step-by-step CoT.

## 3. Winning Pipeline: Two-Stage On-Policy Goldilocks STaR SFT + Length-Matched DPO

### Stage 1 — On-Policy Goldilocks STaR LoRA SFT
- `build_gsm8k_onpolicy.py`: Sampled `k=4` from `Qwen/Qwen3-1.7B` on 3,500 clean GSM8K train prompts (`T=0.7`, `max_new_tokens=512`): `745` Goldilocks (1–3/4 pass), `2,470` all-pass, `285` all-fail → **1,569 SFT rows** (all 745 Goldilocks + 824 all-pass replay).
- LoRA SFT (`cfbench-qwen3-1.7b-gsm8k-onpolicy.yaml`, `r=32`, `alpha=64`, `rslora`, `lr=1e-5`, 2 epochs):
  - `gsm8k_dev.jsonl` (`n=500`, greedy): Base `81.20%` → **Ep1 `83.80%` (`+2.60 pts`)** vs Ep2 `83.40%`.
  - `openai/gsm8k` test (`n=1319`, 3 seeds `T=0.6`): Base `77.41%` → **Ep1 `78.52%` (`+1.11 pts`)**.
  - `google/IFEval` (`n=404`, greedy): `67.08%` → **`68.81%` (`+1.73 pts`)**.

### Stage 2 — Length-Matched On-Policy DPO
- `build_gsm8k_dpo.py`: Sampled `k=4` from Stage 1 Ep1 on **3,469 disjoint** clean GSM8K train prompts (`T=0.8`) → **700 `(chosen=shortest pass, rejected=closest-length fail)` pairs**.
- LoRA DPO (`cfbench-qwen3-1.7b-gsm8k-dpo.yaml`, `beta=0.1`, `lr=5e-6`, 1 epoch):
  - `gsm8k_dev.jsonl` (`n=500`, greedy): Stage 1 `83.80%` → **DPO `87.20%` (`+3.40 pts`, 95% CI `+0.56 to +6.24`)**.
  - `openai/gsm8k` test (`n=1319`, 3 seeds `42,43,44`, `T=0.6`): Base `77.41%` (`76.65 / 77.86 / 77.71`, truncated `4.12%`) → **DPO `81.70%` (`81.43 / 81.50 / 82.18`, truncated `1.84%`)**, **`+4.30 pts`** (95% CI `+2.80 to +5.79`, 231 gained vs 139 lost).
  - `openai/gsm8k` test (`n=1319`, greedy `T=0.0`): Base `77.41%` (`1021/1319`) → **DPO `81.58%` (`1076/1319`, `+4.17 pts`)**, truncated `4.93%` → `2.20%`.
  - `google/IFEval` (`n=404`, greedy): Base `67.08%` strict (`71.78%` loose) → **DPO `67.57%` strict (`72.77%` loose, `+0.50 pts`)** — zero regression.

Published:
- Model: `DevGwardo/qwen3-1.7b-gsm8k-halo`
- Dataset: `DevGwardo/halo-gsm8k-qwen3-dataset`
