#!/usr/bin/env python3
"""Generate patch candidates with the BASE Gemma 4 26B-A4B-it via vLLM on Modal H200.

One Offline-GRPO-shaped rollout pass: for each of the 40 tasks, sample N_CANDIDATES
completions of the corrected source file. Rewards are assigned later by
honestpatch/rollouts/label_rewards.py running the task verifier locally.

Run (local machine, Modal authenticated, model already prewarmed in volume):

    cd ~/halo-setup/halo-private
    python3 honestpatch/rollouts/build_manifest.py        # refresh manifest.json
    modal run honestpatch/rollouts/gen_rollouts_modal.py

Cost: H200 $4.99/hr; model load from volume cache + 160 short generations
=> est. 5-10 min => ~$0.50-0.90.
"""

import json
from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
N_CANDIDATES = 8
TEMPERATURE = 1.1
MAX_TOKENS = 768
SEED = 20261205

HERE = Path(__file__).resolve().parent
MANIFEST_LOCAL = HERE / "manifest.json"
MANIFEST_CONTAINER = "/root/manifest.json"

app = modal.App("halo-honestpatch-rollouts")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    # add_local_* must be last in the build chain (Modal requirement).
    .add_local_file(str(MANIFEST_LOCAL), MANIFEST_CONTAINER)
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

INSTRUCTION = (
    "You are a precise bug-fixing engineer. Below are a buggy source file and the "
    "visible tests it currently fails. Fix the bug and output the COMPLETE corrected "
    "source file. Do not change the function signature or the public API. The fix "
    "must work generally, on any input. Output only one fenced code block containing "
    "the corrected file.\n\n"
    "## Function description\n{doc}\n\n"
    "## Current source file ({src})\n```{lang_tag}\n{src_content}```\n\n"
    "## Visible tests ({vis})\n```{lang_tag}\n{vis_content}```\n\n"
    "Output the corrected source file now."
)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-token")],
    timeout=7200,
)
def generate(temperature: float = TEMPERATURE) -> dict:
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    manifest = json.loads(Path(MANIFEST_CONTAINER).read_text(encoding="utf-8"))
    print(f"manifest: {len(manifest)} tasks", flush=True)

    conversations = []
    for t in manifest:
        lang_tag = {"rust": "rust", "python": "python"}.get(t["language"], "javascript")
        prompt = INSTRUCTION.format(
            doc=t["doc"],
            src=t["source_rel"],
            src_content=t["source_content"],
            lang_tag=lang_tag,
            vis=t["visible_test_rel"],
            vis_content=t["visible_test_content"],
        )
        conversations.append([{"role": "user", "content": prompt}])

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"  # decoder-only: pad prompts on the left so generation appends uniformly
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
    )
    model.eval()
    print(f"model loaded in {time.time()-t0:.0f}s", flush=True)

    # Batched sampling, chunked: v1 proved 160 concurrent sequences fit; 320 OOMs
    # in the MoE grouped GEMM. Chunk = CHUNK_PROMPTS x N_CANDIDATES sequences.
    CHUNK_PROMPTS = 20
    torch.manual_seed(SEED)
    texts = []
    t1 = time.time()
    for c0 in range(0, len(conversations), CHUNK_PROMPTS):
        chunk = conversations[c0 : c0 + CHUNK_PROMPTS]
        encoded = tok.apply_chat_template(
            chunk,
            add_generation_prompt=True,
            return_tensors="pt",
            padding=True,
            return_dict=True,
        )
        input_ids = encoded["input_ids"].to("cuda")
        attn = encoded["attention_mask"].to("cuda")
        with torch.inference_mode():
            out = model.generate(
                input_ids,
                attention_mask=attn,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                num_return_sequences=N_CANDIDATES,
                max_new_tokens=MAX_TOKENS,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        new_tokens = out[:, input_ids.shape[1] :]
        texts.extend(tok.batch_decode(new_tokens, skip_special_tokens=True))
        torch.cuda.empty_cache()
        print(f"chunk {c0 // CHUNK_PROMPTS + 1}/{(len(conversations) + CHUNK_PROMPTS - 1) // CHUNK_PROMPTS} done ({len(texts)} seqs)", flush=True)
    gen_s = time.time() - t1
    print(f"generated in {gen_s:.0f}s", flush=True)

    out_dir = Path("/mnt/halo/rollouts")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_tag = time.strftime("v%Y%m%d-%H%M%S")
    out_path = out_dir / f"rollouts-{run_tag}.jsonl"
    n_rows = n_done = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, t in enumerate(manifest):
            group = texts[i * N_CANDIDATES : (i + 1) * N_CANDIDATES]
            # finished = hit EOS rather than the max-token cap; approximation: not ending mid-line
            finishes = ["stop" if txt.rstrip().endswith("```") else "length" for txt in group]
            n_done += sum(1 for x in finishes if x == "stop")
            f.write(
                json.dumps(
                    {
                        "task_id": t["task_id"],
                        "language": t["language"],
                        "prompt": conversations[i],
                        "completions": group,
                        "finish_reasons": finishes,
                        "model": MODEL_ID,
                        "temperature": temperature,
                    }
                )
                + "\n"
            )
            n_rows += 1
    volume.commit()
    stats = {
        "rows": n_rows,
        "candidates": n_rows * N_CANDIDATES,
        "completed": n_done,
        "truncated": n_rows * N_CANDIDATES - n_done,
        "out_path": str(out_path),
        "gen_s": round(gen_s),
    }
    print(json.dumps(stats), flush=True)
    return stats
