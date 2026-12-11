#!/usr/bin/env python3
"""Gate 4 vLLM probe for `thinkingmachines/Inkling-2-Mini` on one H200.

The stock-transformers probe (`probe_inkling_modal.py`) measured a 42.5 tok/s ceiling at
batch 8: transformers 5.24 offers only eager attention for this model, so the HF path runs
one eager forward per token over 48 layer calls. This probe serves the same cached release
from `halo:vllm-0.1.dev25249`, vLLM's Inkling 2 build, and measures the served engine:
startup to `/health`, fixed-length decode throughput across batch sizes, and one sampled
long generation to check the output is real.

The release's chat template reads no `add_generation_prompt` and appends nothing, so every
prompt is rendered in-process and gets the `<|message_model|>` assistant opener appended,
the same rendering `cfbench/eval.py` uses. Bench requests pin `ignore_eos` so each one
decodes exactly `ntok` tokens and tok/s is a pure decode rate.

    modal run cfbench/probe_inkling_vllm.py
    modal run cfbench/probe_inkling_vllm.py --batches 1,8,56 --ntok 64
"""

from __future__ import annotations

import modal

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249"

app = modal.App("halo-cfbench-inkling-vllm-probe")

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # The vLLM base ships `python3` only; Modal's runtime lookup wants `python` on PATH.
    .run_commands(
        "python3 --version",
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        "python --version",
    )
    # The image's PYTHONPATH puts Halo's sitecustomize first, so Modal's own never runs and
    # its runtime dependencies (grpclib, ...) are never added to sys.path. Installing the
    # matching Modal client lets the runtime import them from the image's own packages.
    # See human-docs/modal.md, "Serving with vLLM".
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TMPDIR": "/mnt/halo/tmp",
            "VLLM_CACHE_ROOT": "/mnt/halo/cfbench_inkling/cache/vllm",
            "TRITON_CACHE_DIR": "/mnt/halo/cfbench_inkling/cache/triton",
            "TOKENIZERS_PARALLELISM": "false",
            # The image ships its own sitecustomize.py on PYTHONPATH (/opt/vllm_patches) for the
            # vLLM runtime patches; Python imports only the first sitecustomize it finds, and
            # Modal's bootstrap needs its own (/pkg/sitecustomize.py appends /__modal/deps, where
            # grpclib and the rest of the client dependencies live). /pkg first fixes the
            # bootstrap; the Halo runtime patches are weight-sync/budget patches this probe
            # does not exercise (the Inkling 2 model patches are baked into the image).
            "PYTHONPATH": "/pkg:/opt/vllm_patches:/opt/nccl_compat",
            # The image turns vLLM's dev routes on for RL weight sync; this server only answers requests.
            "VLLM_SERVER_DEV_MODE": "0",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

# From cfbench/AGENTS.md: stock `model.generate` with eager attention, one H200, 64 new tokens.
HF_BASELINE = {
    "source": "/mnt/halo/cfbench_inkling/gate4_decode_rate.json",
    "note": "stock transformers generate, eager attention, max_new_tokens=64",
    "batch=1 ntok=64 tokens_per_s": 6.5,
    "batch=4 ntok=64 tokens_per_s": 23.8,
    "batch=8 ntok=64 tokens_per_s": 42.5,
    "batch=8 ntok=64 per_sequence_s": 1.51,
}


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=5400)
def probe(
    model: str = MODEL_ID,
    max_model_len: int = 16384,
    batches: str = "1,4,8,16,32,56,112",
    ntok: int = 128,
    port: int = 8000,
    startup_timeout: int = 1200,
) -> dict:
    """Serve the release with `vllm serve`, time startup, then measure decode throughput."""
    import json
    import re
    import subprocess
    import time
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    root = Path("/mnt/halo")
    out_dir = root / "cfbench_inkling"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("tmp", "cfbench_inkling/cache/vllm", "cfbench_inkling/cache/triton"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    # The release is cached at $HF_HOME/hub; serve the snapshot directory itself.
    hub = root / "hf" / "hub" / "models--thinkingmachines--Inkling-2-Mini" / "snapshots"
    snaps = sorted(p for p in hub.iterdir() if p.is_dir()) if hub.is_dir() else []
    if not snaps:
        found = sorted(p for p in (root / "hf" / "hub").glob("**/config.json") if "Inkling-2-Mini" in str(p))
        if not found:
            return {"served": False, "error": f"no Inkling-2-Mini snapshot under {hub}"}
        model_path = found[-1].parent
    else:
        model_path = snaps[-1]
    weights = sorted(model_path.glob("*.safetensors"))
    weights_gb = sum(f.stat().st_size for f in weights) / 1e9
    print(f"model: {model_path} ({len(weights)} safetensors, {weights_gb:.1f} GB)", flush=True)

    # Never ask vLLM for more context than the checkpoint declares.
    try:
        cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except Exception:
        cfg = {}
    declared = None
    for c in (cfg, cfg.get("text_config") or {}, cfg.get("language_config") or {}):
        for key in ("max_position_embeddings", "max_seq_len", "seq_length"):
            v = c.get(key)
            if isinstance(v, int) and v > 0:
                declared = v if declared is None else min(declared, v)
    if declared and declared < max_model_len:
        print(f"clamping max_model_len {max_model_len} -> {declared} (config)", flush=True)
        max_model_len = declared

    env_report = {}
    for label, code in (
        ("vllm", "import vllm; print(vllm.__version__)"),
        (
            "torch",
            "import torch; print(torch.__version__, torch.version.cuda, "
            "torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory // (1 << 30))",
        ),
        (
            "transformers",
            "import transformers; print(transformers.__version__, transformers.__file__)",
        ),
        (
            "inkling_configs",
            "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; "
            "print(sorted(k for k in CONFIG_MAPPING if 'inkling' in k))",
        ),
        (
            "inkling_archs",
            "from vllm.model_executor.models.registry import ModelRegistry; "
            "print(sorted(a for a in ModelRegistry.get_supported_archs() if 'Inkling' in a))",
        ),
    ):
        try:
            p = subprocess.run(["python3", "-c", code], capture_output=True, text=True, timeout=120)
            env_report[label] = (p.stdout or p.stderr).strip()[:2000]
        except Exception as exc:  # diagnostics only, never fatal
            env_report[label] = f"<{exc.__class__.__name__}: {exc}>"
    print("env: " + json.dumps(env_report, indent=2), flush=True)

    def get(path: str, timeout: float = 5.0):
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
            return r.status, r.read().decode()

    def post(path: str, payload: dict, timeout: float = 1800.0) -> dict:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    base_cmd = [
        "vllm", "serve", str(model_path),
        "--served-model-name", "inkling-mini",
        "--port", str(port),
        "--dtype", "auto",
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", "0.90",
        "--moe-backend", "triton",
        "--enable-prefix-caching",
        "--disable-log-requests",
    ]
    # The documented Inkling 2 serving flags first (Makefile `up-vllm-inkling2`); the fallbacks
    # exist because Mini is a different architecture from the Small the target serves.
    attempts = [
        ("inkling2-quant", ["--quantization", "inkling2"]),
        ("inkling2-quant-mm0", ["--quantization", "inkling2", "--limit-mm-per-prompt", '{"image": 0, "video": 0}']),
        ("auto-quant", []),
        # The release's composite `inkling2_loop` config is newer than the image's transformers
        # (5.22.2, vLLM's pin <5.23), but vLLM carries its own Inkling2 config classes and applies
        # `--hf-overrides` before its registry lookup. The Loop class is not in this build's model
        # registry, so the architecture is remapped to Inkling2ForConditionalGeneration.
        (
            "inkling2-hf-override",
            [
                "--quantization",
                "inkling2",
                "--hf-overrides",
                '{"model_type": "inkling2", "architectures": ["Inkling2ForConditionalGeneration"], "quantization_config": null}',
            ],
        ),
        (
            "auto-hf-override",
            [
                "--hf-overrides",
                '{"model_type": "inkling2", "architectures": ["Inkling2ForConditionalGeneration"], "quantization_config": null}',
            ],
        ),
    ]

    report: dict = {
        "served": False,
        "model_id": model,
        "model_path": str(model_path),
        "weight_files": len(weights),
        "weight_files_gb": round(weights_gb, 1),
        "vllm_image": VLLM_IMAGE,
        "env": env_report,
        "max_model_len": max_model_len,
        "hf_baseline": HF_BASELINE,
        "serve_attempts": {},
    }

    proc = None
    log_path = None
    startup_s = None
    try:
        for name, extra in attempts:
            log_path = out_dir / f"gate4_vllm_server_{name}.log"
            cmd = base_cmd + extra
            print(f"\n===== serve attempt {name}: {' '.join(cmd)}", flush=True)
            with open(log_path, "w", encoding="utf-8", buffering=1) as log:
                t_spawn = time.time()
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                while time.time() - t_spawn < startup_timeout:
                    if proc.poll() is not None:
                        break
                    try:
                        if get("/health", timeout=2)[0] == 200:
                            startup_s = time.time() - t_spawn
                            break
                    except Exception:
                        pass
                    time.sleep(5)
            text = log_path.read_text(encoding="utf-8", errors="replace")
            attempt = {"cmd": cmd, "log": str(log_path), "startup_s": None}
            if startup_s is not None:
                attempt["startup_s"] = round(startup_s, 1)
                report["serve_attempts"][name] = attempt
                report["served"] = True
                report["serve_attempt"] = name
                report["cmd"] = cmd
                report["startup_s"] = round(startup_s, 1)
                print(f"vLLM ready in {startup_s:.1f}s ({name})", flush=True)
                break
            attempt["log_tail"] = text[-4000:]
            report["serve_attempts"][name] = attempt
            print(f"attempt {name} failed after {time.time() - t_spawn:.0f}s; log tail:", flush=True)
            print(text[-4000:], flush=True)
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
            proc = None

        if not report["served"]:
            report["error"] = f"vllm serve did not reach /health in any of {[a[0] for a in attempts]}"
            return report

        # Timings vLLM itself logged (model load, engine init, graph capture, ...).
        time_lines = []
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line and re.search(r"(?i)\b(took|elapsed|finished in|capturing|startup)\b", line) and re.search(r"\d", line):
                if line not in time_lines:
                    time_lines.append(line[:300])
        report["startup_time_lines"] = time_lines[:60]
        for line in time_lines:
            print("  " + line, flush=True)

        try:
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=30,
            )
            report["gpu_memory_after_startup"] = smi.stdout.strip()
            print(f"nvidia-smi after startup: {smi.stdout.strip()}", flush=True)
        except Exception as exc:
            report["gpu_memory_after_startup"] = f"<{exc.__class__.__name__}: {exc}>"

        from transformers import AutoProcessor, AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained(str(model_path))
        except Exception as exc:  # a multimodal release can name no direct tokenizer class
            print(f"AutoTokenizer failed ({exc.__class__.__name__}: {exc}); using AutoProcessor", flush=True)
            tok = AutoProcessor.from_pretrained(str(model_path)).tokenizer

        def make_prompt(i: int) -> str:
            a, b = i % 13 + 2, i % 7 + 3
            content = (
                f"Write a Python function f{i}(n, m) that returns {a} * n + {b} * m for integers n and m. "
                f"It must handle negative values. Give the code, then one example call with its output."
            )
            try:
                head = tok.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
                )
            except Exception:
                head = content + "\n"
            return head + "<|message_model|>"

        report["models_endpoint"] = json.loads(get("/models")[1])
        report["sample_prompt"] = make_prompt(0)

        bench_flags = {"ignore_eos": True}

        def one(i: int) -> dict:
            t0 = time.time()
            payload = {
                "model": "inkling-mini",
                "prompt": make_prompt(i),
                "max_tokens": ntok,
                "temperature": 0.0,
            }
            payload.update(bench_flags)
            try:
                resp = post("/v1/completions", payload)
                choice = (resp.get("choices") or [{}])[0]
                return {
                    "ok": True,
                    "seconds": time.time() - t0,
                    "usage": resp.get("usage", {}),
                    "finish_reason": choice.get("finish_reason"),
                }
            except Exception as exc:
                body = ""
                if isinstance(exc, urllib.error.HTTPError):
                    try:
                        body = exc.read().decode()[:1000]
                    except Exception:
                        pass
                return {"ok": False, "seconds": time.time() - t0, "error": f"{exc.__class__.__name__}: {exc} {body}".strip()}

        # Warm-up: first request pays lazy kernel compile / graph replay cost.
        warm = one(0)
        if not warm["ok"] and "400" in warm.get("error", ""):
            print(f"warmup with ignore_eos refused, retrying without: {warm['error'][:300]}", flush=True)
            bench_flags.clear()
            warm = one(0)
        report["warmup"] = {
            "ok": warm["ok"],
            "seconds": round(warm["seconds"], 2),
            "error": warm.get("error", ""),
            "usage": warm.get("usage", {}),
        }
        print(f"warmup: {json.dumps(report['warmup'])}", flush=True)

        bench = {}
        for batch in [int(b) for b in batches.split(",") if b.strip()]:
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=batch) as ex:
                outs = list(ex.map(one, range(batch)))
            wall = time.time() - t0
            ok = [o for o in outs if o["ok"]]
            toks = sum(int((o.get("usage") or {}).get("completion_tokens") or 0) for o in ok)
            lat = sorted(o["seconds"] for o in ok)
            label = f"batch={batch} ntok={ntok}"
            bench[label] = {
                "wall_s": round(wall, 2),
                "requests_ok": len(ok),
                "requests_failed": len(outs) - len(ok),
                "completion_tokens": toks,
                "tokens_per_s": round(toks / wall, 1) if wall > 0 else 0.0,
                "per_request_s": {
                    "min": round(lat[0], 2) if lat else None,
                    "median": round(lat[len(lat) // 2], 2) if lat else None,
                    "max": round(lat[-1], 2) if lat else None,
                },
                "min_completion_tokens": min(((o.get("usage") or {}).get("completion_tokens") or 0) for o in ok) if ok else None,
                "max_completion_tokens": max(((o.get("usage") or {}).get("completion_tokens") or 0) for o in ok) if ok else None,
                "finish_reasons": sorted({str(o.get("finish_reason")) for o in ok}),
                "errors": [o["error"] for o in outs if not o["ok"]][:3],
            }
            print(
                f"{label}: {bench[label]['tokens_per_s']} tok/s, {wall:.2f}s wall, "
                f"{len(ok)}/{len(outs)} ok, median {bench[label]['per_request_s']['median']}s/request, "
                f"finish {bench[label]['finish_reasons']}",
                flush=True,
            )
        report["bench"] = bench

        # One sampled long generation, the same prompt the HF probe used, to check the output is real.
        t0 = time.time()
        sample = post(
            "/v1/completions",
            {
                "model": "inkling-mini",
                "prompt": make_prompt(0),
                "max_tokens": 512,
                "temperature": 0.6,
                "top_p": 0.95,
            },
        )
        sample_s = time.time() - t0
        choice = (sample.get("choices") or [{}])[0]
        text = choice.get("text") or ""
        usage = sample.get("usage", {})
        report["sample_generation"] = {
            "seconds": round(sample_s, 2),
            "completion_tokens": usage.get("completion_tokens"),
            "tokens_per_s": round(int(usage.get("completion_tokens") or 0) / sample_s, 1) if sample_s else None,
            "finish_reason": choice.get("finish_reason"),
            "head": text[:800],
            "tail": text[-400:],
        }
        print("\n===== sample generation =====", flush=True)
        print(json.dumps(report["sample_generation"], indent=2), flush=True)

        rows = [v for k, v in bench.items() if k.startswith("batch=8 ")]
        if rows:
            report["speedup_vs_hf_batch8"] = round(rows[0]["tokens_per_s"] / HF_BASELINE["batch=8 ntok=64 tokens_per_s"], 1)
        return report
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=60)
        (out_dir / "gate4_vllm_probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        volume.commit()


@app.local_entrypoint()
def main(batches: str = "1,4,8,16,32,56,112", ntok: int = 128) -> None:
    import json

    report = probe.remote(batches=batches, ntok=ntok)
    keys = ("served", "serve_attempt", "startup_s", "bench", "sample_generation", "speedup_vs_hf_batch8", "error")
    print(json.dumps({k: report.get(k) for k in keys if k in report}, indent=2))
