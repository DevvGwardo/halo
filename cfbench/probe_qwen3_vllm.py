#!/usr/bin/env python3
"""Gate 4 vLLM probe for `Qwen/Qwen3-1.7B` on one H200 (the ft-hf pivot).

`Inkling-2-Mini` cannot be served by `halo:vllm-0.1.dev25249` (its `inkling2_loop`
architecture is unknown to the image's transformers; see `gate4_vllm_probe.json`).
The first pivot candidate, `Qwen3.5-2B`, starts but dies in the Gated-DeltaNet
warmup kernel on Hopper (`CUDA error: no kernel image is available for execution
on the device`), so the probe moved to classic Qwen3, which Halo ships examples
for and vLLM supports on Hopper. It downloads the model into the `halo-runs` HF
cache, serves it with `vllm serve`, and measures startup plus fixed-length decode
throughput across batch sizes - the same gate that failed for Inkling.

    modal run cfbench/probe_qwen35_vllm.py
    modal run cfbench/probe_qwen35_vllm.py --batches 1,8,56 --ntok 128
"""

from __future__ import annotations

import modal

MODEL_ID = "Qwen/Qwen3-1.7B"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249"

app = modal.App("halo-cfbench-qwen3-vllm-probe")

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
    # its runtime dependencies are never added to sys.path; install the matching client.
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "VLLM_CACHE_ROOT": "/mnt/halo/cfbench_qwen35/cache/vllm",
            "TRITON_CACHE_DIR": "/mnt/halo/cfbench_qwen35/cache/triton",
            "TOKENIZERS_PARALLELISM": "false",
            # /pkg first: Modal's bootstrap sitecustomize must win over the Halo one.
            "PYTHONPATH": "/pkg:/opt/vllm_patches:/opt/nccl_compat",
            "VLLM_SERVER_DEV_MODE": "0",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="B200", volumes={"/mnt/halo": volume}, timeout=5400)
def probe(
    model: str = MODEL_ID,
    max_model_len: int = 16384,
    batches: str = "1,8,32,56",
    ntok: int = 128,
    port: int = 8000,
    startup_timeout: int = 1500,
) -> dict:
    """Download (if needed), serve, then measure decode throughput."""
    import json
    import subprocess
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    root = Path("/mnt/halo")
    out_dir = root / "cfbench_qwen35"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("tmp", "cfbench_qwen35/cache/vllm", "cfbench_qwen35/cache/triton"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    # 1. Fetch the weights into the persistent HF cache if they are not there yet.
    from huggingface_hub import snapshot_download

    t_dl = time.time()
    model_path = Path(snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "tokenizer*"]))
    download_s = time.time() - t_dl
    weights = sorted(model_path.glob("*.safetensors"))
    weights_gb = sum(f.stat().st_size for f in weights) / 1e9
    print(f"model: {model_path} ({len(weights)} safetensors, {weights_gb:.1f} GB, download {download_s:.0f}s)", flush=True)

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
        "--served-model-name", "qwen3-1.7b",
        "--port", str(port),
        "--dtype", "auto",
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", "0.90",
        "--enable-prefix-caching",
        "--disable-log-requests",
    ]
    attempts = [
        ("plain", []),
    ]

    report: dict = {
        "served": False,
        "model_id": model,
        "model_path": str(model_path),
        "download_s": round(download_s, 1),
        "weight_files": len(weights),
        "weight_files_gb": round(weights_gb, 1),
        "vllm_image": VLLM_IMAGE,
        "max_model_len": max_model_len,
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
        except Exception as exc:
            print(f"AutoTokenizer failed ({exc.__class__.__name__}: {exc}); using AutoProcessor", flush=True)
            tok = AutoProcessor.from_pretrained(str(model_path)).tokenizer

        def make_prompt(i: int) -> str:
            a, b = i % 13 + 2, i % 7 + 3
            content = (
                f"Write a Python function f{i}(n, m) that returns {a} * n + {b} * m for integers n and m. "
                f"It must handle negative values. Give the code, then one example call with its output."
            )
            return tok.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            )

        report["models_endpoint"] = json.loads(get("/v1/models")[1])
        report["sample_prompt"] = make_prompt(0)

        def one(i: int) -> dict:
            t0 = time.time()
            resp = post(
                "/v1/completions",
                {
                    "model": "qwen3-1.7b",
                    "prompt": make_prompt(i),
                    "max_tokens": ntok,
                    "temperature": 0.0,
                    "ignore_eos": True,
                },
            )
            usage = resp.get("usage", {})
            return {
                "ok": True,
                "seconds": time.time() - t0,
                "completion_tokens": usage.get("completion_tokens"),
            }

        results = {}
        for b in [int(x) for x in batches.split(",") if x.strip()]:
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=b) as pool:
                rows = list(pool.map(one, range(b)))
            wall = time.time() - t0
            toks = sum(r["completion_tokens"] or 0 for r in rows)
            results[b] = {
                "batch": b,
                "wall_s": round(wall, 2),
                "completion_tokens": toks,
                "tokens_per_s": round(toks / wall, 2) if wall else None,
                "per_sequence_s": round(wall / b, 3),
                "ok": sum(1 for r in rows if r["ok"]),
            }
            print(f"batch {b}: {results[b]}", flush=True)
        report["decode"] = results

        sample = post(
            "/v1/completions",
            {
                "model": "qwen3-1.7b",
                "prompt": make_prompt(0),
                "max_tokens": 256,
                "temperature": 0.6,
                "top_p": 0.95,
            },
        )
        report["sample_output"] = (sample.get("choices") or [{}])[0].get("text", "")[:2000]
        return report
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
        if report.get("served"):
            (out_dir / "gate4_vllm_probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"wrote {out_dir / 'gate4_vllm_probe.json'}", flush=True)
        volume.commit()


@app.local_entrypoint()
def main(batches: str = "1,8,32,56", ntok: int = 128) -> None:
    report = probe.remote(batches=batches, ntok=ntok)
    import json

    print(json.dumps({k: v for k, v in report.items() if k != "serve_attempts"}, indent=2)[:6000])
