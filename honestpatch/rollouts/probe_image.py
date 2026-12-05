"""CPU probe: find where the Halo image keeps python/vllm. No GPU billed."""
import modal

app = modal.App("halo-image-probe")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HALO_IN_CONTAINER": "1"})
)

PROBE = r"""
set -x
python3 -c "import torch; print('TORCH_OK', torch.__version__)" 2>&1 | tail -1
python3 -c "import vllm; print('VLLM_OK', vllm.__version__)" 2>&1 | tail -1
python3 -c "import transformers; print('TF_OK', transformers.__version__)" 2>&1 | tail -1
ls -d /usr/local/lib/python3*/dist-packages /usr/lib/python3/dist-packages 2>/dev/null || true
ls /usr/local/lib/python3*/dist-packages 2>/dev/null | grep -iE '^(vllm|torch|transformers)' | head -10
find / -maxdepth 8 -name "vllm" -type d 2>/dev/null | grep -v node_modules | head -3
"""


@app.function(image=image, timeout=600)
def probe() -> str:
    import subprocess

    p = subprocess.run(["bash", "-lc", PROBE], capture_output=True, text=True, shell=False)
    print(p.stdout)
    print("===STDERR===")
    print(p.stderr)
    return "done"
