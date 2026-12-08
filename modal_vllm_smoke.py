"""Run the standalone FP8 MLP comparison on one Modal B200."""

import os
from pathlib import Path

import modal


HERE = Path(__file__).resolve().parent
REMOTE = "/workspace/blackwell_fp8_mlp"

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "build-essential", "cmake")
    .pip_install("uv", "ninja")
    .run_commands(
        "uv pip install --system vllm==0.32.0 "
        "--extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend=cu129",
        "git clone https://github.com/NVIDIA/cutlass.git /opt/cutlass",
        "git -C /opt/cutlass checkout ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e",
    )
    .env(
        {
            "CUTLASS_PATH": "/opt/cutlass",
            "CUDA_HOME": "/usr/local/cuda",
            "TORCH_CUDA_ARCH_LIST": "10.0a",
            "MAX_JOBS": "4",
            "PYTHONPATH": REMOTE,
        }
    )
)

if modal.is_local():
    repo_setting = os.environ.get("BLACKWELL_MLP_REPO")
    if not repo_setting:
        raise ValueError("Set BLACKWELL_MLP_REPO to the Blackwell FP8 MLP repository.")
    repo = Path(repo_setting).resolve()
    if not (repo / "integration" / "build_extensions.py").is_file():
        raise ValueError(f"Blackwell FP8 MLP sources were not found in {repo}.")
    image = image.add_local_dir(
        repo / "integration", f"{REMOTE}/integration", ignore=["**/__pycache__/**"]
    ).add_local_file(HERE / "benchmark_vllm_fp8_postop.py", f"{REMOTE}/benchmark.py")
    image = image.add_local_file(HERE / "benchmark_vllm_model.py", f"{REMOTE}/model_bench.py")

app = modal.App("blackwell-fp8-vllm-smoke", image=image)
model_cache = modal.Volume.from_name("blackwell-vllm-model-cache", create_if_missing=True)


@app.function(gpu="B200", cpu=8, memory=32768, timeout=900)
def smoke(rows: list[int], rounds: int) -> str:
    import subprocess
    import sys

    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(gpu)
    result = subprocess.run(
        [
            sys.executable, "-u", f"{REMOTE}/benchmark.py",
            "--rows", *map(str, rows), "--rounds", str(rounds),
        ],
        cwd=REMOTE,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    import json

    payload = json.loads(result.stdout)
    payload["driver_version"] = gpu.rsplit(",", 1)[-1].strip()
    return json.dumps(payload, indent=2) + "\n"


@app.function(gpu="B200", cpu=8, memory=65536, timeout=3600, volumes={"/model-cache": model_cache})
def stock_model(probe: bool = False, parity: bool = False, ab: bool = False, diagnose: bool = False, stock_repeat: bool = False, quality: bool = False) -> str:
    import os
    import subprocess
    import sys

    command = [sys.executable, "-u", f"{REMOTE}/model_bench.py"]
    env = {**os.environ, "HF_HOME": "/model-cache"}
    if probe or parity or ab:
        command.append("--ab" if ab else "--parity" if parity else "--probe")
        # The private offline worker must deserialize our local probe callback.
        env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    if diagnose:
        command.append("--diagnose")
    if stock_repeat:
        command.append("--stock-repeat")
    if quality:
        command.append("--quality")
        env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    subprocess.run(
        command,
        env=env,
        check=True,
    )
    return Path("/tmp/vllm_stock_model.json").read_text(encoding="utf-8")


@app.local_entrypoint()
def main(sweep: bool = False, output: str = "", full_model: bool = False, probe: bool = False, parity: bool = False, ab: bool = False, diagnose: bool = False, stock_repeat: bool = False, quality: bool = False):
    if output and Path(output).exists():
        raise FileExistsError(output)
    if full_model and sweep:
        raise ValueError("Choose either --full-model or --sweep.")
    if (probe or parity or ab or stock_repeat or quality) and not full_model:
        raise ValueError("Model benchmark modes require --full-model.")
    if sum((probe, parity, ab, stock_repeat, quality)) > 1:
        raise ValueError("Choose one model benchmark mode.")
    if diagnose and not (full_model and ab):
        raise ValueError("--diagnose requires --full-model --ab.")
    if full_model:
        result = stock_model.remote(probe, parity, ab, diagnose, stock_repeat, quality)
    elif sweep:
        result = smoke.remote([1, 4, 16, 32, 40, 48, 56, 64], 100)
    else:
        result = smoke.remote([64], 20)
    if output:
        with Path(output).open("x", encoding="utf-8") as file:
            file.write(result)
        print(f"Saved {output}")
    else:
        print(result)
