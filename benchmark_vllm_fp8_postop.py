"""Benchmark Llama-sized FP8 MLP paths with and without vLLM's fused post-op.

Run on B200 with vLLM installed and the project repository on PYTHONPATH.
"""

import argparse
import json
import statistics

import torch
import torch.nn.functional as F
import vllm
import vllm._custom_ops  # Registers vLLM's CUDA operators.

from integration.build_extensions import build_optimized_extensions
from integration.fp8_mlp import custom_decode_mlp, interleave_gate_up_weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 4, 16, 64])
    parser.add_argument("--rounds", type=int, default=100)
    args = parser.parse_args()
    if args.rounds < 2 or min(args.rows) < 1:
        parser.error("Use at least two rounds and positive row counts.")
    if torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("B200 (SM100) is required for this comparison.")

    fused_op = getattr(torch.ops._C, "silu_and_mul_quant", None)
    if fused_op is None:
        raise RuntimeError("This vLLM build lacks the fused static FP8 SwiGLU op.")

    torch.manual_seed(123)
    fp8 = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8).max
    width = 28672
    hidden = 8192
    multiplier = 32.0
    scale = torch.tensor([1.0 / multiplier], device="cuda", dtype=torch.float32)
    gate_up_alpha = 1.0e-5
    gemm_scale = torch.tensor(gate_up_alpha, device="cuda", dtype=torch.float32)
    down_scale = scale.reshape(())
    one = torch.ones((), device="cuda", dtype=torch.float32)
    direct, warp, _, down = build_optimized_extensions()

    def random_fp8(*shape):
        return (torch.randn(shape, device="cuda", dtype=torch.float16) * 16).to(fp8)

    weight = random_fp8(2 * width, hidden)
    interleaved = interleave_gate_up_weight(weight)
    down_weight = random_fp8(hidden, width)
    weight_t = weight.t()
    down_weight_t = down_weight.t()
    running_amax = torch.zeros(1, device="cuda")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    results = []

    for rows in args.rows:
        activation = random_fp8(rows, hidden)

        def gate_up():
            return torch._scaled_mm(
                activation, weight_t, scale_a=gemm_scale, scale_b=one,
                out_dtype=torch.bfloat16,
            )

        def down_projection(value):
            return torch._scaled_mm(
                value, down_weight_t, scale_a=down_scale, scale_b=one,
                out_dtype=torch.bfloat16,
            )

        def reference():
            gate, up = gate_up().chunk(2, dim=-1)
            value = F.silu(gate.float()) * up.float()
            quantized = (value * multiplier).clamp(-fp8_max, fp8_max).to(fp8)
            return down_projection(quantized)

        def fused():
            packed = gate_up()
            fused_out = torch.empty((rows, width), dtype=fp8, device="cuda")
            fused_op(fused_out, packed, scale)
            return down_projection(fused_out)

        def custom():
            return custom_decode_mlp(
                activation, interleaved, down_weight,
                gate_up_alpha, multiplier, 1.0 / multiplier,
                running_amax, direct, down, warp,
            )

        expected = reference().float()
        paths = {"pytorch": reference, "cublaslt_vllm_postop": fused, "custom": custom}
        relative_l2 = {}
        for name in ("cublaslt_vllm_postop", "custom"):
            error = (
                (paths[name]().float() - expected).norm()
                / expected.norm().clamp_min(1e-12)
            ).item()
            if not (error <= 0.04):
                raise RuntimeError(f"Parity check failed for {name} at M={rows}: {error}")
            relative_l2[name] = error

        samples = {name: [] for name in paths}
        for _ in range(10):
            for fn in paths.values():
                fn()
        torch.cuda.synchronize()

        for index in range(args.rounds):
            names = tuple(paths)
            offset = index % len(names)
            order = names[offset:] + names[:offset]
            for name in order:
                start.record()
                output = paths[name]()
                end.record()
                end.synchronize()
                samples[name].append(start.elapsed_time(end))
                del output

        results.append(
            {
                "M": rows,
                "relative_l2": relative_l2,
                "median_ms": {
                    name: statistics.median(times) for name, times in samples.items()
                },
                "samples_ms": samples,
            }
        )

    print(
        json.dumps(
            {
                "scope": "warm standalone MLP, using vLLM only for the fused post-op",
                "amax": "custom path tracks running amax; the two references omit it",
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "vllm": vllm.__version__,
                "intermediate_size": width,
                "quant_multiplier": multiplier,
                "gate_up_alpha": gate_up_alpha,
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
