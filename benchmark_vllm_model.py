"""Measure stock vLLM generation with a fixed Llama 70B FP8 workload."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import time
from types import MethodType
from urllib.request import urlopen

import torch
import vllm
from vllm import LLM, SamplingParams


MODEL = "RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8"
REVISION = "62a997cc3bed10bb22fe55f7da0a03dcb13230ca"
BATCHES = (1, 4, 16, 64)
INPUT_TOKENS = 128
OUTPUT_TOKENS = 32
REPEATS = 3
GSM8K_TEST = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)


def extract_answer(text):
    matches = re.findall(r"(?m)####[ \t]*(-?[0-9][0-9,]*)[ \t]*\.?[ \t]*\r?$", text)
    return int(matches[-1].replace(",", "")) if matches else None


def evaluate_quality(engine):
    with urlopen(GSM8K_TEST, timeout=30) as response:
        raw = response.read()
    dataset = [json.loads(line) for line in raw.splitlines()]
    indices = random.Random(123).sample(range(len(dataset)), 64)
    tokenizer = engine.get_tokenizer()
    sampling = SamplingParams(temperature=0, max_tokens=512)
    rows = []
    for offset in range(0, len(indices), 16):
        cases = indices[offset:offset + 16]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": (
                    dataset[index]["question"]
                    + "\nSolve the problem and finish with a line formatted as #### <integer>."
                )}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for index in cases
        ]
        results = {}
        before = sum(engine.apply_model(custom_call_count))
        for enabled in (False, True):
            engine.apply_model(lambda model: set_custom_mlps(model, enabled))
            results["custom" if enabled else "stock"] = engine.generate(
                prompts, sampling, use_tqdm=False,
                tokenization_kwargs={"add_special_tokens": False},
            )
        if sum(engine.apply_model(custom_call_count)) <= before:
            raise RuntimeError("The custom MLP was never selected for this group.")
        for index, stock, custom in zip(cases, results["stock"], results["custom"], strict=True):
            gold = extract_answer(dataset[index]["answer"])
            if gold is None:
                raise RuntimeError(f"Could not parse gold answer for test row {index}.")
            stock_answer = extract_answer(stock.outputs[0].text)
            custom_answer = extract_answer(custom.outputs[0].text)
            rows.append({
                "test_index": index,
                "expected": gold,
                "stock_answer": stock_answer,
                "custom_answer": custom_answer,
                "stock_correct": stock_answer == gold,
                "custom_correct": custom_answer == gold,
                "stock_completion": stock.outputs[0].text,
                "custom_completion": custom.outputs[0].text,
                "stock_finish_reason": stock.outputs[0].finish_reason,
                "custom_finish_reason": custom.outputs[0].finish_reason,
            })
    return {
        "dataset": "GSM8K test (random subset, seed 123)",
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "max_output_tokens": sampling.max_tokens,
        "stock_correct": sum(row["stock_correct"] for row in rows),
        "custom_correct": sum(row["custom_correct"] for row in rows),
        "stock_only_correct": sum(row["stock_correct"] and not row["custom_correct"] for row in rows),
        "custom_only_correct": sum(row["custom_correct"] and not row["stock_correct"] for row in rows),
        "stock_unparsed": sum(row["stock_answer"] is None for row in rows),
        "custom_unparsed": sum(row["custom_answer"] is None for row in rows),
        "stock_length_limited": sum(row["stock_finish_reason"] == "length" for row in rows),
        "custom_length_limited": sum(row["custom_finish_reason"] == "length" for row in rows),
        "results": rows,
    }


def inspect_mlp_layout(model):
    """Report the loaded representation for every dense Llama MLP layer."""
    layouts = {}
    for module in model.modules():
        if type(module).__name__ != "LlamaMLP":
            continue
        layout = {}
        for name in ("gate_up_proj", "down_proj"):
            projection = getattr(module, name)
            tensors = {}
            for attr in ("weight", "weight_scale", "input_scale"):
                tensor = getattr(projection, attr, None)
                if isinstance(tensor, torch.Tensor):
                    tensors[attr] = {
                        "shape": list(tensor.shape),
                        "stride": list(tensor.stride()),
                        "dtype": str(tensor.dtype),
                    }
                    if attr.endswith("scale") and tensor.numel() <= 4:
                        tensors[attr]["values"] = tensor.detach().float().flatten().tolist()
            layout[name] = tensors
        layouts[len(layouts)] = layout
    if not layouts:
        raise RuntimeError("No loaded LlamaMLP layers were found.")
    return layouts


@torch.inference_mode()
def check_real_weight_parity(model):
    from integration.build_extensions import build_optimized_extensions
    from integration.fp8_mlp import custom_decode_mlp, interleave_gate_up_weight

    mlp = next(module for module in model.modules() if type(module).__name__ == "LlamaMLP")
    gate_up, down_proj = mlp.gate_up_proj, mlp.down_proj
    gate_weight = gate_up.weight.t().contiguous()
    down_weight = down_proj.weight.t().contiguous()
    for weight, shape in ((gate_weight, (57344, 8192)), (down_weight, (8192, 28672))):
        if weight.shape != shape or weight.dtype != torch.float8_e4m3fn:
            raise RuntimeError(f"Unexpected loaded FP8 weight: {weight.shape}, {weight.dtype}")
    gate_input = float(gate_up.input_scale.item())
    down_input = float(down_proj.input_scale.item())
    gate_alpha = gate_input * float(gate_up.weight_scale.item())
    down_alpha = down_input * float(down_proj.weight_scale.item())
    interleaved = interleave_gate_up_weight(gate_weight)
    direct, warp, _, down = build_optimized_extensions()
    rng = torch.Generator(device=gate_weight.device).manual_seed(123)
    amax = torch.zeros(1, device=gate_weight.device, dtype=torch.float32)
    from vllm import _custom_ops as ops

    rows = []
    for m in BATCHES:
        x = torch.randn((m, 8192), device=gate_weight.device, dtype=torch.bfloat16, generator=rng)
        expected = mlp(x).float()
        x_fp8, _ = ops.scaled_fp8_quant(x, scale=gate_up.input_scale.reshape(1))
        actual = custom_decode_mlp(
            x_fp8, interleaved, down_weight, gate_alpha, 1 / down_input,
            down_alpha, amax, direct, down, warp,
        ).float()
        error = ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()
        rows.append({"M": m, "relative_l2": error, "passed": error <= 0.04})
    return rows


@torch.inference_mode()
def set_custom_mlps(model, enabled):
    from integration.build_extensions import build_optimized_extensions
    from integration.fp8_mlp import custom_decode_mlp, interleave_gate_up_weight
    from vllm import _custom_ops as ops

    layers = [layer for layer in model.modules() if type(layer).__name__ == "LlamaMLP"]
    if len(layers) != 80:
        raise RuntimeError(f"Expected 80 Llama MLP layers, found {len(layers)}")
    if enabled and not hasattr(layers[0], "_custom_mlp_forward"):
        direct, warp, _, down = build_optimized_extensions()

        def prepare(layer):
            gate, proj = layer.gate_up_proj, layer.down_proj
            gate_weight, down_weight = gate.weight.t(), proj.weight.t()
            if (
                gate_weight.shape != (57344, 8192)
                or down_weight.shape != (8192, 28672)
                or gate_weight.dtype != torch.float8_e4m3fn
                or down_weight.dtype != torch.float8_e4m3fn
                or any(t.numel() != 1 for t in (
                    gate.input_scale, gate.weight_scale, proj.input_scale, proj.weight_scale
                ))
            ):
                raise RuntimeError("Unexpected FP8 projection weights or scales.")
            packed = interleave_gate_up_weight(gate_weight.contiguous())
            down_weight = down_weight.contiguous()
            scale = gate.input_scale.reshape(1)
            alpha = scale.item() * gate.weight_scale.item()
            product_scale = proj.input_scale.item()
            down_alpha = product_scale * proj.weight_scale.item()
            amax = torch.zeros(1, device=packed.device, dtype=torch.float32)
            stock = layer.forward

            def forward(self, x):
                if x.ndim != 2 or not 1 <= x.shape[0] <= 64 or not x.is_contiguous():
                    return stock(x)
                self._custom_mlp_calls += 1
                quantized, _ = ops.scaled_fp8_quant(x, scale=scale)
                return custom_decode_mlp(
                    quantized, packed, down_weight, alpha, 1 / product_scale,
                    down_alpha, amax, direct, down, warp,
                )

            layer._stock_mlp_forward = stock
            layer._custom_mlp_forward = MethodType(forward, layer)
            layer._custom_mlp_calls = 0

        for layer in layers:
            prepare(layer)
    for layer in layers:
        if enabled:
            layer.forward = layer._custom_mlp_forward
        elif hasattr(layer, "_stock_mlp_forward"):
            layer.forward = layer._stock_mlp_forward
    return len(layers)


def custom_call_count(model):
    return sum(getattr(layer, "_custom_mlp_calls", 0) for layer in model.modules())


def install_custom_and_measure_memory(model):
    # Build first so module initialization is excluded from the packing delta.
    from integration.build_extensions import build_optimized_extensions

    build_optimized_extensions()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    layers = set_custom_mlps(model, True)
    torch.cuda.synchronize()
    return {
        "layers": layers,
        "extra_allocated_bytes": torch.cuda.memory_allocated() - before,
    }


def per_request_tpot_ms(outputs):
    times = []
    for output in outputs:
        metrics = output.metrics
        generated = len(output.outputs[0].token_ids)
        if metrics is None or generated < 2 or not 0 < metrics.first_token_ts < metrics.last_token_ts:
            raise RuntimeError("vLLM did not report valid first/last token timestamps.")
        times.append(1000 * (metrics.last_token_ts - metrics.first_token_ts) / (generated - 1))
    return times


def first_token_divergences(stock_outputs, custom_outputs):
    """Compare greedy decisions only while both paths share the same prefix."""
    divergences = []
    for request_index, (stock, custom) in enumerate(zip(stock_outputs, custom_outputs, strict=True)):
        stock, custom = stock.outputs[0], custom.outputs[0]
        for position, (stock_id, custom_id) in enumerate(
            zip(stock.token_ids, custom.token_ids, strict=True)
        ):
            if stock_id == custom_id:
                continue
            entry = {"request_index": request_index, "output_token_index": position}
            for mode, output, chosen in (
                ("stock", stock, stock_id), ("custom", custom, custom_id)
            ):
                ranked = sorted(
                    output.logprobs[position].items(),
                    key=lambda item: item[1].logprob,
                    reverse=True,
                )
                entry[mode] = {
                    "chosen_token_id": chosen,
                    "top_logprobs": [
                        {"token_id": token, "logprob": score.logprob}
                        for token, score in ranked[:2]
                    ],
                    "top_two_gap": (
                        ranked[0][1].logprob - ranked[1][1].logprob
                        if len(ranked) >= 2 else None
                    ),
                }
            divergences.append(entry)
            break
    return divergences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--ab", action="store_true")
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--stock-repeat", action="store_true")
    parser.add_argument("--quality", action="store_true")
    args = parser.parse_args()
    if args.diagnose and not args.ab:
        parser.error("--diagnose requires --ab")
    engine = LLM(
        model=MODEL,
        revision=REVISION,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=1024 if args.quality else 256,
        max_num_seqs=max(BATCHES),
        enable_prefix_caching=False,
        enforce_eager=True,
        disable_log_stats=not (args.ab and not args.diagnose),
        **({"kv_cache_memory_bytes": 4 * 1024**3} if args.ab or args.stock_repeat or args.quality else {}),
    )
    if args.quality:
        result = evaluate_quality(engine)
        result.update(model=MODEL, revision=REVISION, vllm=vllm.__version__, torch=torch.__version__)
        Path("/tmp/vllm_stock_model.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        return
    if args.probe or args.parity:
        callback = check_real_weight_parity if args.parity else inspect_mlp_layout
        Path("/tmp/vllm_stock_model.json").write_text(
            json.dumps(engine.apply_model(callback), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return
    sampling = SamplingParams(temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True)
    rng = random.Random(123)
    prompts = [
        {"prompt_token_ids": [rng.randrange(256, 32000) for _ in range(INPUT_TOKENS)]}
        for _ in range(max(BATCHES))
    ]
    rows = []
    adapter_memory = None
    if args.ab:
        if args.diagnose:
            engine.apply_model(lambda model: set_custom_mlps(model, True))
        else:
            adapter_memory = engine.apply_model(install_custom_and_measure_memory)
    for batch in BATCHES:
        selected = prompts[:batch]
        if args.diagnose or args.stock_repeat:
            diagnostic_sampling = SamplingParams(
                temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True, logprobs=2
            )
            diagnostic_outputs = {}
            for custom in (False, True):
                if not args.stock_repeat:
                    engine.apply_model(lambda model: set_custom_mlps(model, custom))
                diagnostic_outputs["custom" if custom else "stock"] = engine.generate(
                    selected, diagnostic_sampling, use_tqdm=False
                )
            divergences = first_token_divergences(
                diagnostic_outputs["stock"], diagnostic_outputs["custom"]
            )
            if args.stock_repeat:
                for entry in divergences:
                    entry["stock_first"] = entry.pop("stock")
                    entry["stock_second"] = entry.pop("custom")
            rows.append({
                "batch": batch,
                "identical_greedy_sequences": batch - len(divergences),
                "first_divergences": divergences,
            })
            continue
        if args.ab:
            samples = {"stock": [], "custom": []}
            tpot = {"stock": [], "custom": []}
            first_tokens = {}
            before = sum(engine.apply_model(custom_call_count))
            for custom in (False, True, True, False, False, True, True, False):
                mode = "custom" if custom else "stock"
                engine.apply_model(lambda model: set_custom_mlps(model, custom))
                start = time.perf_counter()
                outputs = engine.generate(selected, sampling, use_tqdm=False)
                elapsed = time.perf_counter() - start
                tokens = [list(item.outputs[0].token_ids) for item in outputs]
                if [len(seq) for seq in tokens] != [OUTPUT_TOKENS] * batch:
                    raise RuntimeError("Unexpected generation lengths.")
                if mode not in first_tokens:
                    first_tokens[mode] = tokens
                else:
                    samples[mode].append(elapsed)
                    tpot[mode].extend(per_request_tpot_ms(outputs))
            calls = sum(engine.apply_model(custom_call_count)) - before
            if calls <= 0:
                raise RuntimeError(f"The custom path was never selected for batch {batch}.")
            rows.append({
                "batch": batch,
                "wall_seconds": samples,
                "tpot_ms": {
                    mode: {
                        "median": statistics.median(times),
                        "p99": sorted(times)[math.ceil(0.99 * len(times)) - 1],
                        "samples": times,
                    }
                    for mode, times in tpot.items()
                },
                "output_tokens_per_second": {
                    mode: batch * OUTPUT_TOKENS / statistics.median(times)
                    for mode, times in samples.items()
                },
                "custom_mlp_calls_including_warmup": calls,
                "identical_greedy_sequences": sum(
                    a == b for a, b in zip(first_tokens["stock"], first_tokens["custom"])
                ),
            })
            continue
        engine.generate(selected, sampling, use_tqdm=False)
        samples = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            outputs = engine.generate(selected, sampling, use_tqdm=False)
            seconds = time.perf_counter() - start
            lengths = [len(item.outputs[0].token_ids) for item in outputs]
            if lengths != [OUTPUT_TOKENS] * batch:
                raise RuntimeError(f"Unexpected generation lengths: {lengths}")
            samples.append(seconds)
        median = statistics.median(samples)
        rows.append({
            "batch": batch,
            "wall_seconds": samples,
            "median_wall_seconds": median,
            "output_tokens_per_second": batch * OUTPUT_TOKENS / median,
        })
    Path("/tmp/vllm_stock_model.json").write_text(json.dumps({
        "model": MODEL,
        "revision": REVISION,
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "mode": (
            "untimed stock-vs-stock first-divergence control" if args.stock_repeat else
            "untimed first-divergence diagnostic" if args.diagnose else
            "same-engine stock/custom eager A/B including prefill"
            if args.ab else "stock eager offline generation including prefill"
        ),
        "input_tokens": INPUT_TOKENS,
        "output_tokens": OUTPUT_TOKENS,
        "adapter_memory": adapter_memory,
        "results": rows,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
