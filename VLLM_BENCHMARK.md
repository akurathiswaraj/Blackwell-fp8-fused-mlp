# vLLM FP8 MLP evaluation

The full-model test toggles stock and custom MLP execution inside the same
vLLM 0.32.0 engine on one B200. Both paths use the same pinned FP8 checkpoint,
greedy generation, eager mode, and a 4 GiB KV cache. The custom path uses
the original MLP for unsupported input shapes. Each arm has one warm-up and
three timed runs per batch size, with execution order interleaved.

| Batch | Median stock TPOT | Median custom TPOT | Stock output tok/s | Custom output tok/s |
|---:|---:|---:|---:|---:|
| 1 | 92.47 ms | 64.13 ms | 10.34 | 14.62 |
| 4 | 99.37 ms | 70.26 ms | 37.30 | 51.23 |
| 16 | 94.57 ms | 66.32 ms | 153.61 | 211.00 |
| 64 | 124.05 ms | 93.38 ms | 398.92 | 491.44 |

TPOT is the elapsed engine time between first and last output tokens divided by
the number of token intervals per request. Throughput includes prefill and
decode. The [timing data](results/vllm_full_model_ab_tpot.json) includes
per-request TPOT samples. The adapter allocates about 35 GiB of additional GPU
memory with the original weights retained for fallback.

The [standalone warm-cache sweep](results/vllm_mlp_sweep.json) measured
**6.4–17.5% lower median latency** versus cuBLASLt plus vLLM's fused FP8
SwiGLU post-op across eight input shapes. That reference uses vLLM only for
the post-op. The custom path also tracks running amax.

The [stock repeatability control](results/vllm_stock_repeat.json) matched
greedy outputs in all 85 request instances. The [stock/custom diagnostic](results/vllm_first_divergence.json)
matched 43 of 85 complete sequences. The prompts overlap across batch sizes.
On a separate 64-question GSM8K sample, both paths answered the same 60
questions correctly after rescoring [saved completions](results/vllm_gsm8k_quality_512.json).
That raw capture retains the original strict parser's counts. The corrected
scorer accepts a final `#### <integer>` preceded by text on the same line.
Two completions per path remained unparsed. This sample measures math-answer
accuracy under this prompt and scoring setup.

## Reproduce on Modal

From the repository root in PowerShell with an authenticated Modal CLI:

```powershell
$env:BLACKWELL_MLP_REPO = (Get-Location).Path
py -m modal run .\modal_vllm_smoke.py --sweep --output vllm_mlp_sweep.json
py -m modal run .\modal_vllm_smoke.py --full-model --ab --output vllm_full_model_ab_tpot.json
py -m modal run .\modal_vllm_smoke.py --full-model --quality --output vllm_gsm8k_quality.json
```

The full-model commands download and cache the pinned checkpoint on the first
run. Each command requests one B200.
