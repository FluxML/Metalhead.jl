# Reactant and eager CUDA.jl

These runs compare two ways to execute the same Metalhead forward pass in BFloat16.
Both use the pretrained weights and saved inputs of the
[PyTorch comparison](../README.md). The [raw results](../results/reactant-rtx5090.json)
include both backends' samples, allocator counters, package versions and Hub revisions.

## RTX 5090 results

Reactant reduced median latency in all seven cases, with speedups from 1.16× to
1.76× after warm-up. For ViT-B/16 at batch 32 the median fell from 9.72 to 7.76 ms
and the single-call allocator peak from 2549 to 246 MiB. Compilation took 5.4 to
25.9 seconds per shape, which matters for short runs.

We ran CUDA.jl and Reactant in separate processes on a GeForce RTX 5090 (32 GiB,
driver 595.99.02). Both used [the same Metalhead revision](https://github.com/FluxML/Metalhead.jl/commit/404c058ebf70d9face838a5679da6321977a2e01),
Julia 1.13.5, Flux 0.16.16 and NNlib 0.9.62. The eager process used CUDA.jl 6.6.0
and cuDNN 9.29. The compiled process used Reactant 0.2.324 with XLA's CUDA backend.

Paired values show **eager CUDA.jl / Reactant**. Speedup divides the eager median by
the compiled median. Values above 1 mean Reactant was faster.

| Case | Batch | Median ms | p90 ms | Units/s | Speedup | Compile s | Rel. L2 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| resnet50 | 1 | 1.01 / 0.68 | 1.05 / 0.69 | 978.2 / 1459.3 | 1.48× | 25.86 | 0.38% |
| resnet50 | 32 | 4.50 / 2.67 | 4.53 / 2.70 | 6916.4 / 12012.1 | 1.68× | 11.98 | 0.32% |
| vit_base_patch16_224 | 1 | 1.16 / 0.95 | 1.20 / 0.95 | 855.8 / 1054.6 | 1.22× | 14.65 | 0.99% |
| vit_base_patch16_224 | 32 | 9.72 / 7.76 | 9.79 / 8.50 | 3287.3 / 4137.8 | 1.25× | 5.40 | 1.25% |
| Qwen3-0.6B prompt | 1 | 4.69 / 2.67 | 4.77 / 2.78 | 27270.1 / 48907.4 | 1.76× | 17.29 | 2.14% |
| Qwen3-0.6B prompt | 8 | 9.35 / 7.13 | 10.84 / 8.87 | 94570.4 / 134257.9 | 1.31× | 8.56 | 1.61% |
| FLUX.2-klein-4B denoise | 1 | 57.85 / 49.92 | 58.00 / 50.03 | 17.3 / 20.1 | 1.16× | 22.74 | 1.35% |

| Case | Batch | Before call (MiB) | One call peak (MiB) | Loop peak (MiB) |
|:--|--:|--:|--:|--:|
| resnet50 | 1 | 49 / 51 | 125 / 56 | 4283 / 57 |
| resnet50 | 32 | 58 / 62 | 2351 / 142 | 22983 / 145 |
| vit_base_patch16_224 | 1 | 165 / 173 | 240 / 179 | 4544 / 179 |
| vit_base_patch16_224 | 32 | 174 / 182 | 2549 / 246 | 23661 / 250 |
| Qwen3-0.6B prompt | 1 | 1137 / 1163 | 1350 / 1195 | 13923 / 1211 |
| Qwen3-0.6B prompt | 8 | 1137 / 1167 | 2828 / 1189 | 16359 / 1321 |
| FLUX.2-klein-4B denoise | 1 | 7400 / 7588 | 14891 / 7757 | 28415 / 7771 |

Both backends picked the same top class for every ViT input and for 31 of 32
ResNet inputs at batch 32. They agreed on the single ResNet input and every
Qwen3 next token. Relative L2 errors ranged from 0.32% to 2.14% on these inputs.

## Measurement

- ResNet-50 and ViT-B/16 classify 224 × 224 images. Qwen3 processes 128 tokens per
  sequence and projects only the last position to logits. Both backends run without
  a KV cache, so the Qwen3 times differ in scope from the cached prefill benchmark.
  FLUX.2 runs the transformer alone for one 512 × 512 denoising step. Throughput
  counts images, prompt tokens or denoising predictions per second.
- The model and inputs reside on the GPU. Each case has 10 warm-ups and 50
  wall-clock samples. CUDA.jl synchronizes before and after each sample.
  Reactant compiles a synchronous call with `Reactant.@compile sync=true`.
  The compile column times that macro once per shape, before warm-up. It includes
  tracing and Julia compilation inside the macro. Earlier cases can warm up later
  ones. Loading, compilation and host transfers are outside the latency samples.
- Relative L2 error compares the compiled output with the eager output in Float32.
  The JSON also records the maximum absolute difference and top-1 matches for logits.
- The memory tables use allocated bytes from CUDA.jl's stream-ordered pool and
  XLA's PJRT allocator. Each backend resets its peak before the warm-ups and again
  before a separate warmed call after garbage collection. The baseline includes
  resident weights and inputs. The loop peak covers warm-ups and samples without
  forced collection. Allocators can retain temporaries for different lengths of
  time. These counters exclude unused reservations and CUDA context memory.

## Reproduce

Run from the repository root with a BF16-capable NVIDIA GPU. Use the existing
`benchmark/out/pytorch.json` and matching safetensors if available. Otherwise,
generate them once with `uv run --project benchmark benchmark/pytorch.py`. Append
`vit` to that command for a smaller run with just ViT-B/16 at both batch sizes.

The setup script installs two environments in `benchmark/out/` because CUDA.jl
6.6 and Reactant 0.2.324 require different versions of KernelAbstractions. It pins
both to the same Metalhead commit. Pass a Git revision to `setup.jl` to change it.
Run the two measurements in order so the first process releases the GPU before the
second starts.

```sh
julia +release --startup-file=no benchmark/reactant/setup.jl
HF_HUB_OFFLINE=1 julia +release --startup-file=no --project=benchmark/out/cuda -t 2 benchmark/reactant/cuda.jl
HF_HUB_OFFLINE=1 julia +release --startup-file=no --project=benchmark/out/reactant -t 2 benchmark/reactant/reactant.jl
```

The first run writes `cuda.json` and `cuda.safetensors`. The second reads them,
checks the cases match and writes `reactant.json`. Both scripts accept an optional
directory of inputs and outputs, which defaults to `benchmark/out/`.

To print the recorded comparison without a GPU, run

```sh
julia +release --startup-file=no --project=benchmark/out/cuda benchmark/reactant/report.jl benchmark/results/reactant-rtx5090.json
```
