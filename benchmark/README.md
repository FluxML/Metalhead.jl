# CUDA inference in BFloat16

This suite compares Metalhead with eager PyTorch on the same GPU. Each case uses a
pretrained checkpoint at a fixed Hub commit. PyTorch writes the inputs and expected
outputs as safetensors, then Julia loads those tensors and compares the outputs.
The [recorded run](results/rtx5090.json) includes the revisions, package versions,
individual timings, memory counters and errors.

For the same checkpoints and inputs on two Julia backends, see
[Reactant and eager CUDA.jl](reactant/README.md).

## RTX 5090 results

We ran the two programs in sequence on arrakis (Ryzen Threadripper PRO 9955WX,
GeForce RTX 5090 32 GiB, driver 595.99.02). The comparison uses Metalhead 0.10.0
on Julia 1.13.5 with CUDA 13.5 and PyTorch 2.15.0 with CUDA 13.2. The GPU was shared.
The one-second activity log showed brief activity from another process during the
PyTorch run. Small timing differences may vary between runs.

ViT-B/16 at batch 32 was the only case to miss the median latency target. It took
42% longer than PyTorch. Metalhead also had a higher peak memory allocation in
every case. A single FLUX.2 pipeline call peaked at 27.7 GiB versus 15.5 GiB.

The ratio divides Metalhead's median by PyTorch's. Decode latency is per token
step. See [Reading the results](#reading-the-results) for units and memory accounting.

Paired measurements show Metalhead first and PyTorch second.

| Case | Batch | Median ms | p90 ms | Units/s | Ratio | Rel. L2 |
|:--|--:|--:|--:|--:|--:|--:|
| resnet50 | 1 | 1.06 / 1.50 | 1.10 / 1.54 | 939.3 / 661.8 | 0.71× | 0.60% |
| resnet50 | 32 | 4.60 / 4.50 | 9.00 / 4.50 | 6086.2 / 7110.8 | 1.02× | 0.70% |
| vit_base_patch16_224 | 1 | 1.16 / 1.37 | 1.19 / 1.37 | 859.3 / 732.1 | 0.85× | 0.90% |
| vit_base_patch16_224 | 32 | 9.80 / 6.89 | 9.83 / 6.89 | 3265.0 / 4650.8 | 1.42× | 1.08% |
| Qwen3-0.6B prefill | 1 | 4.71 / 7.47 | 4.98 / 8.31 | 26773.3 / 16789.0 | 0.63× | 1.90% |
| Qwen3-0.6B decode | 1 | 4.46 / 6.93 | 4.97 / 7.29 | 160.8 / 142.3 | 0.64× | 2.10% |
| Qwen3-0.6B prefill | 8 | 9.89 / 10.75 | 21.51 / 10.77 | 89656.0 / 95210.3 | 0.92× | 2.15% |
| Qwen3-0.6B decode | 8 | 4.72 / 7.28 | 23.26 / 7.50 | 1073.6 / 1093.8 | 0.65× | 1.79% |
| FLUX.2-klein-4B denoise | 1 | 58.35 / 58.86 | 58.74 / 59.28 | 17.1 / 17.0 | 0.99× | 1.80% |
| FLUX.2-klein-4B pipeline | 1 | 281.37 / 289.87 | 281.75 / 290.33 | 3.6 / 3.5 | 0.97× | 4.72% |

9 of 10 cases meet the median latency target (ratio ≤ 1.10).

| Case | Batch | Before call (MiB) | One call peak (MiB) | Loop peak (MiB) |
|:--|--:|--:|--:|--:|
| resnet50 | 1 | 49 / 50 | 125 / 56 | 4352 / 56 |
| resnet50 | 32 | 58 / 59 | 2351 / 244 | 22983 / 244 |
| vit_base_patch16_224 | 1 | 165 / 172 | 240 / 175 | 4618 / 175 |
| vit_base_patch16_224 | 32 | 174 / 180 | 2549 / 291 | 23697 / 291 |
| Qwen3-0.6B prefill | 1 | 1173 / 1137 | 1403 / 1185 | 14975 / 1185 |
| Qwen3-0.6B decode | 1 | 1191 / 1151 | 1254 / 1187 | 9343 / 1187 |
| Qwen3-0.6B prefill | 8 | 1422 / 1137 | 3253 / 1301 | 16071 / 1301 |
| Qwen3-0.6B decode | 8 | 1569 / 1249 | 2065 / 1314 | 21987 / 1314 |
| FLUX.2-klein-4B denoise | 1 | 15233 / 15293 | 22724 / 15520 | 31477 / 15520 |
| FLUX.2-klein-4B pipeline | 1 | 15225 / 15286 | 28354 / 15904 | 29699 / 15904 |

At batch 8, Qwen3 decode had a lower median latency in Metalhead but slightly lower
throughput. Six of its 50 samples took 731–938 ms for 32 steps, compared with a
151 ms median. Julia spent 141–245 ms in garbage collection during each of those
six samples. Collection accounts for only part of the extra time.

### Output agreement

Both implementations chose the same class for 29 of 32 ResNet images and the same
next token for 6 of 8 Qwen3 sequences after decode. The other logit comparisons
agreed on every top choice. The mean absolute difference between the two FLUX.2
images was 0.0166 on the [0, 1] scale. These fixed inputs measure numerical agreement.
Estimating task accuracy would require a separate evaluation.

### Where to look next

We also profiled one warmed ViT-B/16 call at batch 32 with `CUDA.@profile` and
`torch.profiler`. Metalhead spent 1.13 ms in 49 separate dense bias additions and
0.85 ms copying the query, key and value slices in [ViTAttention](../src/Timm/vit.jl).
The attention kernels themselves took 0.41 ms in Metalhead and 0.43 ms in PyTorch.
The first optimizations to test are fusing bias into the dense matrix products in
Flux or NNlib and letting attention read the packed projections directly.

## Reproduce the comparison

Use an idle NVIDIA GPU with native BF16 support. The full run was tested on a 32 GiB
RTX 5090. It downloads about 18 GB of weights on a cold Hub cache. From the repository
root, with Julia and uv installed, run the commands in order.

```sh
julia +release --startup-file=no --project=benchmark -e 'using Pkg; Pkg.instantiate()'
uv run --project benchmark benchmark/pytorch.py
HF_HUB_OFFLINE=1 julia +release --startup-file=no --project=benchmark -t 2 benchmark/benchmarks.jl
```

The two processes share the Hub cache. Julia writes `benchmark/out/results.json`
and prints the comparison. After instantiating the Julia project, you can reproduce
the tables from saved data and test the calculations without a GPU.

```sh
julia +release --startup-file=no --project=benchmark benchmark/report.jl benchmark/results/rtx5090.json
julia +release --startup-file=no --project=benchmark benchmark/runtests.jl
```

For a quick check, choose any subset of `resnet`, `vit`, `qwen3` and `flux2`.
Use a separate output directory to keep the previous results.

```sh
uv run --project benchmark benchmark/pytorch.py --out /tmp/vision --warmup 2 --samples 5 resnet vit
HF_HUB_OFFLINE=1 julia +release --startup-file=no --project=benchmark -t 2 benchmark/benchmarks.jl /tmp/vision
```

The benchmark project pins the registered Metalhead release. To measure a development
revision, change its entry in that environment with `Pkg.add(url = ..., rev = ...)`
and adjust the version constraint if needed. The Python environment is separate from
the CPU environment in `porting/`.

## What runs

- **ResNet-50 and ViT-B/16** classify batches of 1 and 32 images. The inputs are
  seeded Gaussian tensors of size 3 × 224 × 224. The comparison uses all 1,000 logits.
- **Qwen3-0.6B** processes batches of 1 and 8 sequences of fixed, seeded token IDs.
  Prefill includes building a new cache, processing 128 tokens and projecting the last
  hidden state to logits. Decode starts from a fresh prefill outside the timer. It feeds
  32 fixed tokens one at a time, returning the final logits. This keeps both models on
  the same sequence even if their preferred tokens differ. Metalhead uses `KVCache`
  with capacity 160 and transformers uses its default dynamic cache with SDPA.
- **FLUX.2 [klein] 4B** predicts the flow for a 512 × 512 image at the first timestep
  using shared prompt embeddings and image tokens. The full pipeline starts from a
  string and fixed noise, encodes the prompt, takes four steps and decodes the final RGB
  tensor in [0, 1]. Both cases keep the entire pipeline resident.

Each framework uses its usual BF16 inference path, including the precision it uses for
normalization. Inputs start on the GPU except for the prompt string. The timers exclude
compilation, downloads, model loading, output transfers and comparisons. PyTorch uses
`inference_mode` with no graph compilation. Julia uses Flux test mode with scalar GPU
indexing disabled.

## Reading the results

- The target is a Metalhead median latency at most 1.10 times PyTorch's. Lower is faster.
  Each case has 10 warm-ups followed by 50 wall-clock samples with CUDA synchronization
  before and after each sample. Decode times are per step, averaged over the 32 steps of
  each sample.
- Throughput divides total work by total measured time, including slow samples.
  Units are images for classification and the pipeline, tokens for Qwen3, and predictions
  for the denoiser. The batch size is included. The p90 column shows the 90th percentile.
  The raw `ms` and Julia `gc_ms` arrays hold the elapsed time and time spent in garbage
  collection for each sample, including all 32 steps for decode.
- Relative L2 error is the norm of the difference divided by the norm of PyTorch's
  output, computed in Float32. The raw results also record maximum absolute errors,
  top-1 agreement for logits and mean absolute pixel error for the pipeline.
- Memory is the allocator's high-water mark, including model weights, inputs and any
  cache. The single-call measurement uses a separate invocation after cleanup, with its
  baseline recorded immediately beforehand. The loop includes warm-ups, preparation and
  all samples without forced collection. CUDA.jl reports used bytes in its stream-ordered
  pool and PyTorch reports `max_memory_allocated()`. Unused reserved memory and CUDA
  context overhead are excluded. Julia can retain intermediate arrays until garbage
  collection, so loop peaks depend on available memory and collection timing.

## Extending the suite

For another checkpoint with the same input and output conventions, pin its Hub commit
in `MODELS` in [pytorch.py](pytorch.py) and select the corresponding Python workload.
Check the download patterns if the weights are sharded. For a different task, pass the
shared inputs and task settings to `record` and add a matching case to `workload` in
[benchmarks.jl](benchmarks.jl). Put any per-sample setup that should be excluded from
latency in `prepare` on both sides.
