"""Measure eager CUDA inference and save the exact inputs and outputs for Julia."""

import argparse
import gc
import json
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

MODELS = {
    "resnet": ("timm/resnet50.a1_in1k", "767268603ca0cb0bfe326fa87277f19c419566ef"),
    "vit": ("timm/vit_base_patch16_224.augreg2_in21k_ft_in1k",
            "063c6c38a5d8510b2e57df480445e94b231dad2c"),
    "qwen3": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "flux2": ("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294"),
}
BF16 = torch.bfloat16


def measure(run, prepare, warmup, samples):
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        run(prepare())
    times = []
    for _ in range(samples):
        state = prepare()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        output = run(state)
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns() - start) / 1e6)
        del state, output
    loop_peak = torch.cuda.max_memory_allocated()

    state = prepare()
    gc.collect()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = run(state)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    if not output.is_cuda or output.dtype != BF16 or not output.isfinite().all():
        raise ValueError(f"Expected finite CUDA BF16 output, got {output.device} {output.dtype}")
    return output, dict(ms=times, base_bytes=base, peak_bytes=peak, loop_peak_bytes=loop_peak)


def vision(path, record):
    import timm

    model = timm.create_model("local-dir:" + path, pretrained=True).eval().to("cuda", BF16)
    for batch in (1, 32):
        x = torch.randn(batch, 3, 224, 224, generator=torch.Generator().manual_seed(42))
        x = x.to("cuda", BF16)
        record("classify", batch, {"x": x}, lambda _: model(x))


def qwen3(path, record):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, dtype=BF16, attn_implementation="sdpa")
    model = model.eval().cuda()
    length, steps = 128, 32
    for batch in (1, 8):
        ids = torch.randint(1000, 20000, (batch, length + steps),
                            generator=torch.Generator().manual_seed(42)).cuda()
        prompt = ids[:, :length].contiguous()
        tokens = [x.contiguous() for x in ids[:, length:].split(1, dim=1)]

        def prefill():
            return model(prompt, use_cache=True, logits_to_keep=1)

        def decode(cache):
            for token in tokens:
                y = model(token, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = y.past_key_values
            return y.logits

        record("prefill", batch, {"ids": ids}, lambda _: prefill().logits, length=length)
        record("decode", batch, {"ids": ids}, decode, lambda: prefill().past_key_values,
               length=length, steps=steps)


def flux2(path, record):
    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(path, dtype=BF16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    prompt = "A photo of a red fox sitting in fresh snow"
    side, steps = 512, 4
    noise = torch.randn(1, pipe.transformer.config.in_channels, side // 16, side // 16,
                        generator=torch.Generator().manual_seed(42)).to("cuda", BF16)
    embeds, txt_ids = pipe.encode_prompt(prompt)
    x, img_ids = pipe.prepare_latents(1, noise.shape[1] // 4, side, side, BF16,
                                      "cuda", None, latents=noise)
    t = torch.ones(1, device="cuda", dtype=BF16)

    def denoise(_):
        return pipe.transformer(hidden_states=x, encoder_hidden_states=embeds, timestep=t,
                                img_ids=img_ids, txt_ids=txt_ids, guidance=None,
                                return_dict=False)[0]

    record("denoise", 1, dict(x=x, embeds=embeds, t=t, img_ids=img_ids, txt_ids=txt_ids),
           denoise, side=side)
    del denoise, x, embeds, t, img_ids, txt_ids

    def generate(_):
        return pipe(prompt=prompt, height=side, width=side, num_inference_steps=steps,
                    guidance_scale=1.0, latents=noise, output_type="pt").images

    record("pipeline", 1, {"noise": noise}, generate, side=side, steps=steps, prompt=prompt)


@torch.inference_mode()
def benchmark(args):
    torch.set_num_threads(2)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The benchmark needs native CUDA BF16 support")
    env = {pkg: version(pkg) for pkg in ("timm", "transformers", "diffusers", "torchvision",
                                         "safetensors", "huggingface-hub", "tokenizers")}
    env.update(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name())
    print(env, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    cases = []

    for key in args.models or MODELS:
        repo, revision = MODELS[key]
        print(f"Loading {repo} @ {revision}", flush=True)
        # FLUX.2 also ships a separate single-file checkpoint at the root.
        files = (["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/*",
                  "transformer/*", "vae/*"] if key == "flux2" else
                 ["config.json", "generation_config.json", "model.safetensors"])
        path = snapshot_download(repo, revision=revision, allow_patterns=files)

        def record(task, batch, inputs, run, prepare=lambda: None, **settings):
            name = f"{key}_{task}_{batch}"
            output, stats = measure(run, prepare, args.warmup, args.samples)
            data = {k: v.cpu().contiguous() for k, v in dict(inputs, output=output).items()}
            save_file(data, args.out / f"{name}.safetensors")
            cases.append(dict(name=name, repo=repo, revision=revision, task=task, batch=batch,
                              pytorch=stats, **settings))
            print(f"{name}: {statistics.median(stats['ms']):.3f} ms, "
                  f"{stats['peak_bytes'] / 2**20:.1f} MiB", flush=True)

        {"resnet": vision, "vit": vision, "qwen3": qwen3, "flux2": flux2}[key](path, record)
        gc.collect()
        torch.cuda.empty_cache()

    result = dict(pytorch=env, warmup=args.warmup, samples=args.samples, cases=cases)
    (args.out / "pytorch.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("models", nargs="*", help="one or more of " + ", ".join(MODELS))
    args = parser.parse_args()
    if args.warmup < 1 or args.samples < 1 or set(args.models) - MODELS.keys():
        parser.error("Use positive warmup and sample counts and valid model names")
    benchmark(args)
