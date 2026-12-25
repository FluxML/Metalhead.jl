using CUDA, cuDNN, Flux, Metalhead
using Flux: BFloat16
using Metalhead.Transformers: KVCache
using LinearAlgebra: BLAS
import HuggingFaceTokenizers, NNlib, SafeTensors

include("report.jl")

function measure(run, prepare, warmup, samples)
    CUDA.reclaim()
    pool = CUDA.memory_pool(CUDA.device())
    CUDA.attribute!(pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH, UInt64(0))
    for _ in 1:warmup
        run(prepare())
    end
    times = Float64[]
    gc_ms = Float64[]
    for _ in 1:samples
        state = prepare()
        CUDA.synchronize()
        gc_start = Base.gc_time_ns()
        start = time_ns()
        run(state)
        CUDA.synchronize()
        push!(times, (time_ns() - start) / 1e6)
        push!(gc_ms, (Base.gc_time_ns() - gc_start) / 1e6)
    end
    loop_peak = CUDA.attribute(UInt64, pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH)

    # Measure a single warmed invocation, including the resident model and inputs.
    GC.gc(true)
    state = prepare()
    CUDA.reclaim()
    CUDA.synchronize()
    base = CUDA.used_memory()
    CUDA.attribute!(pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH, UInt64(0))
    output = run(state)
    CUDA.synchronize()
    peak = CUDA.attribute(UInt64, pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH)
    0 < base <= peak || error("CUDA's stream-ordered memory pool is required")
    output isa CuArray{BFloat16} || error("Expected CUDA BF16, got $(typeof(output))")
    return Array(output), (; ms = times, gc_ms, base_bytes = base, peak_bytes = peak,
        loop_peak_bytes = loop_peak)
end

function language_model(model, ids, n, task)
    prompt = ids[1:n, :]
    tokens = [ids[i:i, :] for i in (n + 1):size(ids, 1)]
    function prefill()
        cache = KVCache(model, size(ids, 2), size(ids, 1))
        x, _ = forward_features(model, prompt; cache)
        return forward_head(model, x[:, end:end, :]), cache
    end
    function decode(cache)
        logits = nothing
        for token in tokens
            logits, _ = model(token; cache)
        end
        return logits
    end
    task == "prefill" && return (_ -> first(prefill())), Returns(nothing)
    return decode, () -> last(prefill())
end

function workload(model, spec, data)
    if spec.task == "classify"
        x = CuArray(data["x"])
        return (_ -> model(x)), Returns(nothing)
    elseif spec.task in ("prefill", "decode")
        return language_model(model, CuArray(data["ids"] .+ 1), spec.length, spec.task)
    elseif spec.task == "denoise"
        args = map(k -> CuArray(data[k]), ("x", "embeds", "t", "img_ids", "txt_ids"))
        return (_ -> model.transformer(args...)), Returns(nothing)
    elseif spec.task == "pipeline"
        latents = CuArray(data["noise"])
        prompt, side, steps = spec.prompt, spec.side, spec.steps
        return (_ -> model(prompt; height = side, width = side, latents,
                    num_inference_steps = steps, guidance_scale = 1.0)), Returns(nothing)
    end
    error("Unknown workload $(spec.task)")
end

function benchmark_model(dir, specs, warmup, samples)
    repo, revision = first(specs).repo, first(specs).revision
    println("Loading $repo @ $revision")
    flush(stdout)
    model = Flux.gpu(create_model(repo; revision, eltype = BFloat16))
    Flux.testmode!(model)
    for spec in specs
        data = Metalhead.Checkpoint(joinpath(dir, spec.name * ".safetensors"))
        run, prepare = workload(model, spec, data)
        output, stats = measure(run, prepare, warmup, samples)
        errors = compare_outputs(output, data["output"], spec.task)
        @printf("%s: %.3f ms, %.1f MiB, relative L2 %.4g\n", spec.name,
            median(stats.ms), stats.peak_bytes / 2^20, errors.relative_l2)
        flush(stdout)
        spec["metalhead"] = stats
        spec["errors"] = errors
    end
    return nothing
end

function benchmark(dir = joinpath(@__DIR__, "out"))
    CUDA.allowscalar(false)
    BLAS.set_num_threads(2)
    ref = JSON.parsefile(joinpath(dir, "pytorch.json"))
    gpu = CUDA.name(CUDA.device())
    gpu == ref.pytorch.gpu || error("PyTorch ran on $(ref.pytorch.gpu), Julia on $gpu")
    env = (; julia = VERSION, metalhead = pkgversion(Metalhead), flux = pkgversion(Flux),
        nnlib = pkgversion(NNlib), cuda_jl = pkgversion(CUDA),
        cuda = CUDA.runtime_version(), cudnn = cuDNN.version(),
        tokenizer = pkgversion(HuggingFaceTokenizers),
        safetensors = pkgversion(SafeTensors), gpu)
    println(env)
    ref["metalhead"] = env
    try
        for (repo, revision) in unique((s.repo, s.revision) for s in ref.cases)
            CUDA.reclaim()
            specs = filter(s -> (s.repo, s.revision) == (repo, revision), ref.cases)
            benchmark_model(dir, specs, ref.warmup, ref.samples)
        end
    finally
        CUDA.reclaim()
    end
    JSON.json(joinpath(dir, "results.json"), ref; pretty = true)
    report(stdout, ref)
    return ref
end

if abspath(PROGRAM_FILE) == @__FILE__
    benchmark(get(ARGS, 1, joinpath(@__DIR__, "out")))
end
