using Flux, Metalhead
using Flux: BFloat16
using LinearAlgebra: BLAS
import NNlib, Pkg, SafeTensors

include("../measure.jl")
include("report.jl")

forward(model, args) = model(args...)

function prompt_logits(model, args)
    hidden = forward_features(model, only(args))
    return forward_head(model, hidden[:, end:end, :])
end

function workload(spec, data)
    spec.task == "classify" && return forward, (data["x"],)
    if spec.task == "prompt"
        return prompt_logits, (data["ids"][1:spec.length, :] .+ 1,)
    end
    spec.task == "denoise" || error("Unknown workload $(spec.task)")
    return forward, map(k -> data[k], ("x", "embeds", "t", "img_ids", "txt_ids"))
end

function cases(ref)
    specs = []
    for spec in ref.cases
        spec.task in ("classify", "prefill", "denoise") || continue
        # Neither backend constructs a KV cache.
        task = spec.task == "prefill" ? "prompt" : spec.task
        push!(specs, (; spec.name, spec.repo, spec.revision, spec.batch, task,
            length = get(spec, "length", nothing), side = get(spec, "side", nothing)))
    end
    isempty(specs) && error("No supported forward passes in pytorch.json")
    return specs
end

function benchmark_model(run, device, specs, dir, warmup, samples, outputs)
    first_spec = first(specs)
    subfolder = first_spec.task == "denoise" ? "transformer" : ""
    model = create_model(first_spec.repo; revision = first_spec.revision, subfolder,
        eltype = BFloat16)
    model = device(Flux.testmode!(model))
    return map(specs) do spec
        println("Running $(spec.name)")
        flush(stdout)
        data = Metalhead.Checkpoint(joinpath(dir, spec.name * ".safetensors"))
        f, args = workload(spec, data)
        output, stats = run(f, model, device(args), warmup, samples)
        @printf("  %.3f ms, %.1f MiB peak\n", median(stats.ms), stats.peak_bytes / 2^20)
        flush(stdout)
        outputs[spec.name] = output
        return (; spec..., stats)
    end
end

function benchmark(run, device, env, dir)
    BLAS.set_num_threads(2)
    ref = JSON.parsefile(joinpath(dir, "pytorch.json"))
    revision = Pkg.dependencies()[Base.PkgId(Metalhead).uuid].git_revision
    metadata = (; julia = VERSION, metalhead = pkgversion(Metalhead), revision,
        flux = pkgversion(Flux), nnlib = pkgversion(NNlib), env...)
    println(metadata)
    specs = cases(ref)
    outputs = Dict{String, Array}()
    groups = map(unique((s.repo, s.revision) for s in specs)) do key
        GC.gc(true)
        selected = filter(s -> (s.repo, s.revision) == key, specs)
        benchmark_model(run, device, selected, dir, ref.warmup, ref.samples, outputs)
    end
    result = (; env = metadata, ref.warmup, ref.samples, cases = reduce(vcat, groups))
    return result, outputs
end
