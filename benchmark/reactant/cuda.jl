using CUDA, cuDNN
include("common.jl")

function eager(f, model, args, warmup, samples)
    return measure(_ -> f(model, args), Returns(nothing), warmup, samples)
end

function main(dir = joinpath(@__DIR__, "..", "out"))
    CUDA.allowscalar(false)
    env = (; gpu = CUDA.name(CUDA.device()), cuda_jl = pkgversion(CUDA),
        cuda = CUDA.runtime_version(), cudnn = cuDNN.version())
    result, outputs = benchmark(eager, Flux.gpu_device(; force = true), env, dir)
    SafeTensors.serialize(joinpath(dir, "cuda.safetensors"), outputs)
    JSON.json(joinpath(dir, "cuda.json"), result; pretty = true)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
