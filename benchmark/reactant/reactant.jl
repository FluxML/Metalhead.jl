get!(ENV, "XLA_REACTANT_GPU_PREALLOCATE", "false")
using Reactant: Reactant, XLA
include("common.jl")

function compiled(f, model, args, warmup, samples)
    dev = XLA.default_device()
    dev isa XLA.PJRT.Device || error("The memory counters require the PJRT runtime")
    compile_s = @elapsed thunk = Reactant.@compile sync = true f(model, args)
    # allocatorstats reports the peak since the last reset. The reset is a PJRT API.
    reset() = Reactant.MLIR.API.PjRtDeviceClearMemoryStats(dev.device)
    peak() = XLA.allocatorstats(dev).peak_bytes_in_use
    used() = XLA.allocatorstats(dev).bytes_in_use
    meter = (; reset, peak, used, sync = Returns(nothing), reclaim = Returns(nothing))
    GC.gc(true)
    output, stats = measure(_ -> thunk(model, args), Returns(nothing), warmup, samples,
        meter)
    Flux.get_device_type(output) <: Flux.ReactantDevice && eltype(output) == BFloat16 ||
        error("Expected Reactant BF16, got $(typeof(output))")
    return Array(output), (; stats..., compile_s)
end

function main(dir = joinpath(@__DIR__, "..", "out"))
    Reactant.set_default_backend("cuda")
    env = (; gpu = XLA.device_kind(XLA.default_device()), reactant = pkgversion(Reactant))
    cuda = JSON.parsefile(joinpath(dir, "cuda.json"))
    env.gpu == cuda.env.gpu ||
        error("CUDA.jl ran on $(cuda.env.gpu), Reactant on $(env.gpu)")
    result, outputs = benchmark(compiled, Flux.reactant_device(; force = true), env, dir)
    reference = SafeTensors.load_safetensors(joinpath(dir, "cuda.safetensors"))
    comparison = compare_runs(cuda, result, reference, outputs)
    JSON.json(joinpath(dir, "reactant.json"), comparison; pretty = true)
    reactant_report(stdout, comparison)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
