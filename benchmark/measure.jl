function measure(run, prepare, warmup, samples)
    CUDA.reclaim()
    pool = CUDA.memory_pool(CUDA.device())
    reset() = CUDA.attribute!(pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH, UInt64(0))
    peak() = CUDA.attribute(UInt64, pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH)
    meter = (; reset, peak, used = CUDA.used_memory, sync = CUDA.synchronize,
        reclaim = CUDA.reclaim)
    output, stats = measure(run, prepare, warmup, samples, meter)
    output isa CuArray{BFloat16} || error("Expected CUDA BF16, got $(typeof(output))")
    return Array(output), stats
end

function measure(run, prepare, warmup, samples, meter)
    meter.reset()
    for _ in 1:warmup
        run(prepare())
    end
    ms = Float64[]
    gc_ms = Float64[]
    for _ in 1:samples
        state = prepare()
        meter.sync()
        gc_start = Base.gc_time_ns()
        start = time_ns()
        run(state)
        meter.sync()
        push!(ms, (time_ns() - start) / 1e6)
        push!(gc_ms, (Base.gc_time_ns() - gc_start) / 1e6)
    end
    loop_peak_bytes = meter.peak()

    # Measure a single warmed invocation, including the resident model and inputs.
    GC.gc(true)
    state = prepare()
    meter.reclaim()
    meter.sync()
    base_bytes = meter.used()
    meter.reset()
    output = run(state)
    meter.sync()
    peak_bytes = meter.peak()
    0 < base_bytes <= peak_bytes || error("Invalid GPU allocator counters")
    return output, (; ms, gc_ms, base_bytes, peak_bytes, loop_peak_bytes)
end
