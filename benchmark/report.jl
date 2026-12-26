using Statistics, Printf
using LinearAlgebra: norm
import JSON

function compare_outputs(output, reference, task)
    size(output) == size(reference) || throw(DimensionMismatch(
        "Output $(size(output)), reference $(size(reference))"))
    all(isfinite, output) && all(isfinite, reference) || error("Nonfinite output")
    target = Float32.(reference)
    diff = Float32.(output) .- target
    errors = (; relative_l2 = norm(diff) / norm(target), max_abs = maximum(abs, diff))
    if task in ("classify", "prefill", "prompt", "decode")
        winners = argmax(output; dims = 1) .== argmax(reference; dims = 1)
        return (; errors..., top1_matches = count(winners))
    elseif task == "pipeline"
        return (; errors..., pixel_mae = mean(abs, diff))
    end
    return errors
end

function summary_stats(spec, stats)
    scale = spec.task == "decode" ? spec.steps : 1
    units = spec.task in ("prefill", "prompt") ? spec.batch * spec.length : spec.batch
    ms = Float64.(stats.ms) ./ scale
    return (; latency = median(ms), p90 = quantile(ms, 0.9), rate = 1000 * units / mean(ms))
end

function case_label(spec)
    model = last(split(spec.repo, '/'))
    return spec.task == "classify" ? first(split(model, '.')) : "$model $(spec.task)"
end

function report(io, result)
    println(io, "Paired measurements show Metalhead first and PyTorch second.\n")
    println(io, "| Case | Batch | Median ms | p90 ms | Units/s | Ratio | Rel. L2 |")
    println(io, "|:--|--:|--:|--:|--:|--:|--:|")
    passed = 0
    for spec in result.cases
        m = summary_stats(spec, spec.metalhead)
        p = summary_stats(spec, spec.pytorch)
        ratio = m.latency / p.latency
        passed += ratio <= 1.10
        @printf(io,
            "| %s | %d | %.2f / %.2f | %.2f / %.2f | %.1f / %.1f | %.2f× | %.2f%% |\n",
            case_label(spec), spec.batch, m.latency, p.latency, m.p90, p.p90,
            m.rate, p.rate, ratio, 100 * spec.errors.relative_l2)
    end
    println(io, "\n$passed of $(length(result.cases)) cases meet the median latency ",
        "target (ratio ≤ 1.10).\n")
    memory_report(io, result, :metalhead, :pytorch)
end

function memory_report(io, result, first_backend, second_backend)
    println(io, "| Case | Batch | Before call (MiB) | One call peak (MiB) | ",
        "Loop peak (MiB) |")
    println(io, "|:--|--:|--:|--:|--:|")
    for spec in result.cases
        m, p = getproperty(spec, first_backend), getproperty(spec, second_backend)
        @printf(io, "| %s | %d | %.0f / %.0f | %.0f / %.0f | %.0f / %.0f |\n",
            case_label(spec), spec.batch, m.base_bytes / 2^20, p.base_bytes / 2^20,
            m.peak_bytes / 2^20, p.peak_bytes / 2^20,
            m.loop_peak_bytes / 2^20, p.loop_peak_bytes / 2^20)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    file = get(ARGS, 1, joinpath(@__DIR__, "out", "results.json"))
    report(stdout, JSON.parsefile(file))
end
