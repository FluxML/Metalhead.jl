include("../report.jl")

function compare_runs(cuda, compiled, reference, outputs)
    for k in (:gpu, :revision, :flux, :nnlib, :julia)
        string(getproperty(cuda.env, k)) == string(getproperty(compiled.env, k)) ||
            error("Different $k in the two runs")
    end
    cuda.warmup == compiled.warmup && cuda.samples == compiled.samples ||
        error("Different warm-up or sample counts")
    length(cuda.cases) == length(compiled.cases) || error("Different case counts")
    cases = map(cuda.cases, compiled.cases) do base, run
        spec = Base.structdiff(run, NamedTuple{(:stats,)})
        all(getproperty(base, k) == v for (k, v) in pairs(spec)) ||
            error("Mismatched inputs for $(run.name)")
        errors = compare_outputs(outputs[run.name], reference[run.name], run.task)
        return (; spec..., cuda = base.stats, reactant = run.stats, errors)
    end
    return (; cuda = cuda.env, reactant = compiled.env, cuda.warmup, cuda.samples, cases)
end

function reactant_report(io, result)
    println(io, "| Case | Batch | Median ms | p90 ms | Units/s | Speedup | ",
        "Compile s | Rel. L2 |")
    println(io, "|:--|--:|--:|--:|--:|--:|--:|--:|")
    for spec in result.cases
        c, r = summary_stats(spec, spec.cuda), summary_stats(spec, spec.reactant)
        @printf(io,
            "| %s | %d | %.2f / %.2f | %.2f / %.2f | %.1f / %.1f | %.2f× | %.2f | %.2f%% |\n",
            case_label(spec), spec.batch, c.latency, r.latency, c.p90, r.p90,
            c.rate, r.rate, c.latency / r.latency, spec.reactant.compile_s,
            100 * spec.errors.relative_l2)
    end
    println(io)
    memory_report(io, result, :cuda, :reactant)
end

if abspath(PROGRAM_FILE) == @__FILE__
    file = get(ARGS, 1, joinpath(@__DIR__, "..", "out", "reactant.json"))
    reactant_report(stdout, JSON.parsefile(file))
end
