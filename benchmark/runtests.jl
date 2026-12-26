using Test

include("reactant/report.jl")

@testset "Latency and throughput" begin
    stats = (; ms = [16.0, 32.0, 144.0])
    decode = summary_stats((; task = "decode", steps = 32, batch = 8), stats)
    @test decode.latency == 1
    @test decode.p90 ≈ 3.8
    @test decode.rate == 4000
    prefill = (; task = "prefill", length = 128, batch = 8)
    @test summary_stats(prefill, stats).rate == 16000
    pipeline = (; task = "pipeline", steps = 4, batch = 1)
    @test summary_stats(pipeline, stats).rate == 15.625
    @test summary_stats((; task = "classify", batch = 32), stats).rate == 500
end

@testset "Output comparisons" begin
    reference = Float32[3 0; 0 4]
    output = Float32[3 0; 0 5]
    errors = compare_outputs(output, reference, "classify")
    @test errors.relative_l2 ≈ 0.2
    @test errors.max_abs == 1
    @test errors.top1_matches == 2
    @test compare_outputs(output, reference, "pipeline").pixel_mae == 0.25
    @test_throws DimensionMismatch compare_outputs(output, vec(reference), "prefill")
    @test_throws ErrorException compare_outputs(output .* NaN, reference, "decode")
end

@testset "Report" begin
    stats = (; base_bytes = 2^20, peak_bytes = 3 * 2^20, loop_peak_bytes = 4 * 2^20)
    spec = (; task = "classify", repo = "timm/resnet50.a1_in1k", batch = 1,
        metalhead = (; stats..., ms = [11.0]), pytorch = (; stats..., ms = [10.0]),
        errors = (; relative_l2 = 0.01))
    text = sprint(report, (; cases = [spec]))
    @test occursin("1 / 1 | 3 / 3 | 4 / 4", text)
    @test occursin("1.10× | 1.00%", text)
    @test occursin("1 of 1 cases", text)
end

@testset "Reactant and eager CUDA" begin
    env = (; gpu = "test", revision = "abc", flux = "0.16", nnlib = "0.9", julia = "1")
    spec = (; name = "prompt_1", repo = "Qwen/Qwen3", task = "prompt", batch = 1,
        length = 128)
    stats = (; base_bytes = 2^20, peak_bytes = 2 * 2^20, loop_peak_bytes = 3 * 2^20)
    run(s) = (; env, warmup = 1, samples = 1, cases = [(; spec..., stats = s)])
    cuda = JSON.parse(JSON.json(run((; stats..., ms = [8.0]))))
    compiled = run((; stats..., ms = [4.0], compile_s = 1.25))
    outputs = Dict(spec.name => Float32[3, 4])
    result = compare_runs(cuda, compiled, outputs, outputs)
    @test only(result.cases).errors.top1_matches == 1
    text = sprint(reactant_report, result)
    @test occursin("16000.0 / 32000.0 | 2.00× | 1.25 | 0.00%", text)
    @test occursin("1 / 1 | 2 / 2 | 3 / 3", text)
    cuda.cases[1]["length"] = 64
    @test_throws ErrorException compare_runs(cuda, compiled, outputs, outputs)
end
