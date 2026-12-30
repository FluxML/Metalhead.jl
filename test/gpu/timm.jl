using Metalhead, Test
include("../gpu_setup.jl")
using .GPUSetup
using Flux: BFloat16, Chain

@testset "fixtures" begin
    @testset "$name" for name in fixtures_of(:Timm)
        r = check_gpu_fixture(name)
        @test r.on_gpu
        @test r.output <= GPU_RTOL
        @test r.features <= GPU_RTOL
    end
end

@testset "block outputs" begin
    increment(x) = x .+ 1
    blocks = Chain([increment, increment, x -> x[1:2], x -> Float32.(x), increment])
    input = Float16[1, 2, 3]
    x = GPU(input)
    y = Metalhead.run_blocks(blocks, x)
    @test Array(x) == input
    @test Array(Metalhead.run_blocks(blocks, -x)) == blocks(-input)
    @test eltype(y) == Float32
    @test Array(y) == blocks(input)

    model = GPU(fixture_model(fixture("resnet_basic"); eltype = Float32))
    img = only(first(gpu_inputs("resnet_basic")))
    logits = model(img)
    ref = Array(logits)
    @test model(-img) ≈ forward_head(model, forward_features(model, -img))
    @test Array(logits) == ref
end

@testset "gradient" begin
    for name in ["mobilenetv4_conv_blur_medium", "vgg_adaptive_w", "gmlp", "res2net"]
        model = GPU(fixture_model(fixture(name); eltype = Float32))
        @test check_gradient(model, first(gpu_inputs(name))...)
    end
end

@testset "bfloat16" begin
    for name in ["resnet_basic", "vit_tiny"]
        model = GPU(fixture_model(fixture(name); eltype = Float32))
        @test check_half_precision(model, first(gpu_inputs(name))...; T = BFloat16,
            rtol = BF16_RTOL) skip = !BF16_CONV
    end
end
