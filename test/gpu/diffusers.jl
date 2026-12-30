using Metalhead, Test
include("../gpu_setup.jl")
using .GPUSetup
using Flux: BFloat16
using CUDA: CUDA, CuArray

const D = Metalhead.Diffusers

@testset "fixtures" begin
    @testset "$name" for name in filter(!is_pipeline, fixtures_of(:Diffusers))
        r = check_gpu_fixture(name)
        @test r.on_gpu
        @test r.output <= GPU_RTOL
    end
end

@testset "pipelines" begin
    @testset "$name" for name in filter(is_pipeline, fixtures_of(:Diffusers))
        r = check_pipeline_fixture(fixture(name); eltype = Float32, device = GPU)
        for err in r
            @test err <= GPU_RTOL
        end
    end
end

@testset "FLUX.2 block cache" begin
    name = "transformer_flux2_tiny"
    model = GPU(fixture_model(fixture(name); eltype = Float32))
    args = Tuple(first(gpu_inputs(name)))
    x, context, t, img, txt = args
    original = map(Array, args)
    other = (-x, context, t, img, txt)
    short = (x[:, 1:6, :], context, t, img[:, 1:6, :], txt)
    uncached(inputs) = D.flux2_forward(nothing, model, inputs...)
    ref, other_ref = uncached(args), uncached(other)
    y = model(args...)
    @test model(other...) == other_ref
    @test y == ref
    @test map(Array, args) == original

    cache = D.with_block_cache(x) do cache
        first_output = D.flux2_forward(cache, model, args...)
        bytes = sizeof(cache)
        @test bytes > 0
        task = Threads.@spawn model(other...)
        @test D.flux2_forward(cache, model, other...) == other_ref
        @test sizeof(cache) == bytes
        @test D.flux2_forward(cache, model, short...) == uncached(short)
        @test fetch(task) ≈ other_ref
        @test first_output == ref
        return cache
    end
    @test sizeof(cache) == 0

    failed = Ref{Any}()
    block = D.Flux2SingleTransformerBlock(identity, (x, rotary) -> error("interrupted"))
    mod = CUDA.zeros(Float32, 3 * size(x, 1), size(x, 3))
    @test_throws "interrupted" D.with_block_cache(x) do cache
        failed[] = cache
        D.run_block(cache, x, block, x, mod, nothing)
    end
    @test sizeof(failed[]) == 0

    D.with_block_cache(x) do cache
        for dev in CUDA.devices()
            task = Threads.@spawn CUDA.device!(dev) do
                CUDA.stream!(CUDA.CuStream()) do
                    D.with_block_cache(identity, CUDA.zeros(Float32, 1))
                end
            end
            @test fetch(task) !== cache
        end
    end
end

@testset "gradient" begin
    # vae_flux2_options has no attention in its mid blocks
    for name in ["vae_flux2_options", "transformer_flux2_tiny"]
        model = GPU(fixture_model(fixture(name); eltype = Float32))
        @test check_gradient(model, first(gpu_inputs(name))...)
    end
end

@testset "bfloat16" begin
    model = GPU(fixture_model(fixture("vae_flux2_options"); eltype = Float32))
    @test check_half_precision(model, first(gpu_inputs("vae_flux2_options"))...;
        T = BFloat16, rtol = BF16_RTOL) skip = !BF16_CONV
    pipe = GPU(create_model(fixture("flux2_klein_tiny"); pretrained = true,
        eltype = BFloat16))
    embeds = D.encode_prompt(pipe, rand(1:32, 7, 2); text_encoder_out_layers = (1, 2, 3))
    @test embeds isa CuArray{BFloat16}
    if BF16_CONV
        logs, image = Test.collect_test_logs(; min_level = Base.CoreLogging.Warn) do
            pipe(embeds; height = 16, width = 20, num_inference_steps = 2)
        end
        @test image isa CuArray{BFloat16}
        # deprecations, such as Base's of `disable_sigint` on Julia 1.14, aren't the pipeline's
        @test all(l -> l.group === :depwarn, logs)
        edited = pipe(embeds; image = rand(UInt8, 64, 64, 3), height = 16, width = 20,
            num_inference_steps = 1)
        @test edited isa CuArray{BFloat16}
    end
end
