using Metalhead, Test
include("../gpu_setup.jl")
using .GPUSetup
using Flux: BFloat16
using CUDA: CUDA
using Metalhead.Transformers: KVCache, last_tokens
using Random: Xoshiro

@testset "fixtures" begin
    @testset "$name" for name in fixtures_of(:Transformers)
        r = check_gpu_fixture(name)
        @test r.on_gpu
        @test r.output <= GPU_RTOL
        @test r.features <= GPU_RTOL
    end
end

@testset "gradient" begin
    for name in ["llama_tiny", "granitemoe_tiny"]
        args, kwargs = gpu_inputs(name)
        model = GPU(fixture_model(fixture(name); eltype = Float32))
        @test check_gradient(model, args...; kwargs...)
    end
end

@testset "Qwen3.5 linear attention" begin
    model = fixture_model(fixture("qwen3_5_text_padded"); eltype = Float32)
    layer = model.model.layers[1].linear_attn
    layer_gpu = GPU(layer)
    hidden = size(layer.in_proj_qkv.weight, 2)
    x = randn(Xoshiro(1), Float32, hidden, 70, 2)
    @test check_gradient(layer_gpu, GPU(x), [70, 66])
    step = x[:, 1:1, :]
    @test Array(layer_gpu(GPU(step))) ≈ layer(step) rtol = GPU_RTOL
end

@testset "bfloat16" begin
    for name in ["llama_tiny", "granitemoe_tiny"]
        args, kwargs = gpu_inputs(name)
        model = GPU(fixture_model(fixture(name); eltype = Float32))
        @test check_half_precision(
            model, args...; T = BFloat16, rtol = BF16_RTOL, kwargs...)
    end
end

# The outputs of a processor move to the GPU but for `original_sizes`, which the
# post-processing reads on the CPU.
@testset "processor outputs" begin
    sam3 = joinpath(pkgdir(Metalhead), "test", "fixtures", "processors", "unsloth--sam3.1")
    proc = create_processor(sam3; size = (; height = 40, width = 40))
    images = [rand(UInt8, 50, 30, 3), rand(UInt8, 20, 60, 3)]
    inputs = GPU(proc(; images))
    @test inputs.pixel_values isa CUDA.CuArray
    @test inputs.original_sizes == ((; height = 30, width = 50), (; height = 60, width = 20))
    # the tiny model's own prompts, as its vocabulary and positions are smaller
    model = GPU(fixture_model(fixture("sam3_tiny"); eltype = Float32))
    input_ids = GPU([1 2; 5 7; 9 3; 2 2])
    outputs = model(merge(inputs, (; input_ids)))
    objects = post_process_instance_segmentation(proc, outputs;
        threshold = 0.0, target_sizes = inputs.original_sizes)
    @test size(objects[2].masks)[1:2] == (20, 60)
end

# The vision-language model of Qwen3.5 on the GPU takes a processor's output, a batch
# padded on the right.
@testset "Qwen3.5 processor outputs" begin
    T = Metalhead.Transformers
    model = fixture_model(fixture("qwen3_5_tiny"); eltype = Float32)
    ip = T.Qwen2VLImageProcessor(; patch_size = 2, image_mean = 0.5, image_std = 0.5,
        size = (; shortest_edge = 16, longest_edge = 256))
    proc = T.Qwen3VLProcessor(ip,
        IdsTokenizer(Dict("<|image_pad|>" => 60, "<|video_pad|>" => 61)))
    rng = Xoshiro(1)
    images = [rand(rng, UInt8, 12, 8, 3), rand(rng, UInt8, 9, 7, 3)]
    inputs = proc(; images,
        text = ["5 62 <|image_pad|> 63 7 8", "62 <|image_pad|> 63 9 10 11 12 13 14"])
    @test inputs.attention_mask[end, :] == [0, 1]
    y = model(inputs)
    model_gpu, inputs_gpu = GPU(model), GPU(inputs)
    y_gpu = model_gpu(inputs_gpu)
    @test y_gpu isa CUDA.CuArray
    @test Array(y_gpu) ≈ y rtol = GPU_RTOL

    n = size(inputs.input_ids, 1)
    cache = KVCache(model_gpu, 2, n + 1)
    prefill, _ = model_gpu(inputs_gpu; cache)
    @test Array(prefill) ≈ y rtol = GPU_RTOL
    lengths = cache.lengths .+ 1
    next = [2 3]
    logits, _ = model_gpu(GPU(next); cache)
    @test logits isa CUDA.CuArray && cache.lengths == lengths
    ids = [inputs.input_ids; ones(Int, 1, 2)]
    for (b, len) in enumerate(lengths)
        ids[len, b] = next[1, b]
    end
    mask = axes(ids, 1) .<= transpose(lengths)
    ref = model(ids; inputs.pixel_values, inputs.image_grid_thw, attention_mask = mask)
    @test Array(dropdims(logits; dims = 2)) ≈ last_tokens(ref, lengths) rtol = GPU_RTOL
end

# The steps of a cache over sequences of different lengths, and over the same length, give
# the logits of the full forward pass.
@testset "key-value cache" begin
    for name in ["llama_tiny", "qwen3_tiny", "granitemoe_tiny", "qwen3_5_text_padded",
            "gemma3_tiny"]
        model = GPU(fixture_model(fixture(name); eltype = Float32))
        vocab = size(model.model.embed_tokens.weight, 2)
        tokens(len, batch) = mod1.((1:len) .* 7 .+ (1:batch)' .* 13, vocab)
        ids = tokens(8, 2)
        steps = [mod1.(tokens(1, 2) .+ 1, vocab), mod1.(tokens(3, 2) .+ 2, vocab)]
        short = name == "gemma3_tiny" ? 1 : 5
        for lengths in ([8, short], [8, 8])
            mask = [i <= l ? 1 : 0 for i in 1:8, l in lengths]
            cache = KVCache(model, 2, 16)
            logits, _ = model(GPU(ids); attention_mask = GPU(mask), cache)
            @test logits isa CUDA.CuArray && cache.lengths == lengths
            last = Array(last_tokens(logits, cache.lengths))
            outputs = [Array(first(model(GPU(step); cache))) for step in steps]
            @test Array(last_tokens(logits, lengths)) == last
            for b in 1:2
                sequence = [ids[1:lengths[b], b]; reduce(vcat, [s[:, b] for s in steps])]
                ref = Array(model(GPU(sequence)))
                @test last[:, b] ≈ ref[:, lengths[b]] rtol = GPU_RTOL
                start = lengths[b]
                for out in outputs
                    n = size(out, 2)
                    @test out[:, :, b] ≈ ref[:, (start + 1):(start + n)] rtol = GPU_RTOL
                    start += n
                end
            end
        end
    end
end

# `generate` gives the tokens of the CPU, greedily and sampling with the same `rng`, past the
# first size of the cache too; the inputs may be on either device.
@testset "generate" begin
    for name in ["generate_qwen3", "generate_gemma3"]
        cpu_model = fixture_model(fixture(name); eltype = Float32)
        model = GPU(cpu_model)
        acts = Metalhead.Checkpoint(joinpath(fixture(name), "acts.safetensors"))
        ids, mask = acts["input_ids"] .+ 1, acts["attention_mask"]
        for kwargs in ((;), (; max_new_tokens = 300, eos_token_id = nothing),
            (; do_sample = true, temperature = 0.7, top_k = 10, top_p = 0.9),
            (; do_sample = true, top_k = 0, top_p = 0.8, min_p = 0.05))
            run(m, ids, mask) = generate(m, ids; attention_mask = mask, rng = Xoshiro(1),
                kwargs...)
            @test run(model, ids, mask) == run(cpu_model, ids, mask)
        end
        @test generate(model, GPU(ids); attention_mask = GPU(mask)) ==
              generate(cpu_model, ids; attention_mask = mask)
    end
    half = GPU(fixture_model(fixture("generate_qwen3"); eltype = BFloat16))
    ids, mask = [3 4; 5 6; 7 1], [1 1; 1 1; 1 0]
    tokens = generate(half, ids; attention_mask = mask, do_sample = true)
    @test tokens isa Matrix{Int} && size(tokens, 2) == 2 && all(in(1:64), tokens)
end
