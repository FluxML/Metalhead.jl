using Metalhead, Test
using Metalhead.Transformers: KVCache, last_tokens
using Metalhead: SentenceTransformers as ST
using Flux: Flux
include("parity_setup.jl")
using .ParitySetup

# XLA can share a GPU with the CUDA test workers.
get!(ENV, "XLA_REACTANT_GPU_PREALLOCATE", "false")
using Reactant: Reactant

if haskey(ENV, "METALHEAD_REACTANT_BACKEND")
    Reactant.set_default_backend(ENV["METALHEAD_REACTANT_BACKEND"])
end
const DEVICE = Flux.reactant_device(; force = true)
const BACKEND = Reactant.XLA.platform_name(Reactant.XLA.default_backend())
const RTOL = BACKEND == "cpu" ? 1e-5 : 1e-3
const FIXTURES = [
    "convmixer", "convnext_linear_mlp", "densenet_basic", "efficientnet_edge",
    "inception_v3", "mixer", "mobilenetv3_large", "res2net", "resnet_basic",
    "vgg_plain", "vit_tiny", "xception_aligned",
    "bert_tiny", "clip_tiny", "gemma3_tiny", "granite_tiny", "llama_tiny",
    "modernbert_tiny", "qwen3_tiny", "sam3_options", "siglip_tiny", "xlm_roberta_tiny",
    "transformer_flux2_tiny", "autoencoder_kl_tiny", "st_qwen3_lasttoken"]

function fixture_family(name)
    config = Metalhead.source_config(Metalhead.model_source(fixture(name), nothing))
    _, arch = Metalhead.identify(config)
    return Metalhead.lookup(arch).family
end

function reactant_inputs(dir)
    acts = Metalhead.Checkpoint(joinpath(dir, "acts.safetensors"))
    if haskey(acts, "calls/1/input_ids")
        # The first call of st_qwen3_lasttoken, already padded on the right.
        inputs = (; input_ids = acts["calls/1/input_ids"] .+ 1,
            attention_mask = acts["calls/1/attention_mask"])
        return (inputs,), (;)
    end
    return Flux.f32(fixture_inputs(acts))
end

forward(model, args, kwargs) = model(args...; kwargs...)

function compile_forward(model, args, kwargs)
    # Keep Float32 precision on GPUs that default to TF32.
    return Reactant.with_config(; dot_general_precision = Reactant.PrecisionConfig.HIGHEST,
        convolution_precision = Reactant.PrecisionConfig.HIGHEST) do
        Reactant.@compile forward(model, args, kwargs)
    end
end

function output_error(y::AbstractArray, ref::AbstractArray)
    Flux.get_device_type(y) <: Flux.ReactantDevice || return Inf
    size(y) == size(ref) || return Inf
    return relerr(Array(y), ref)
end

function output_error(y::NamedTuple, ref::NamedTuple)
    keys(y) == keys(ref) || return Inf
    return maximum(k -> output_error(y[k], ref[k]), keys(ref))
end

@test sort(fixture_family.(FIXTURES)) ==
      sort!(collect(keys(list_models(; byfamily = true))))

function rotary_constants(x)
    T, D = Metalhead.Transformers, Metalhead.Diffusers
    n = length(x)
    pos = collect(0:(n - 1))
    ids = reshape(repeat(pos; inner = 3), 3, n, 1)
    z = D.ZImageRopeEmbedder(256.0, (4, 2, 2), (64, 64, 64))
    return T.vit_rotary_tables(T.Sam3ViTRotaryEmbedding(8, 10_000.0), (n, 1), 1.0, x),
    T.axial_rotary_tables(T.Qwen3_5VisionRotaryEmbedding(8, 10_000.0), pos, pos, x),
    D.rope_tables(z, ids, trues(n, 1), x)
end

@testset "rotary table tracing" begin
    # An Array of traced scalars emits operations per entry before optimization.
    # Compare growth across shapes, independent of timings and exact op counts.
    function trace_size(n)
        x = DEVICE(zeros(Float32, n))
        hlo = Reactant.@code_hlo optimize = false rotary_constants(x)
        return count("stablehlo.", string(hlo))
    end
    @test 0 < trace_size(32) < 2 * trace_size(4)
end

function qwen_inputs(x, lengths, ids)
    T = Metalhead.Transformers
    m = T.Qwen3_5TextRotaryEmbedding(16, 10_000.0, (2, 1, 2))
    c, s = T.rotary_tables(m, x, ids)
    return (; masked = T.mask_padding(x, lengths), c, s)
end

@testset "Qwen3.5 positions and padding" begin
    args = (ones(Float32, 16, 4, 2), [4, 2], reshape(collect(0:23), 3, 4, 2))
    x, lengths, ids = DEVICE(args)
    f = Reactant.@compile qwen_inputs(x, lengths, ids)
    @test output_error(f(x, lengths, ids), qwen_inputs(args...)) <= RTOL
end

@testset "$name" for name in FIXTURES
    dir = fixture(name)
    model = fixture_model(dir; eltype = Float32)
    args, kwargs = reactant_inputs(dir)
    ref = forward(model, args, kwargs)
    inputs = DEVICE((model, args, kwargs))
    f = compile_forward(inputs...)
    @test output_error(f(inputs...), ref) <= RTOL

    if name == "bert_tiny"
        invalid = DEVICE(reverse(kwargs.attention_mask; dims = 1))
        @test_throws "pad on the right" Metalhead.Transformers.kv_lengths_of(
            invalid, only(args))

        # Reuse the executable with a different mask, including an all-padding column.
        mask = copy(kwargs.attention_mask)
        mask[:, 2] .= 0
        padded = merge(kwargs, (; attention_mask = mask))
        y = f(DEVICE((model, args, padded))...)
        @test output_error(y, forward(model, args, padded)) <= RTOL

        ids = (only(args)[:, 2],)
        single = map(x -> x[:, 2], kwargs)
        inputs = DEVICE((model, ids, single))
        g = compile_forward(inputs...)
        @test output_error(g(inputs...), forward(model, ids, single)) <= RTOL
    end
end

cached_logits(m, ids, cache) = first(m(ids; cache))
cached_forward(m, ids, cache) = m(ids; cache)

const EXT = Base.get_extension(Metalhead, :MetalheadReactantExt)

function executables(owner)
    return [e.executable for e in EXT.COMPILE_CACHE if e.owner.value === owner]
end

Reactant.with_config(; dot_general_precision = Reactant.PrecisionConfig.HIGHEST) do
    @testset "compiled KVCache" begin
        # A three-token window and a full-attention layer, both with unequal offsets.
        host = fixture_model(fixture("gemma3_tiny"); eltype = Float32)
        m = DEVICE(host)
        ids = reshape(collect(1:18), 9, 2)
        ref = host(ids)
        cache = KVCache(m, 2, 9)
        inputs = DEVICE((; input_ids = ids[1:5, :], attention_mask = Int.((1:5) .<= [5 2])))
        token = DEVICE(ids[1:1, :])
        prefill = Reactant.@compile cached_logits(m, inputs, cache)
        step = Reactant.@compile cached_logits(m, token, cache)
        @test Array(cache.lengths) == [0, 0]
        y = prefill(m, inputs, cache)
        @test Array(cache.lengths) == [5, 2]
        @test output_error(last_tokens(y, cache.lengths), last_tokens(ref, [5, 2])) <= RTOL
        for i in 6:9
            token = DEVICE([ids[i, 1] ids[i - 3, 2]])
            y = step(m, token, cache)
            @test Array(cache.lengths) == [i, i - 3]
            @test relerr(dropdims(Array(y); dims = 2), last_tokens(ref, [i, i - 3])) <= RTOL
        end

        # The first sequence overflows, without touching the second.
        y = step(m, DEVICE([1 ids[7, 2]]), cache)
        @test Array(cache.lengths) == [10, 7]
        @test relerr(Array(y)[:, 1, 2], ref[:, 7, 2]) <= RTOL

        # A mask starts new sequences, also in a cache that is not empty.
        y = prefill(m, inputs, cache)
        @test Array(cache.lengths) == [5, 2]
        @test output_error(last_tokens(y, DEVICE([5, 2])), last_tokens(ref, [5, 2])) <= RTOL
        @test length(executables(EXT.gather_last)) == 1
        y = step(m, DEVICE([ids[6, 1] ids[3, 2]]), cache)
        @test relerr(dropdims(Array(y); dims = 2), last_tokens(ref, [6, 3])) <= RTOL

        empty!(cache)
        @test Array(cache.lengths) == [0, 0]
        chunk = DEVICE(ids[1:3, :])
        run = Reactant.@compile cached_forward(m, chunk, cache)
        for rows in (1:3, 4:6, 7:9)
            y, cache = run(m, DEVICE(ids[rows, :]), cache)
            @test Array(cache.lengths) == fill(last(rows), 2)
            @test output_error(y, ref[:, rows, :]) <= RTOL
        end

        # The window buffer grows too, from two tokens to three.
        prompt, lengths = ids[1:2, :], [2, 1]
        decode = Metalhead.Transformers.decoding(m.model.embed_tokens.weight, m, prompt,
            nothing, lengths, 1, 8, (;); headroom = 0)
        @test relerr(decode(nothing), last_tokens(ref, lengths)) <= RTOL
        for i in 1:6
            y = decode([ids[2 + i, 1], ids[1 + i, 2]])
            @test relerr(y, last_tokens(ref, lengths .+ i)) <= RTOL
        end
    end

    @testset "generate" begin
        host = fixture_model(fixture("llama_rope"); eltype = Float32)
        m = DEVICE(host)
        weight = m.model.embed_tokens.weight
        settings = (; max_new_tokens = 5, eos_token_id = nothing, repetition_penalty = 1.2)
        inputs = (; input_ids = [1 2; 3 4; 5 1], attention_mask = [1 1; 1 1; 1 0])
        @test generate(m, inputs; settings...) == generate(host, inputs; settings...)
        compiled = executables(weight)
        @test length(compiled) == 2
        ids = [8 9; 6 3; 5 7; 3 2]
        @test generate(m, ids; settings..., do_sample = true, top_k = 1) ==
              generate(host, ids; settings...)
        @test executables(weight) == compiled
        @test_throws "pad on the right" generate(m, inputs;
            attention_mask = reverse(inputs.attention_mask; dims = 1))

        moe = DEVICE(fixture_model(fixture("qwen3_moe_tiny"); eltype = Float32))
        @test_throws "mixtures of experts" generate(moe, ids; settings...)
    end

    @testset "encode" begin
        model = fixture_model(fixture("st_qwen3_dense"); eltype = Float32)
        t = model[1]
        transformer = ST.Transformer(t.auto_model, IdsTokenizer(Dict{String, Int}()),
            t.max_seq_length, t.do_lower_case, t.truncation_side)
        host = ST.SentenceTransformer((transformer, Base.tail(model.modules)...),
            model.prompts, model.default_prompt_name, model.similarity_fn_name,
            model.truncate_dim)
        m = DEVICE(host)
        weight = m[1].auto_model.embed_tokens.weight
        texts = ["5 6 8", "1 2 3 4", "7 8 9"]
        settings = (; batch_size = 2, truncate_dim = 3, normalize_embeddings = true)
        y = encode_query(m, texts; settings...)
        @test size(y) == (3, 3)
        @test relerr(y, encode_query(host, texts; settings...)) <= RTOL
        compiled = executables(weight)
        @test length(compiled) == 1
        # The prompt length affects mean pooling, even within a single padded length.
        prompt = "1 2 3 4 "
        @test relerr(ST.encode(m, texts; prompt, settings...),
            ST.encode(host, texts; prompt, settings...)) <= RTOL
        @test executables(weight) == compiled
        @test relerr(encode_document(m, texts; settings...),
            encode_document(host, texts; settings...)) <= RTOL
        @test length(executables(weight)) == 2
        # Fewer texts than `batch_size` round up to a power of two.
        for list in (texts, [texts; "4 5"])
            @test relerr(ST.encode(m, list), ST.encode(host, list)) <= RTOL
        end
        @test length(executables(weight)) == 3
    end
end
