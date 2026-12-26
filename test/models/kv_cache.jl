using Metalhead, Test
include("../parity_setup.jl")
using .ParitySetup
using Metalhead.Transformers: KVCache, decoder, grown, last_tokens

const CACHE_FIXTURES = ["llama_tiny", "llama_options", "llama_rope", "qwen2_tiny",
    "qwen2_options", "qwen3_tiny", "qwen3_options", "qwen3_padded", "qwen3_moe_tiny",
    "qwen3_moe_options", "granite_tiny", "granite_options", "granitemoe_tiny",
    "granitemoe_options", "granitemoeshared_tiny", "granitemoehybrid_tiny",
    "granitemoehybrid_options", "qwen3_5_text_padded", "qwen3_5_moe_text_tiny",
    "qwen3_5_tiny", "gemma3_tiny", "gemma3_options"]

# The tolerance of the fixtures against PyTorch, for float64 models
const RTOL = 1e-8

# deterministic token indices of size (len, batch_size)
tokens(vocab, len, batch_size) = mod1.((1:len) .* 7 .+ (1:batch_size)' .* 13, vocab)

# the logits of `model` for a sequence alone, at the positions of the tokens
alone(model, ids) = model(ids)

@testset "$name" for name in CACHE_FIXTURES
    model = fixture_model(fixture(name))
    vocab = size(first(decoder(model)).embed_tokens.weight, 2)
    ids = tokens(vocab, 12, 3)
    full = model(ids)

    @testset "prefill and steps of one token" begin
        cache = KVCache(model, 3, 16)
        @test cache.lengths == [0, 0, 0]
        logits, returned = model(ids[1:7, :]; cache)
        @test returned === cache && cache.lengths == [7, 7, 7]
        @test relerr(logits, full[:, 1:7, :]) <= RTOL
        for j in 8:12
            logits, _ = model(ids[j:j, :]; cache)
            @test relerr(logits, full[:, j:j, :]) <= RTOL
        end
        @test cache.lengths == [12, 12, 12]
    end

    @testset "steps of several tokens" begin
        cache = KVCache(model, 3, 12)
        for chunk in (1:3, 4:7, 8:8, 9:12)
            logits, _ = model(ids[chunk, :]; cache)
            @test relerr(logits, full[:, chunk, :]) <= RTOL
        end
    end

    @testset "sequences of different lengths" begin
        lengths = [12, 8, 5]
        mask = [i <= l for i in 1:12, l in lengths]
        cache = KVCache(model, 3, 20)
        logits, _ = model(ids; attention_mask = mask, cache)
        @test cache.lengths == lengths
        # the next-token logits are at the last token of each sequence, not at the end
        last = last_tokens(logits, cache.lengths)
        @test size(last) == (vocab, 3)
        steps = [tokens(vocab, 1, 3), tokens(vocab, 3, 3) .+ 1, tokens(vocab, 1, 3) .+ 2]
        steps = [mod1.(s, vocab) for s in steps]
        outputs = [logits]
        for step in steps
            push!(outputs, first(model(step; cache)))
        end
        @test cache.lengths == lengths .+ 5
        for b in 1:3
            # each sequence as it runs alone
            sequence = [ids[1:lengths[b], b]; reduce(vcat, [s[:, b] for s in steps])]
            ref = alone(model, sequence)
            @test relerr(logits[:, 1:lengths[b], b], ref[:, 1:lengths[b]]) <= RTOL
            @test relerr(last[:, b], ref[:, lengths[b]]) <= RTOL
            start = lengths[b]
            for (step, out) in zip(steps, outputs[2:end])
                n = size(step, 1)
                @test relerr(out[:, :, b], ref[:, (start + 1):(start + n)]) <= RTOL
                start += n
            end
        end
    end

    @testset "greedy loop" begin
        lengths = [9, 6, 4]
        mask = [i <= l for i in 1:9, l in lengths]
        prompts = ids[1:9, :]
        cache = KVCache(model, 3, 20)
        logits, _ = model(prompts; attention_mask = mask, cache)
        next = argmax.(eachcol(last_tokens(logits, cache.lengths)))
        generated = [next]
        for _ in 1:6
            logits, _ = model(reshape(next, 1, :); cache)
            next = argmax.(eachcol(dropdims(logits; dims = 2)))
            push!(generated, next)
        end
        for b in 1:3
            sequence = prompts[1:lengths[b], b]
            for _ in 1:7
                # not push!: on Julia 1.10 the model's reshape makes `sequence` unresizable
                sequence = [sequence; argmax(model(sequence)[:, end])]
            end
            @test sequence[(lengths[b] + 1):end] == getindex.(generated, b)
        end
    end
end

@testset "Qwen3.5 cache growth and reset" begin
    model = fixture_model(fixture("qwen3_5_text_padded"))
    vocab = size(model.model.embed_tokens.weight, 2)
    lengths = [130, 90, 2]
    ids = tokens(vocab, maximum(lengths), length(lengths))
    mask = (1:size(ids, 1)) .<= transpose(lengths)
    prefill, cache = model(ids; attention_mask = mask, cache = KVCache(model, 3, 130))
    larger = grown(cache, model, 133)
    step = tokens(vocab, 3, 3)
    logits, _ = model(step; cache = larger)
    @test cache.lengths == lengths
    @test larger.lengths == lengths .+ 3
    for (b, len) in enumerate(lengths)
        ref = model([ids[1:len, b]; step[:, b]])
        @test relerr(prefill[:, 1:len, b], ref[:, 1:len]) <= RTOL
        @test relerr(logits[:, :, b], ref[:, (len + 1):end]) <= RTOL
    end

    empty!(larger)
    @test larger.lengths == zeros(Int, 3)
    logits, _ = model(step; cache = larger)
    @test relerr(logits, model(step)) <= RTOL
end

@testset "Qwen3.5 with only linear attention" begin
    model = create_model(fixture("qwen3_5_text_tiny"); pretrained = false,
        eltype = Float64, num_hidden_layers = 1, layer_types = ["linear_attention"])
    ids = [3, 4, 5]
    cache = KVCache(model, 1, 4)
    model(ids; cache)
    logits, _ = model([6]; cache)
    @test relerr(logits, model([ids; 6])[:, 4:4]) <= RTOL
    @test generate(model, ids; max_new_tokens = 3, eos_token_id = nothing) ==
          Parity.greedy_decode(model, ids, 3)[4:end]
end

@testset "Qwen3.5 image prefill and continuation" begin
    dir = fixture("qwen3_5_tiny")
    model = fixture_model(dir)
    (ids,), inputs = fixture_inputs(Metalhead.Checkpoint(joinpath(dir, "acts.safetensors")))
    (; pixel_values, image_grid_thw, attention_mask) = inputs
    # Keep only the second sequence's image for different rotary deltas in one batch.
    ids[ids[:, 1] .== model.model.image_token_id + 1, 1] .= 1
    first_patches = sum(prod, eachcol(image_grid_thw[:, 1:2]))
    images = (; pixel_values = pixel_values[:, (first_patches + 1):end],
        image_grid_thw = image_grid_thw[:, 3:3])
    prompt = (; input_ids = ids, attention_mask, images...)
    lengths = vec(sum(attention_mask; dims = 1))
    cache = KVCache(model, 2, size(ids, 1))
    prefill, returned = model(prompt; cache)
    @test returned === cache && cache.lengths == lengths
    @test cache.rope_deltas == [0, -3]

    cache = grown(cache, model, size(ids, 1) + 4)
    @test_throws "pass images only at the prefill" model(prompt; cache)
    step = tokens(size(model.lm_head.weight, 1), 4, 2)
    first_step, _ = model(step[1:1, :]; cache)
    rest, _ = model(step[2:4, :]; cache)
    @test cache.lengths == lengths .+ 4
    full = fill(1, size(ids, 1) + 4, 2)
    for (b, len) in enumerate(lengths)
        full[1:len, b] .= ids[1:len, b]
        full[(len + 1):(len + 4), b] .= step[:, b]
    end
    mask = axes(full, 1) .<= transpose(lengths .+ 4)
    ref = model(full; attention_mask = mask, images...)
    generated = generate(model, prompt; do_sample = false, max_new_tokens = 2,
        eos_token_id = nothing)
    for (b, len) in enumerate(lengths)
        @test relerr(prefill[:, 1:len, b], ref[:, 1:len, b]) <= RTOL
        @test relerr(first_step[:, :, b], ref[:, (len + 1):(len + 1), b]) <= RTOL
        @test relerr(rest[:, :, b], ref[:, (len + 2):(len + 4), b]) <= RTOL
        image_inputs = b == 1 ? (;) : images
        expected = Parity.greedy_decode(model, ids[1:len, b], 2; image_inputs...)
        @test generated[:, b] == expected[(len + 1):end]
    end

    empty!(cache)
    @test cache.rope_deltas == [0, 0]
    logits, _ = model(step; cache)
    @test relerr(logits, model(step)) <= RTOL
end

@testset "Gemma 3 cache growth across the window boundary" begin
    model = fixture_model(fixture("gemma3_tiny"))
    full = tokens(size(model.lm_head.weight, 1), 10, 2)
    ref = [model(full[:, b]) for b in 1:2]
    lengths = [2, 1]
    ids = full[1:2, :]
    mask = axes(ids, 1) .<= transpose(lengths)
    cache = KVCache(model, 2, 2)
    model(ids; attention_mask = mask, cache)
    @test size.(cache.keys, 3) == [2, 2, 2]

    for (n, capacity) in ((1, 7), (4, 7), (1, 10), (2, 10))
        cache.max_len == capacity || (cache = grown(cache, model, capacity))
        @test size.(cache.keys, 3) == size.(cache.values, 3) == [3, capacity, 3]
        rows = [(len + 1):(len + n) for len in lengths]
        step = hcat((full[rows[b], b] for b in 1:2)...)
        logits, _ = model(step; cache)
        for b in 1:2
            @test relerr(logits[:, :, b], ref[b][:, rows[b]]) <= RTOL
        end
        lengths .+= n
        @test cache.lengths == lengths
    end

    empty!(cache)
    logits, _ = model(ids; attention_mask = mask, cache)
    @test cache.lengths == [2, 1]
    @test relerr(logits, model(ids; attention_mask = mask)) <= RTOL
end

@testset "Gemma 3 with only sliding-window layers" begin
    model = create_model(fixture("gemma3_tiny"); pretrained = true, eltype = Float64,
        layer_types = fill("sliding_attention", 3), sliding_window = 1)
    ids = [3, 4, 5, 6, 7]
    cache = KVCache(model, 1, length(ids))
    @test cache.max_len == length(ids) && all(==(1), size.(cache.keys, 3))
    model(ids[1:2]; cache)
    logits, _ = model(ids[3:4]; cache)
    ref = model(ids)
    @test relerr(logits, ref[:, 3:4]) <= RTOL
    logits, _ = model(ids[5:5]; cache)
    @test relerr(logits, ref[:, 5:5]) <= RTOL
end

@testset "Retrying a Gemma 3 chunk" begin
    T = Metalhead.Transformers
    model = fixture_model(fixture("gemma3_tiny"))
    m = model.model
    failing_decoder = T.LlamaModel(m.embed_tokens, m.layers, _ -> error("failed norm"),
        m.rotary_emb)
    failing_model = T.Gemma3ForCausalLM(failing_decoder, model.lm_head,
        model.final_logit_softcapping, model.generation_config)
    ids = collect(3:13)
    cache = KVCache(model, 1, length(ids))
    model(ids[1:6]; cache)
    @test_throws "failed norm" failing_model(ids[7:10]; cache)
    @test cache.lengths == [6]
    logits, _ = model(ids[7:10]; cache)
    @test relerr(logits, model(ids)[:, 7:10]) <= RTOL
end

@testset "inputs and outputs" begin
    model = fixture_model(fixture("llama_tiny"))
    vocab = size(model.model.embed_tokens.weight, 2)
    ids = tokens(vocab, 6, 2)
    mask = [i <= l for i in 1:6, l in (6, 4)]

    # a vector is a sequence, and the output of a processor a NamedTuple
    cache = KVCache(model, 1, 8)
    logits, _ = model(ids[:, 1]; cache)
    @test size(logits) == (vocab, 6) && relerr(logits, model(ids[:, 1])) <= RTOL
    logits, _ = model(ids[1:1, 1]; cache)
    @test size(logits) == (vocab, 1) && cache.lengths == [7]
    cache = KVCache(model, 2, 8)
    logits, _ = model((; input_ids = ids, attention_mask = mask); cache)
    @test relerr(logits, model(ids; attention_mask = mask)) <= RTOL
    features, _ = forward_features(model, ids[1:1, :]; cache)
    @test size(features) == (size(model.model.norm.weight, 1), 1, 2)
    @test cache.lengths == [7, 5]

    # the features and logits agree
    cache = KVCache(model, 2, 8)
    features, _ = forward_features(model, ids; cache)
    @test relerr(features, forward_features(model, ids)) <= RTOL

    # the head on the last tokens only, as `last_tokens` of the logits
    @test relerr(forward_head(model, last_tokens(features, [6, 4])),
        last_tokens(model(ids; attention_mask = mask), [6, 4])) <= RTOL

    # an empty cache starts again
    empty!(cache)
    @test cache.lengths == [0, 0]
    logits, _ = model(ids; attention_mask = mask, cache)
    @test cache.lengths == [6, 4]
    @test relerr(logits, model(ids; attention_mask = mask)) <= RTOL

    # the buffers have the type of the weights
    @test eltype(first(cache.keys)) == Float64
    half = fixture_model(fixture("llama_tiny"); eltype = Float16)
    cache = KVCache(half, 2, 8)
    @test eltype(first(cache.values)) == Float16
    logits, _ = half(ids; cache)
    @test eltype(logits) == Float16 && all(isfinite, logits)
    @test sprint(show, cache) ==
          "KVCache(2 layers, 2 sequences of up to 8 tokens, lengths = [6, 6])"
end

@testset "errors" begin
    model = fixture_model(fixture("llama_tiny"))
    vocab = size(model.model.embed_tokens.weight, 2)
    ids = tokens(vocab, 6, 2)
    mask = [i <= l for i in 1:6, l in (6, 4)]
    cache = KVCache(model, 2, 8)
    model(ids; cache)
    @test_throws "don't fit" model(ids; cache)
    @test cache.lengths == [6, 6]
    @test_throws "only goes with the first call of an empty cache" model(ids[1:1, :];
        attention_mask = mask[1:1, :], cache)
    @test_throws "for 2 sequences" model(ids[:, 1:1]; cache)
    @test_throws "must pad on the right" model(ids; attention_mask = .!mask, cache = KVCache(
        model, 2, 8))
    @test_throws "must be positive" KVCache(model, 0, 8)
    @test_throws "must be positive" KVCache(model, 2, 0)
    @test_throws "the cache has 3 layers, the model 2" model.model(ids;
        cache = KVCache(fixture_model(fixture("llama_options")), 2, 8))

    qwen = fixture_model(fixture("qwen3_5_text_tiny"))
    @test_throws "omit `position_ids`" qwen(ids; position_ids = zeros(Int, 3, 6, 2),
        cache = KVCache(qwen, 2, 8))

    vlm = fixture_model(fixture("qwen3_5_tiny"))
    ids = tokens(size(first(decoder(vlm)).embed_tokens.weight, 2), 6, 2)
    vlm_cache = KVCache(vlm, 2, 8)
    @test_throws "need their `image_grid_thw`" vlm(ids; pixel_values = ones(1, 1),
        cache = vlm_cache)
    logits, _ = vlm((; input_ids = ids); cache = vlm_cache)
    @test relerr(logits, vlm(ids)) <= RTOL
end
