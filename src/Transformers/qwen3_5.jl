# Ported from transformers.models.qwen3_5.modeling_qwen3_5 (transformers 5.20, Apache-2.0,
# The Hugging Face Team): the text model `Qwen3_5ForCausalLM`, a hybrid of gated attention
# and gated delta rule (linear attention) layers. Validated against
# test/fixtures/qwen3_5_text_*.

"""
    Qwen3_5TextRotaryEmbedding(rotary_dim, rope_theta, mrope_section)

The interleaved multimodal rotary embedding (MRoPE) of Qwen3.5, which rotates the first
`rotary_dim` features of each head. Its frequency `j` (from 0) turns with the height
position if `j % 3 == 1` and `j < 3 * mrope_section[2]`, with the width position if
`j % 3 == 2` and `j < 3 * mrope_section[3]`, and with the temporal position otherwise; the
three are equal for text.
"""
@concrete struct Qwen3_5TextRotaryEmbedding
    rotary_dim
    rope_theta
    mrope_section
end
Flux.@layer Qwen3_5TextRotaryEmbedding

qwen3_5_text_rotary(m::Qwen3_5TextRotaryEmbedding) =
    RotaryEmbedding(m.rotary_dim, (; rope_type = "default", m.rope_theta))

# The cosines and sines (rotary_dim ÷ 2, 1, seq_len, batch) of the positions
# `position_ids`, of size (3, seq_len, batch) or (3, seq_len, 1), in the element type and on
# the device of the hidden states `x`. A first row of four is transformers' text position,
# which only its attention mask reads.
function rotary_tables(m::Qwen3_5TextRotaryEmbedding, x, position_ids)
    return ChainRulesCore.ignore_derivatives() do
        n, b = size(x, 2), size(x, 3)
        if position_ids === nothing
            c, s = rotary_tables(qwen3_5_text_rotary(m), x, n)
            return reshape(c, :, 1, n, 1), reshape(s, :, 1, n, 1)
        end
        pos = position_ids
        size(pos, 1) == 4 && (pos = pos[2:4, :, :])
        size(pos, 1) == 3 && size(pos, 2) == n && size(pos, 3) in (1, b) ||
            error("`position_ids` must have size (3, $n, $b), got $(size(pos))")
        pos = device_positions(x, pos)
        freqs = inv_freq((; rope_type = "default", m.rope_theta), m.rotary_dim, x)
        section = m.mrope_section
        j = 0:(length(freqs) - 1)
        rows = similar(x, Int, length(freqs))
        rows .= 1 .+ ((j .% 3 .== 1) .& (j .< 3 * section[2])) .+
                2 .* ((j .% 3 .== 2) .& (j .< 3 * section[3]))
        angles = reshape(freqs, :, 1, 1, 1) .*
                 reshape(pos[rows, :, :], :, 1, n, size(pos, 3))
        T = eltype(x)
        return T.(cos.(angles)), T.(sin.(angles))
    end
end

# transformers' `apply_rotary_pos_emb` with partial rotation: the first `2 * size(cos, 1)`
# features of each head of `x` (head_dim, heads, seq_len, batch) are rotated, the feature
# `k` with `k + size(cos, 1)` (`rotate_half`), and the others are kept.
function apply_partial_rotary(x, cos, sin)
    h = size(cos, 1)
    x1, x2 = x[1:h, :, :, :], x[(h + 1):(2h), :, :, :]
    return cat(x1 .* cos .- x2 .* sin, x2 .* cos .+ x1 .* sin, x[(2h + 1):end, :, :, :];
        dims = 1)
end

# `Qwen3Attention` whose `q_proj` also gives a gate for each head, multiplying the output by
# its sigmoid, and whose rotary embedding is partial.
@concrete struct Qwen3_5Attention
    head_dim
    q_proj
    k_proj
    v_proj
    o_proj
    q_norm
    k_norm
    attention_dropout
end
Flux.@layer Qwen3_5Attention

function (m::Qwen3_5Attention)(x, position_embeddings, kv_lengths = nothing,
        cache = nothing)
    _, n, b = size(x)
    query_gate = reshape(m.q_proj(x), m.head_dim, 2, :, n, b)
    q = m.q_norm(query_gate[:, 1, :, :, :])
    gate = reshape(query_gate[:, 2, :, :, :], :, n, b)
    k = m.k_norm(reshape(m.k_proj(x), m.head_dim, :, n, b))
    v = reshape(m.v_proj(x), m.head_dim, :, n, b)
    cos, sin = position_embeddings
    q = apply_partial_rotary(q, cos, sin)
    k = apply_partial_rotary(k, cos, sin)
    y = attend(q, k, v, kv_lengths, cache; fdrop = attention_fdrop(m.attention_dropout, q))
    return m.o_proj(reshape(y, :, n, b) .* sigmoid.(gate))
end

"""
    Qwen3_5RMSNormGated(dim; eps)

The RMSNorm of the output of the gated delta rule, multiplied by `activation(gate)` (SiLU),
computed in at least `Float32`. Under `f16`/`bf16` its `weight` stays `Float32`.
"""
@concrete struct Qwen3_5RMSNormGated
    weight
    variance_epsilon
    activation
end
Flux.@layer Qwen3_5RMSNormGated
Flux.f16(m::Qwen3_5RMSNormGated, cx) = f32(m, cx)
Flux.bf16(m::Qwen3_5RMSNormGated, cx) = f32(m, cx)

function Qwen3_5RMSNormGated(dim::Integer; eps)
    return Qwen3_5RMSNormGated(init_array(Flux.ones32, dim; norm = true), Float64(eps), swish)
end

function (m::Qwen3_5RMSNormGated)(x, gate)
    T = promote_type(eltype(x), Float32)
    y = NNlib.rmsnorm(m.weight, x; eps = m.variance_epsilon) .* m.activation.(T.(gate))
    return eltype(y) == eltype(x) ? y : eltype(x).(y)
end

"""
    Qwen3_5GatedDeltaNet

The linear attention of Qwen3.5: a gated delta rule (Yang et al., 2024) over the queries,
keys and values of `in_proj_qkv`, after a causal depthwise convolution `conv1d`. Its
recurrent state, `(head_v_dim, head_k_dim)` per value head, decays by
`exp(-exp(A_log) * softplus(in_proj_a(x) + dt_bias))` at each token and is written with
the rate `sigmoid(in_proj_b(x))`. The output is normed and gated by `in_proj_z(x)`.
Under `f16`/`bf16` its `A_log` stays `Float32`, as in the checkpoints: in `BFloat16` it
would err by up to 1.5% on the decay rate `exp(A_log)`.
"""
@concrete struct Qwen3_5GatedDeltaNet
    num_k_heads
    num_v_heads
    head_k_dim
    head_v_dim
    conv1d
    activation
    dt_bias
    A_log
    norm
    out_proj
    in_proj_qkv
    in_proj_z
    in_proj_b
    in_proj_a
end
Flux.@layer Qwen3_5GatedDeltaNet

# Unlike the norms, which stay Float32 whole, only `A_log` does here: the rest converts.
function convert_except_A_log(convert, m::Qwen3_5GatedDeltaNet, cx)
    fields, rebuild = Functors.functor(m)
    cast(k, c) = k === :A_log ? f32(c, cx) : convert(c, cx)
    return rebuild(NamedTuple{keys(fields)}(map(cast, keys(fields), values(fields))))
end
Flux.f16(m::Qwen3_5GatedDeltaNet, cx) = convert_except_A_log(f16, m, cx)
Flux.bf16(m::Qwen3_5GatedDeltaNet, cx) = convert_except_A_log(bf16, m, cx)

function (m::Qwen3_5GatedDeltaNet)(x, kv_lengths = nothing)
    return first(gated_delta_forward(m, x, kv_lengths))
end

function gated_delta_forward(m::Qwen3_5GatedDeltaNet, x, kv_lengths, state = nothing)
    lengths = state === nothing ? nothing : kv_lengths
    conv_state, recurrent_state = something(state, (nothing, nothing))
    x = mask_padding(x, kv_lengths)
    _, n, b = size(x)
    key_dim = m.head_k_dim * m.num_k_heads
    projected = m.in_proj_qkv(x)
    # Flux.Conv stores the filter flipped. Widen its weights to accumulate in Float32
    # under f16 or bf16, as cuDNN does.
    w = view(m.conv1d.weight, size(m.conv1d.weight, 1):-1:1, 1, :)
    Acc = promote_type(eltype(w), Float32)
    mixed, conv_state = NNlib.causal_conv1d(projected, eltype(w) === Acc ? w : Acc.(w);
        state = conv_state, lengths)
    qkv = m.activation.(eltype(projected).(mixed))
    q = reshape(qkv[1:key_dim, :, :], m.head_k_dim, :, n, b)
    k = reshape(qkv[(key_dim + 1):(2key_dim), :, :], m.head_k_dim, :, n, b)
    v = reshape(qkv[(2key_dim + 1):end, :, :], m.head_v_dim, :, n, b)
    z = reshape(m.in_proj_z(x), m.head_v_dim, :, n, b)
    beta = sigmoid.(m.in_proj_b(x))
    # in at least Float32, as transformers' `.float()`
    T = promote_type(eltype(x), Float32)
    g = .-exp.(T.(m.A_log)) .* softplus.(T.(m.in_proj_a(x)) .+ T.(m.dt_bias))
    y, recurrent_state = chunk_gated_delta_rule(q, k, v, g, beta, recurrent_state; lengths)
    y = m.norm(reshape(y, m.head_v_dim, :), reshape(z, m.head_v_dim, :))
    return m.out_proj(reshape(y, :, n, b)), (conv_state, recurrent_state)
end

# transformers' `apply_mask_to_padding_states`: zero the padding of a batch padded on the
# right before the linear attention, whose state would carry it to the following tokens.
function mask_padding(x, kv_lengths)
    n = size(x, 2)
    kv_lengths === nothing && return x
    kv_lengths isa Array && all(==(n), kv_lengths) && return x
    mask = ChainRulesCore.ignore_derivatives() do
        to_device_of(x, reshape((1:n) .<= kv_lengths', 1, n, :))
    end
    return x .* mask
end

"""
    chunk_gated_delta_rule(q, k, v, g, beta; chunk_size = 64)

transformers' `torch_chunk_gated_delta_rule` with `use_qk_l2norm_in_kernel = true`, for the
queries and keys `q` and `k` (head_k_dim, key_heads, seq_len, batch), the values `v`
(head_v_dim, value_heads, seq_len, batch), and the log decays `g` and write rates `beta`
(value_heads, seq_len, batch). Each group of `value_heads ÷ key_heads` consecutive value
heads shares a query and key head.

After L2-normalising `q` and `k` in at least `Float32`, `NNlib.gated_delta_rule` computes
the recurrence in chunks of up to `chunk_size` tokens and returns outputs in the element
type of `v`.
"""
function chunk_gated_delta_rule(q, k, v, g, beta; chunk_size = 64)
    return first(chunk_gated_delta_rule(q, k, v, g, beta, nothing; chunk_size))
end

function chunk_gated_delta_rule(q, k, v, g, beta, initial_state;
        chunk_size = 64, lengths = nothing)
    T = promote_type(eltype(q), eltype(k), eltype(v), Float32)
    return NNlib.gated_delta_rule(l2norm(T.(q)), l2norm(T.(k)), v, g, beta;
        initial_state, lengths, chunk_size)
end

# transformers' `l2norm` over the features
l2norm(x; eps = 1e-6) = x .* inv.(sqrt.(sum(abs2, x; dims = 1) .+ eltype(x)(eps)))

# A decoder layer has either a linear attention `linear_attn` or a full attention
# `self_attn`, the other being `nothing`.
@concrete struct Qwen3_5DecoderLayer
    linear_attn
    self_attn
    mlp
    input_layernorm
    post_attention_layernorm
end
Flux.@layer Qwen3_5DecoderLayer

function (m::Qwen3_5DecoderLayer)(x, position_embeddings, kv_lengths = nothing)
    h = m.input_layernorm(x)
    h = m.self_attn === nothing ? m.linear_attn(h, kv_lengths) :
        m.self_attn(h, position_embeddings, kv_lengths)
    x = x .+ h
    return x .+ m.mlp(m.post_attention_layernorm(x))
end

@concrete struct Qwen3_5TextModel
    embed_tokens
    layers
    norm
    rotary_emb
end
Flux.@layer Qwen3_5TextModel

function (m::Qwen3_5TextModel)(input_ids::AbstractMatrix{<:Integer};
        attention_mask = nothing, position_ids = nothing, cache = nothing)
    if cache !== nothing
        position_ids === nothing || throw(ArgumentError(
            "omit `position_ids` when using a Qwen3.5 text cache"))
        return cached_forward(m, input_ids, attention_mask, cache)
    end
    return qwen3_5_decode(m, m.embed_tokens(input_ids), position_ids; attention_mask)
end

function (m::Qwen3_5TextModel)(input_ids::AbstractVector{<:Integer};
        attention_mask = nothing, position_ids = nothing, cache = nothing)
    mask = attention_mask === nothing ? nothing : reshape(attention_mask, :, 1)
    pos = position_ids === nothing ? nothing :
          reshape(position_ids, size(position_ids, 1), :, 1)
    return one_output(m(reshape(input_ids, :, 1); attention_mask = mask,
        position_ids = pos, cache))
end

"""
    qwen3_5_decode(model::Qwen3_5TextModel, inputs_embeds, position_ids; attention_mask = nothing)

The hidden states (hidden_size, seq_len, batch_size) after the final norm of the Qwen3.5
text model for the input embeddings `inputs_embeds` (hidden_size, seq_len, batch_size),
transformers' `Qwen3_5TextModel.forward(inputs_embeds=...)`. `position_ids` are the
temporal, height and width positions of the tokens for the rotary embedding, an integer
array (3, seq_len, batch_size) or (3, seq_len, 1) of 0-based positions (torch's
`position_ids` (3, batch_size, seq_len) permuted), or `nothing` for `0:seq_len-1` on each
row, those of text. `attention_mask` (seq_len, batch_size) marks the tokens of a batch
padded on the right, as for the token indices.
"""
function qwen3_5_decode(m::Qwen3_5TextModel, inputs_embeds, position_ids;
        attention_mask = nothing)
    x, position_embeddings, kv_lengths = decoder_inputs(m, inputs_embeds, position_ids,
        attention_mask)
    for layer in m.layers
        x = layer(x, position_embeddings, kv_lengths)
    end
    return m.norm(x)
end

# The inputs of the decoder layers: the hidden states, the rotary tables and the lengths of
# the sequences of a batch padded on the right.
function decoder_inputs(m::Qwen3_5TextModel, inputs_embeds, position_ids, attention_mask)
    kv_lengths = kv_lengths_of(attention_mask, view(inputs_embeds, 1, :, :))
    position_embeddings = rotary_tables(m.rotary_emb, inputs_embeds, position_ids)
    return inputs_embeds, position_embeddings, kv_lengths
end

function build_kv_cache(m::Qwen3_5TextModel, batch_size, max_len)
    weight = m.embed_tokens.weight
    Flux.get_device_type(weight) <: Flux.ReactantDevice &&
        throw(ArgumentError("Qwen3.5's recurrent cache is not supported on Reactant"))
    attentions = (layer.self_attn for layer in m.layers if layer.self_attn !== nothing)
    keys, values = kv_buffers(weight, attentions, batch_size, max_len)
    T = eltype(weight)
    C = typeof(similar(weight, T, 0, 0, 0))
    R = typeof(similar(weight, promote_type(T, Float32), 0, 0, 0, 0))
    states = Vector{Union{Nothing, Tuple{C, R}}}(nothing, length(m.layers) - length(keys))
    positions = isempty(keys) ? nothing :
                rotary_tables(qwen3_5_text_rotary(m.rotary_emb), weight, max_len)
    return KVCache(keys, values, zeros(Int, batch_size), positions, states,
        zeros(Int, batch_size), max_len)
end

function qwen3_5_cache_tables(tables, n, offset)
    selected = if offset isa Integer
        positions = (offset + 1):(offset + n)
        map(t -> view(t, :, positions), tables)
    else
        positions = (1:n) .+ offset'
        map(t -> NNlib.gather(t, positions), tables)
    end
    return map(t -> reshape(t, size(t, 1), 1, n, size(t, 3)), selected)
end

function cached_forward(m::Qwen3_5TextModel, input_ids, attention_mask, cache::KVCache)
    start, stop, kv_lengths = cache_step_lengths(cache, input_ids, attention_mask)
    return cached_qwen3_5_decode(m, m.embed_tokens(input_ids), cache, start, stop, kv_lengths)
end

function cached_qwen3_5_decode(m::Qwen3_5TextModel, x, cache::KVCache, start, stop,
        kv_lengths; position_ids = nothing)
    states = cache.linear_states
    nlinear = count(l -> l.linear_attn !== nothing, m.layers)
    states !== nothing && length(states) == nlinear &&
        length(cache.keys) == length(m.layers) - nlinear ||
        throw(ArgumentError("the cache must match the Qwen3.5 decoder layers"))
    offset = allequal(start) ? first(start) : start
    tables = if isempty(cache.keys)
        nothing
    elseif position_ids === nothing
        # Images compress rotary positions while occupying one cache slot per token.
        rope_start = start .+ cache.rope_deltas
        rope_offset = allequal(rope_start) ? first(rope_start) : rope_start
        qwen3_5_cache_tables(cache.position_embeddings, size(x, 2), rope_offset)
    else
        rotary_tables(m.rotary_emb, x, position_ids)
    end
    # Commit the recurrent states, rotary deltas and lengths after a successful pass.
    next_states = similar(states)
    linear, attention = 0, 0
    for layer in m.layers
        h = layer.input_layernorm(x)
        if layer.self_attn === nothing
            linear += 1
            state = something(states[linear], (nothing, nothing))
            h, next_states[linear] = gated_delta_forward(layer.linear_attn, h, kv_lengths,
                state)
        else
            attention += 1
            layer_cache = LayerCache(cache.keys[attention], cache.values[attention],
                start, stop, offset)
            h = layer.self_attn(h, tables, kv_lengths, layer_cache)
        end
        x = x .+ h
        x = x .+ layer.mlp(layer.post_attention_layernorm(x))
    end
    x = m.norm(x)
    if position_ids !== nothing
        for (b, len) in enumerate(stop)
            cache.rope_deltas[b] = iszero(len) ? 0 :
                                   maximum(view(position_ids, :, 1:len, b)) + 1 - len
        end
    end
    copyto!(states, next_states)
    cache.lengths .= stop
    return x, cache
end

@concrete struct Qwen3_5ForCausalLM <: CausalLM
    model
    lm_head
    generation_config
end
Flux.@layer Qwen3_5ForCausalLM

cacheable(::Qwen3_5ForCausalLM) = true

function forward_features(m::Qwen3_5ForCausalLM, input_ids::AbstractArray{<:Integer};
        attention_mask = nothing, position_ids = nothing, cache = nothing)
    return m.model(input_ids; attention_mask, position_ids, cache)
end

function forward_head(m::Qwen3_5ForCausalLM, x; pre_logits::Bool = false)
    return pre_logits ? x : m.lm_head(x)
end

function forward_intermediates(m::Qwen3_5ForCausalLM, input_ids::AbstractMatrix{<:Integer};
        indices = nothing, norm::Bool = false, stop_early::Bool = false,
        intermediates_only::Bool = false, attention_mask = nothing, position_ids = nothing)
    return decoder_intermediates(m.model, m.model.embed_tokens(input_ids), position_ids,
        attention_mask; indices, norm, stop_early, intermediates_only)
end

# `forward_intermediates` of the decoder `model` for the input embeddings `inputs_embeds`.
function decoder_intermediates(model::Qwen3_5TextModel, inputs_embeds, position_ids,
        attention_mask; indices, norm, stop_early, intermediates_only)
    take, max_index = feature_take_indices(length(model.layers), indices)
    x, position_embeddings, kv_lengths = decoder_inputs(model, inputs_embeds, position_ids,
        attention_mask)
    layers = [h -> layer(h, position_embeddings, kv_lengths) for layer in model.layers]
    outs = stage_outputs(layers, x, stop_early ? max_index : length(layers))
    intermediates = [norm ? model.norm(outs[i]) : outs[i] for i in take]
    intermediates_only && return intermediates
    return model.norm(last(outs)), intermediates
end

"""
    qwen3_5_text_model(; vocab_size = 248320, hidden_size = 4096, num_hidden_layers = 32, kwargs...)

Port of transformers' `Qwen3_5TextModel`, the decoder of Qwen3.5, built from the fields of
its `Qwen3_5TextConfig` with the same names and defaults, and `full_attention_interval`,
`rope_theta`, `rope_scaling` and `partial_rotary_factor`, which the config reads from
config.json. It maps token indices of size `(seq_len, batch_size)`, or a vector, to the
hidden states after the final norm, and takes the keywords `attention_mask` and
`position_ids` (see [`qwen3_5_decode`](@ref Metalhead.Transformers.qwen3_5_decode), which
takes input embeddings instead).

Its layers have either a gated delta rule (`"linear_attention"`, `Qwen3_5GatedDeltaNet`) or
causal attention (`"full_attention"`), as `layer_types` says, by default every
`full_attention_interval`-th layer. The attention has a sigmoid gate on its output, norms
its queries and keys per head and rotates the first `head_dim * partial_rotary_factor`
features of each with the multimodal rotary embedding of `rope_parameters["mrope_section"]`
(only the default `rope_type`). The RMSNorms scale by `1 + weight`. The output of the gated
delta rule is gated with SiLU, as in transformers, which ignores `output_gate_type`: it may
be `nothing`, `"silu"` or `"swish"` (Qwen3.8's), and other values are an error.
"""
function qwen3_5_text_model(; vocab_size = 248_320, hidden_size = 4096,
        intermediate_size = 12_288, num_hidden_layers = 32, num_attention_heads = 16,
        num_key_value_heads = 4, hidden_act = "silu", max_position_embeddings = 32_768,
        initializer_range = 0.02, rms_norm_eps = 1e-6, rope_parameters = nothing,
        rope_theta = nothing, rope_scaling = nothing, partial_rotary_factor = nothing,
        attention_bias = false, attention_dropout = 0.0, head_dim = 256,
        linear_conv_kernel_dim = 4, linear_key_head_dim = 128, linear_value_head_dim = 128,
        linear_num_key_heads = 16, linear_num_value_heads = 32, layer_types = nothing,
        full_attention_interval = 4, output_gate_type = nothing)
    function mlp(dense, act)
        return LlamaMLP(dense(hidden_size => intermediate_size),
            dense(hidden_size => intermediate_size),
            dense(intermediate_size => hidden_size), act)
    end
    return qwen3_5_text_like(mlp; vocab_size, hidden_size, num_hidden_layers,
        num_attention_heads, num_key_value_heads, hidden_act, initializer_range,
        rms_norm_eps, rope_parameters, rope_theta, rope_scaling, partial_rotary_factor,
        attention_bias, attention_dropout, head_dim, linear_conv_kernel_dim,
        linear_key_head_dim, linear_value_head_dim, linear_num_key_heads,
        linear_num_value_heads, layer_types, full_attention_interval, output_gate_type)
end

# A `Qwen3_5TextModel` whose layers have the MLP `mlp(dense, act)`, where
# `dense(in => out, bias = false)` is a Linear layer initialised like transformers' and `act`
# the activation of `hidden_act`.
function qwen3_5_text_like(mlp; vocab_size, hidden_size, num_hidden_layers,
        num_attention_heads, num_key_value_heads, hidden_act, initializer_range,
        rms_norm_eps, rope_parameters, rope_theta, rope_scaling, partial_rotary_factor,
        attention_bias, attention_dropout, head_dim, linear_conv_kernel_dim,
        linear_key_head_dim, linear_value_head_dim, linear_num_key_heads,
        linear_num_value_heads, layer_types, full_attention_interval,
        output_gate_type = nothing)
    types = qwen3_5_layer_types(; num_hidden_layers, layer_types, full_attention_interval)
    check_output_gate_type(output_gate_type)
    head_dim, num_key_value_heads = attention_heads(; hidden_size, num_attention_heads,
        num_key_value_heads, head_dim)
    linear_num_value_heads % linear_num_key_heads == 0 ||
        error("`linear_num_value_heads` ($linear_num_value_heads) must be a multiple of `linear_num_key_heads` ($linear_num_key_heads)")
    rotary_emb = qwen3_5_rotary_embedding(head_dim; rope_parameters, rope_theta,
        rope_scaling, partial_rotary_factor)
    act = act_fn(hidden_act)
    init = normal_init(initializer_range)
    dense(in_out, bias = false) = init_layer(Dense, in_out; bias, init)
    norm(dim) = Gemma3RMSNorm(dim; eps = rms_norm_eps)  # Qwen3_5RMSNorm
    function attention()
        return Qwen3_5Attention(head_dim,
            dense(hidden_size => 2 * num_attention_heads * head_dim, attention_bias),
            dense(hidden_size => num_key_value_heads * head_dim, attention_bias),
            dense(hidden_size => num_key_value_heads * head_dim, attention_bias),
            dense(num_attention_heads * head_dim => hidden_size, attention_bias),
            norm(head_dim), norm(head_dim), dropout_or_identity(attention_dropout))
    end
    function linear_attention()
        key_dim = linear_key_head_dim * linear_num_key_heads
        value_dim = linear_value_head_dim * linear_num_value_heads
        conv_dim = 2 * key_dim + value_dim
        kernel = linear_conv_kernel_dim
        conv1d = init_layer(Conv, (kernel,), conv_dim => conv_dim; groups = conv_dim,
            pad = (kernel - 1, 0), bias = false, init)
        A_log = init_array(linear_num_value_heads; norm = true) do n
            A = 0.01f0 .+ (16 - 0.01f0) .* rand(Float32, n)
            return log.(A)
        end
        return Qwen3_5GatedDeltaNet(linear_num_key_heads, linear_num_value_heads,
            linear_key_head_dim, linear_value_head_dim, conv1d, act,
            init_array(Flux.ones32, linear_num_value_heads), A_log,
            Qwen3_5RMSNormGated(linear_value_head_dim; eps = rms_norm_eps),
            dense(value_dim => hidden_size), dense(hidden_size => conv_dim),
            dense(hidden_size => value_dim), dense(hidden_size => linear_num_value_heads),
            dense(hidden_size => linear_num_value_heads))
    end
    function decoder_layer(layer_type)
        linear = layer_type == "linear_attention"
        return Qwen3_5DecoderLayer(linear ? linear_attention() : nothing,
            linear ? nothing : attention(), mlp(dense, act), norm(hidden_size),
            norm(hidden_size))
    end
    return Qwen3_5TextModel(init_layer(Embedding, vocab_size => hidden_size; init),
        [decoder_layer(t) for t in types], norm(hidden_size), rotary_emb)
end

"""
    qwen3_5_for_causal_lm(; vocab_size = 248320, hidden_size = 4096, num_hidden_layers = 32, kwargs...)

Port of transformers' `Qwen3_5ForCausalLM`, the text model of Qwen3.5: the decoder of
[`qwen3_5_text_model`](@ref Metalhead.Transformers.qwen3_5_text_model), with its keywords,
and the output projection `lm_head`, tied to the token embeddings with
`tie_word_embeddings`. It takes and returns the arrays of
[`llama_for_causal_lm`](@ref Metalhead.Transformers.llama_for_causal_lm), and the keyword
`position_ids` of [`qwen3_5_decode`](@ref Metalhead.Transformers.qwen3_5_decode).
The multi-token prediction weights (`mtp.*`) of the checkpoints are not loaded, as in
transformers.
"""
function qwen3_5_for_causal_lm(; vocab_size = 248_320, hidden_size = 4096,
        intermediate_size = 12_288, num_hidden_layers = 32, num_attention_heads = 16,
        num_key_value_heads = 4, hidden_act = "silu", max_position_embeddings = 32_768,
        initializer_range = 0.02, rms_norm_eps = 1e-6, tie_word_embeddings = false,
        rope_parameters = nothing, rope_theta = nothing, rope_scaling = nothing,
        partial_rotary_factor = nothing, attention_bias = false, attention_dropout = 0.0,
        head_dim = 256, linear_conv_kernel_dim = 4, linear_key_head_dim = 128,
        linear_value_head_dim = 128, linear_num_key_heads = 16, linear_num_value_heads = 32,
        layer_types = nothing, full_attention_interval = 4, output_gate_type = nothing)
    model = qwen3_5_text_model(; vocab_size, hidden_size, intermediate_size,
        num_hidden_layers, num_attention_heads, num_key_value_heads, hidden_act,
        max_position_embeddings, initializer_range, rms_norm_eps, rope_parameters,
        rope_theta, rope_scaling, partial_rotary_factor, attention_bias, attention_dropout,
        head_dim, linear_conv_kernel_dim, linear_key_head_dim, linear_value_head_dim,
        linear_num_key_heads, linear_num_value_heads, layer_types, full_attention_interval,
        output_gate_type)
    return qwen3_5_causal_lm(model; tie_word_embeddings, initializer_range)
end

# The causal LM of the text model `model`, with its output projection `lm_head`
function qwen3_5_causal_lm(model; tie_word_embeddings, initializer_range)
    weight = model.embed_tokens.weight
    lm_head = tie_word_embeddings ? TiedLMHead(weight) :
              init_layer(Dense, size(weight, 1) => size(weight, 2); bias = false,
        init = normal_init(initializer_range))
    return Qwen3_5ForCausalLM(model, lm_head, GenerationConfig())
end

# `layer_types`, computed as `Qwen3_5TextConfig` does when the config has none: every
# `full_attention_interval`-th layer has full attention, the others linear attention.
function qwen3_5_layer_types(; num_hidden_layers, layer_types, full_attention_interval)
    types = something(layer_types,
        [(i + 1) % full_attention_interval == 0 ? "full_attention" : "linear_attention"
         for i in 0:(num_hidden_layers - 1)])
    length(types) == num_hidden_layers ||
        error("`layer_types` has $(length(types)) entries, `num_hidden_layers` is $num_hidden_layers")
    supported = ("linear_attention", "full_attention")
    for t in types
        t in supported ||
            error("`layer_types` entry $(repr(t)) is not supported; supported: $supported")
    end
    return types
end

# `output_gate_type`, which `Qwen3_5TextConfig` doesn't declare and transformers doesn't
# read: its `Qwen3_5RMSNormGated` always gates with SiLU. Qwen3.8 sets "swish", the same.
# transformers' Qwen4-Exp reads the key as the activation of the same gate, so that a
# checkpoint with another value would be computed with the wrong one.
function check_output_gate_type(output_gate_type)
    supported = (nothing, "silu", "swish")
    output_gate_type in supported ||
        error("`output_gate_type = $(repr(output_gate_type))` is not supported by the Metalhead port of Qwen3.5, whose linear attention, like transformers', gates its output with SiLU; supported: $supported")
    return nothing
end

# The rotary embedding of `rope_parameters` (or `rope_scaling`), whose `rope_theta` and
# `partial_rotary_factor` default to the keywords and then to 10000 and 0.25, as in
# `Qwen3_5TextConfig.convert_rope_params_to_dict`. transformers ignores `mrope_interleaved`:
# the sections are always interleaved.
function qwen3_5_rotary_embedding(head_dim; rope_parameters, rope_theta, rope_scaling,
        partial_rotary_factor)
    params = string_keys(something(rope_scaling, rope_parameters, (;)))
    rope_type = get(params, "rope_type", get(params, "type", "default"))
    rope_type == "default" ||
        error("`rope_type = $(repr(rope_type))` is not supported by the Metalhead port of Qwen3_5ForCausalLM; supported: \"default\"")
    theta = Float64(get(params, "rope_theta", something(rope_theta, 10_000.0)))
    factor = get(params, "partial_rotary_factor", something(partial_rotary_factor, 0.25))
    rotary_dim = trunc(Int, head_dim * factor)
    rotary_dim > 0 && iseven(rotary_dim) ||
        error("`head_dim * partial_rotary_factor` ($rotary_dim) must be even and positive")
    section = Tuple(Int.(collect(get(params, "mrope_section", (11, 11, 10)))))
    length(section) == 3 ||
        error("`mrope_section` must have 3 entries (temporal, height, width), got $section")
    return Qwen3_5TextRotaryEmbedding(rotary_dim, theta, section)
end

register!(ArchSpec(TRANSFORMERS, "Qwen3_5ForCausalLM", qwen3_5_for_causal_lm;
    family = "qwen", ignore = [r"^mtp\."]))

# The vision-language model: the vision encoder of qwen3_5_vision.jl, whose merged tokens
# replace the image tokens of the text, and the text model.

@concrete struct Qwen3_5Model
    visual
    language_model
    image_token_id
end
Flux.@layer Qwen3_5Model

# The input embeddings of the decoder and their (3, seq_len, batch) positions: the
# embeddings of the tokens, with the images' merged tokens in place of their image tokens.
function multimodal_inputs(m::Qwen3_5Model, input_ids, pixel_values, image_grid_thw,
        attention_mask)
    x = m.language_model.embed_tokens(input_ids)
    pixel_values === nothing && return x, nothing
    image_grid_thw === nothing && error("`pixel_values` need their `image_grid_thw`")
    features = m.visual(pixel_values, image_grid_thw).pooler_output
    image_index = m.image_token_id + 1
    x = merge_image_features(x, input_ids, features, image_index)
    positions = rope_index(input_ids, image_grid_thw, image_index,
        m.visual.spatial_merge_size, attention_mask)
    return x, positions
end

"""
    (model::Qwen3_5Model)(input_ids; pixel_values = nothing, image_grid_thw = nothing,
                          attention_mask = nothing, cache = nothing)

The hidden states after the final norm of the vision-language model of Qwen3.5. The token
indices `input_ids` (seq_len, batch_size), or a vector, hold one run of image tokens for
each image of `pixel_values` and `image_grid_thw` (see
[`qwen3_5_for_conditional_generation`](@ref
Metalhead.Transformers.qwen3_5_for_conditional_generation)).
With a [`KVCache`](@ref Metalhead.Transformers.KVCache), it returns
`(hidden_states, cache)`. Supply images at the prefill of an empty cache.
"""
function (m::Qwen3_5Model)(input_ids::AbstractMatrix{<:Integer}; pixel_values = nothing,
        image_grid_thw = nothing, attention_mask = nothing, cache = nothing)
    if cache !== nothing
        pixel_values === nothing && return m.language_model(input_ids; attention_mask, cache)
        all(iszero, cache.lengths) ||
            throw(ArgumentError("pass images only at the prefill of an empty Qwen3.5 cache"))
        start, stop, kv_lengths = cache_step_lengths(cache, input_ids, attention_mask)
        x, positions = multimodal_inputs(m, input_ids, pixel_values, image_grid_thw,
            attention_mask)
        return cached_qwen3_5_decode(m.language_model, x, cache, start, stop, kv_lengths;
            position_ids = positions)
    end
    x, positions = multimodal_inputs(m, input_ids, pixel_values, image_grid_thw,
        attention_mask)
    return qwen3_5_decode(m.language_model, x, positions; attention_mask)
end

function (m::Qwen3_5Model)(input_ids::AbstractVector{<:Integer}; attention_mask = nothing,
        kwargs...)
    mask = attention_mask === nothing ? nothing : reshape(attention_mask, :, 1)
    return one_output(m(reshape(input_ids, :, 1); attention_mask = mask, kwargs...))
end

# The 0-based (3, seq_len, batch) positions of the multimodal rotary embedding, transformers'
# `get_rope_index` for images. Text tokens count up on the three rows. The tokens of an
# image, its `(t, h ÷ merge, w ÷ merge)` grid of merged patches, take the positions of their
# grid from the current position, which then advances by the larger of the two sides.
# Padding (`attention_mask`, on the right) keeps the position 0.
function rope_index(input_ids, image_grid_thw, image_index, merge, attention_mask)
    ids = Array(input_ids)
    grids = Array(image_grid_thw)
    lengths = something(kv_lengths_of(attention_mask, input_ids), fill(size(ids, 1),
        size(ids, 2)))
    positions = zeros(Int, 3, size(ids)...)
    image = 0
    for b in axes(ids, 2)
        pos, l = 0, 1
        while l <= lengths[b]
            if ids[l, b] != image_index
                positions[:, l, b] .= pos
                pos, l = pos + 1, l + 1
                continue
            end
            image += 1
            image <= size(grids, 2) ||
                error("the token indices hold more images than `image_grid_thw` ($(size(grids, 2)))")
            t, h, w = grids[1, image], grids[2, image] ÷ merge, grids[3, image] ÷ merge
            stop = l + t * h * w - 1
            stop <= lengths[b] && all(==(image_index), view(ids, l:stop, b)) ||
                error("image $image needs $(t * h * w) image tokens from position $l of sequence $b")
            grid = Iterators.product(0:(w - 1), 0:(h - 1), 0:(t - 1))  # width fastest
            for (k, (wi, hi, ti)) in zip(l:stop, grid)
                positions[:, k, b] .= (pos + ti, pos + hi, pos + wi)
            end
            pos, l = pos + max(h, w), stop + 1
        end
    end
    image == size(grids, 2) ||
        error("`image_grid_thw` has $(size(grids, 2)) images, the token indices $image")
    return positions
end
ChainRulesCore.@non_differentiable rope_index(::Any...)

# The embeddings `x` (hidden, seq_len, batch) with the image features (hidden, n) in place
# of the image tokens, in order, as torch's `masked_scatter`: one gather.
function merge_image_features(x, input_ids, features, image_index)
    d, n, b = size(x)
    index = ChainRulesCore.ignore_derivatives() do
        is_image = vec(Array(input_ids) .== image_index)
        count(is_image) == size(features, 2) ||
            error("the token indices hold $(count(is_image)) image tokens, the images give $(size(features, 2))")
        index = collect(1:(n * b))
        index[is_image] .= n * b .+ (1:size(features, 2))
        return index
    end
    vectors = hcat(reshape(x, d, :), convert_like(x, features))
    return reshape(NNlib.gather(vectors, index), d, n, b)
end

@concrete struct Qwen3_5ForConditionalGeneration <: CausalLM
    model
    lm_head
    generation_config
end
Flux.@layer Qwen3_5ForConditionalGeneration

cacheable(::Qwen3_5ForConditionalGeneration) = true
cacheable(::Qwen3_5ForConditionalGeneration, ::NamedTuple) = true

function forward_features(m::Qwen3_5ForConditionalGeneration,
        input_ids::AbstractArray{<:Integer}; kwargs...)
    return m.model(input_ids; kwargs...)
end

decoder(m::Qwen3_5ForConditionalGeneration) = m.model.language_model, "model.language_model"

"""
    (model::Qwen3_5ForConditionalGeneration)(inputs::NamedTuple; cache = nothing)
    (model::Qwen3_5Model)(inputs::NamedTuple; cache = nothing)

The model on the output of a [`Qwen3VLProcessor`](@ref
Metalhead.Transformers.Qwen3VLProcessor): its `input_ids` and `attention_mask`, and
`pixel_values` and `image_grid_thw` if it has images; other keys (`mm_token_type_ids`) are
ignored. The `input_ids` of one text, a vector, give the logits (or hidden states) of size
`(vocab_size, seq_len)`, so that `logits[:, end]` are those of the next token. A batch is
padded on the right, as the processor pads it, and each text gets the outputs it gets
alone, at the positions of its tokens.
`model(inputs; cache)` returns the logits (or hidden states) and the updated cache.
Pass the processor output at prefill, then the new token indices at each step.
"""
function (m::Qwen3_5ForConditionalGeneration)(inputs::NamedTuple; cache = nothing)
    input_ids, kwargs = token_inputs(m, inputs)
    return m(input_ids; kwargs..., cache)
end
function (m::Qwen3_5Model)(inputs::NamedTuple; cache = nothing)
    input_ids, kwargs = token_inputs(m, inputs)
    return m(input_ids; kwargs..., cache)
end

input_keys(::Qwen3_5Model) = (:attention_mask, :pixel_values, :image_grid_thw)
function input_hint(::Qwen3_5Model)
    return "pass `text` to the processor, with an image placeholder for each image"
end
input_keys(m::Qwen3_5ForConditionalGeneration) = input_keys(m.model)
input_hint(m::Qwen3_5ForConditionalGeneration) = input_hint(m.model)

function forward_head(m::Qwen3_5ForConditionalGeneration, x; pre_logits::Bool = false)
    return pre_logits ? x : m.lm_head(x)
end

function forward_intermediates(m::Qwen3_5ForConditionalGeneration,
        input_ids::AbstractMatrix{<:Integer}; indices = nothing, norm::Bool = false,
        stop_early::Bool = false, intermediates_only::Bool = false, pixel_values = nothing,
        image_grid_thw = nothing, attention_mask = nothing)
    x, positions = multimodal_inputs(m.model, input_ids, pixel_values, image_grid_thw,
        attention_mask)
    return decoder_intermediates(m.model.language_model, x, positions, attention_mask;
        indices, norm, stop_early, intermediates_only)
end

# The entries of the NamedTuple `config` (a sub-config of config.json) that `build`
# declares as keyword arguments.
function config_args(build, config)
    declared = Set(k for m in methods(build) for k in Base.kwarg_decl(m))
    return (; (k => v for (k, v) in pairs(something(config, (;))) if k in declared)...)
end

"""
    qwen3_5_for_conditional_generation(; text_config, vision_config, image_token_id = 248056,
                                       tie_word_embeddings = false)

Port of transformers' `Qwen3_5ForConditionalGeneration`, the vision-language model of the
Qwen3.5 checkpoints, built from its `Qwen3_5Config`: the vision encoder
[`qwen3_5_vision_model`](@ref Metalhead.Transformers.qwen3_5_vision_model) of
`vision_config`, the decoder [`qwen3_5_text_model`](@ref
Metalhead.Transformers.qwen3_5_text_model) of `text_config` (both NamedTuples of their
config's fields; other keys are ignored) and the output projection `lm_head`, tied to the
token embeddings with `tie_word_embeddings`. Videos and the multi-token prediction weights
(`mtp.*`) of the checkpoints are not supported.

The model maps token indices of size `(seq_len, batch_size)`, or a vector, to logits of
size `(vocab_size, seq_len, batch_size)`, as [`llama_for_causal_lm`](@ref
Metalhead.Transformers.llama_for_causal_lm) does, and takes the keyword arguments
`attention_mask` and, for images, `pixel_values` and `image_grid_thw`, as made by the
image processor of a checkpoint ([`Qwen2VLImageProcessor`](@ref
Metalhead.Transformers.Qwen2VLImageProcessor)). The token indices then hold, for each image
in order, a run of `prod(image_grid_thw[:, i]) ÷ 4` image tokens (`image_token_id + 1`,
`<|image_pad|>`), between the tokens of `<|vision_start|>` and `<|vision_end|>`, as the chat
template of the checkpoints writes them. The merged tokens of the image replace the image
tokens, and the multimodal rotary embedding gives them the positions of their grid. The
processor of a checkpoint, a [`Qwen3VLProcessor`](@ref
Metalhead.Transformers.Qwen3VLProcessor), makes all of these from images and a prompt with a
placeholder for each image, and the model takes its output as it is:
`model(proc(; images, text))`.
"""
function qwen3_5_for_conditional_generation(; text_config = (;), vision_config = (;),
        image_token_id = 248_056, tie_word_embeddings = false)
    return qwen3_5_vision_language(qwen3_5_text_model; text_config, vision_config,
        image_token_id, tie_word_embeddings)
end

# The vision-language model of the text model of `text_config`, built by `text_model`.
function qwen3_5_vision_language(text_model; text_config, vision_config, image_token_id,
        tie_word_embeddings)
    language_model = text_model(; config_args(text_model, text_config)...)
    visual = qwen3_5_vision_model(; config_args(qwen3_5_vision_model, vision_config)...)
    weight = language_model.embed_tokens.weight
    lm_head = tie_word_embeddings ? TiedLMHead(weight) :
              init_layer(Dense, size(weight, 1) => size(weight, 2); bias = false,
        init = normal_init(get(something(text_config, (;)), :initializer_range, 0.02)))
    return Qwen3_5ForConditionalGeneration(
        Qwen3_5Model(visual, language_model, image_token_id), lm_head, GenerationConfig())
end

# The ids of the video and vision tokens, which the model never reads (it has no video, and
# takes the image tokens by `image_token_id`), and `language_model_only` of Qwen3.8, which
# transformers 5.22 doesn't read either
const QWEN3_5_VISION_IGNORE_CONFIG = ["video_token_id", "vision_start_token_id",
    "vision_end_token_id"]

register!(ArchSpec(TRANSFORMERS, "Qwen3_5ForConditionalGeneration",
    qwen3_5_for_conditional_generation;
    family = "qwen", ignore = [r"^mtp\."],
    ignore_config = [QWEN3_5_VISION_IGNORE_CONFIG; "language_model_only"],
    references = ["Qwen/Qwen3.5-0.8B" => "2fc06364715b967f1860aea9cf38778875588b17",
        "Qwen/Qwen3.8-27B" => "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"]))
