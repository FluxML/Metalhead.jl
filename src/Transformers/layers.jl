# Building blocks shared by the decoder-only language models of transformers
# (transformers 5.20, Apache-2.0, The Hugging Face Team).

# transformers' `_init_weights` of nn.Linear and nn.Embedding
function normal_init(std)
    return (dims...) -> init_array((ds...) -> Float32(std) .* randn(Float32, ds...), dims...)
end

const ACT2FN = Dict("silu" => swish, "gelu_pytorch_tanh" => gelu_tanh)

function act_fn(name; key = "hidden_act", table = ACT2FN)
    haskey(table, name) ||
        error("`$key = $(repr(name))` is not supported; supported: $(sort!(collect(keys(table))))")
    return table[name]
end

"""
    RMSNorm(dim; eps)

transformers' `LlamaRMSNorm`, which other models copy under their own names: `weight` times
the features divided by their root mean square, computed in at least `Float32`. Under
`f16`/`bf16` its `weight` stays `Float32`, and the output has the eltype of the input.
"""
@concrete struct RMSNorm
    weight
    variance_epsilon
end
Flux.@layer RMSNorm
Flux.f16(m::RMSNorm, cx) = f32(m, cx)
Flux.bf16(m::RMSNorm, cx) = f32(m, cx)

function RMSNorm(dim::Integer; eps)
    return RMSNorm(init_array(Flux.ones32, dim; norm = true), Float64(eps))
end

(m::RMSNorm)(x) = NNlib.rmsnorm(m.weight, x; eps = m.variance_epsilon)

"""
    RotaryEmbedding(head_dim, rope_parameters)

transformers' rotary embedding, with the `rope_parameters` of `rope_parameters_of`: the
default one, or `rope_type = "linear"` or `"llama3"` (Llama 3.1 and later), which scale its
frequencies. Its `inv_freq` buffer is not persistent, so it has no `state_dict` entry. The
tables are computed on the input's device.
"""
@concrete struct RotaryEmbedding
    head_dim
    rope_parameters
end
Flux.@layer RotaryEmbedding

# Llama-2-era checkpoints store the `inv_freq` of the rotary embedding of each attention
# layer, which transformers drops on loading and Metalhead computes.
const ROTARY_INV_FREQ_IGNORE = [r"rotary_emb\.inv_freq$"]

# The settings of the load-balancing loss of a mixture of experts, which only training reads
const ROUTER_LOSS_IGNORE_CONFIG = ["output_router_logits", "router_aux_loss_coef"]

# transformers' `inv_freq`, in Float64. "linear" divides the default frequencies by
# `factor`. "llama3" divides by `factor` those whose wavelength is above
# `original_max_position_embeddings / low_freq_factor`, keeps those below
# `original_max_position_embeddings / high_freq_factor` and interpolates in between, as
# `_compute_llama3_parameters` does.
function inv_freq(p, head_dim, x)
    freqs = similar(x, Float64, head_dim ÷ 2)
    freqs .= Float64(p.rope_theta) .^ (.-(0:2:(head_dim - 2)) ./ head_dim)
    p.rope_type == "linear" && return freqs ./ p.factor
    p.rope_type == "llama3" || return freqs
    old_context_len = p.original_max_position_embeddings
    factor, low, high = p.factor, p.low_freq_factor, p.high_freq_factor
    wavelen = 2π ./ freqs
    smooth = (old_context_len ./ wavelen .- low) ./ (high - low)
    return @. ifelse(wavelen < old_context_len / high, freqs,
        ifelse(wavelen > old_context_len / low, freqs / factor,
            (1 - smooth) * freqs / factor + smooth * freqs))
end

# The tables of `NNlib.apply_rotary_embedding` for the positions 0:n-1, transformers'
# `position_embeddings`, computed in Float64 (transformers computes them in Float32) and
# returned in the element type and on the device of `x`. Its default pairing of the features
# k and k + head_dim ÷ 2 is transformers' `rotate_half`.
function rotary_tables(m::RotaryEmbedding, x, n)
    return ChainRulesCore.ignore_derivatives() do
        angles = inv_freq(m.rope_parameters, m.head_dim, x) .* (0:(n - 1))'
        T = eltype(x)
        return T.(cos.(angles)), T.(sin.(angles))
    end
end

# A model without positional embeddings (NoPE)
rotary_tables(::Nothing, x, n) = nothing

# The `window` of `NNlib.scaled_dot_product_attention` with `is_causal`: the query `i`
# attends to the keys `i - sliding_window < j ≤ i`, as in transformers'
# `sliding_window_overlay`. `nothing` where the window holds the whole sequence, which
# leaves cuDNN's fused kernel available.
attention_window(n, sliding_window) =
    sliding_window === nothing || sliding_window >= n ? nothing : sliding_window

# The `q_lengths` of `NNlib.scaled_dot_product_attention` for `n` queries over the first
# `kv_lengths` keys of each sequence of a batch padded on the right, or `nothing` if no
# query needs them. A query with no key to attend to has NaNs in NNlib and zeros in
# PyTorch's attention, which `q_lengths` gives it too: every query of a sequence of all
# padding, and with a sliding window those past `kv_lengths + sliding_window - 1`.
function query_lengths(kv_lengths, n, sliding_window = nothing)
    kv_lengths === nothing && return nothing
    windowed = sliding_window !== nothing && sliding_window < n
    # Keep the query lengths in a trace, where the presence of empty columns is dynamic.
    !windowed && kv_lengths isa Array && !any(iszero, kv_lengths) && return nothing
    lengths = windowed ? min.(kv_lengths .+ (sliding_window - 1), n) : n
    return ifelse.(iszero.(kv_lengths), 0, lengths)
end
ChainRulesCore.@non_differentiable query_lengths(::Any...)

# Copy constants and masks in bulk. CUDA needs dense sources for bit arrays, while
# casting the elements on the host can create a large array of traced scalars.
to_device_of(x, a, T = eltype(x)) =
    copyto!(similar(x, T, size(a)), a isa BitArray ? Array(a) : a)
ChainRulesCore.@non_differentiable to_device_of(::Any...)
device_indices(x, index) = to_device_of(x, index, Int)
ChainRulesCore.@non_differentiable device_indices(::Any...)

# A trace has a device type but no concrete device to query.
function device_positions(x, ids)
    if Flux.get_device_type(x) <: Flux.ReactantDevice ||
       Flux.get_device(x) != Flux.get_device(ids)
        return to_device_of(x, ids, eltype(ids))
    end
    return ids
end

# NNlib can check host indices before transferring them to the GPU. Traced inputs
# have no host values, so compute their indices with array operations on the device.
host_or_traced(x) = Flux.get_device_type(x) <: Flux.ReactantDevice ? x : convert(Array, x)

# First true position in each column, defaulting to one for an empty selection.
function first_positions(mask)
    n = size(mask, 1)
    positions = minimum(ifelse.(mask, 1:n, n + 1); dims = 1)
    return ifelse.(positions .> n, 1, positions)
end

# The number of tokens of each sequence of a batch padded on the right, from a tokenizer's
# `attention_mask` of size `(seq_len, batch_size)`: the `kv_lengths` of
# `NNlib.scaled_dot_product_attention`, which masks the same keys as transformers.
function kv_lengths_of(attention_mask, input_ids)
    attention_mask === nothing && return nothing
    size(attention_mask) == size(input_ids) ||
        error("`attention_mask` has size $(size(attention_mask)), the token indices $(size(input_ids))")
    mask = attention_mask .!= 0
    # A compiled call has TracedRNumber{Bool} elements and cannot branch on their
    # values. Validate every concrete mask, including eager Reactant arrays.
    eltype(mask) === Bool || return vec(sum(mask; dims = 1))
    mask = Array(mask)
    lengths = vec(sum(mask; dims = 1))
    all(I -> mask[I] == (I[1] <= lengths[I[2]]), CartesianIndices(mask)) ||
        error("`attention_mask` must pad on the right: ones, then zeros, in each column")
    return lengths
end
ChainRulesCore.@non_differentiable kv_lengths_of(::Any...)

# The cache of one layer for a call of a model with a `KVCache` (kvcache.jl): its buffers
# of keys and values, the number of tokens `start` cached before the call and `stop` valid
# after it in each sequence, and the rotary `offset` of the new tokens, an
# integer when all starts are known to be the same, else an array on the device.
struct LayerCache{A, O, L}
    keys::A
    values::A
    start::L
    stop::L
    offset::O
end

isuniform(c::LayerCache) = c.offset isa Integer
isprefill(c::LayerCache) = isuniform(c) && iszero(c.offset)

rotary_offset(::Nothing) = 0
rotary_offset(c::LayerCache) = c.offset

# Write the new keys and values (head_dim, kv_heads, n, batch_size) after the cached ones:
# one slice of the buffers if the sequences have the same length, else one slice for each.
function store!(c::LayerCache, k, v)
    n = size(k, 3)
    if isuniform(c)
        rows = (c.offset + 1):(c.offset + n)
        copyto!(view(c.keys, :, :, rows, :), k)
        copyto!(view(c.values, :, :, rows, :), v)
    else
        for (b, s) in enumerate(c.start)
            rows = (s + 1):(s + n)
            copyto!(view(c.keys, :, :, rows, b), view(k, :, :, :, b))
            copyto!(view(c.values, :, :, rows, b), view(v, :, :, :, b))
        end
    end
    return nothing
end

# Causal self-attention, with the keys of the padding of a batch masked by `kv_lengths`.
# With a `LayerCache`, the new keys and values are stored and the queries, which follow
# the cached tokens of their sequence, attend to the buffers: `q_offset` and `kv_lengths`
# are what `is_causal = :bottom_right` sets, and NNlib (since 0.9.56) drops a causal mask
# that excludes no key, as for a step of one token. The first call of an empty cache is the
# call without one: it attends to the new keys, not to the whole buffer.
function attend(q, k, v, kv_lengths, ::Nothing; window = nothing, kwargs...)
    window = attention_window(size(k, 3), window)
    return NNlib.scaled_dot_product_attention(q, k, v; is_causal = true, window, kv_lengths,
        q_lengths = query_lengths(kv_lengths, size(q, 3), window), kwargs...)
end

function attend(q, k, v, kv_lengths, cache::LayerCache; kwargs...)
    store!(cache, k, v)
    isprefill(cache) && return attend(q, k, v, kv_lengths, nothing; kwargs...)
    if size(q, 3) == 1 && Flux.get_device_type(q) <: Flux.ReactantDevice
        return NNlib.scaled_dot_product_attention(q, cache.keys, cache.values;
            kv_lengths = cache.stop, kwargs...)
    end
    return NNlib.scaled_dot_product_attention(q, cache.keys, cache.values;
        is_causal = true, q_offset = cache.start, kv_lengths = cache.stop, kwargs...)
end

# transformers' `rope_parameters`, from it or from the older `rope_theta` and `rope_scaling`
# keys of config.json, as in `RotaryEmbeddingConfigMixin.convert_rope_params_to_dict`.
function rope_parameters_of(name; rope_theta, rope_scaling, rope_parameters,
        max_position_embeddings)
    return rope_type_parameters(name, something(rope_scaling, rope_parameters, (;));
        rope_theta = something(rope_theta, 10_000.0), max_position_embeddings)
end

# The parameters of a rotary embedding as a NamedTuple, from a dictionary or NamedTuple of
# transformers' `rope_parameters`: its `rope_type`, its `rope_theta` (the keyword where it
# has none) and the parameters of its scaling. `original_max_position_embeddings` defaults
# to `max_position_embeddings`, as in `standardize_rope_params`.
function rope_type_parameters(name, params; rope_theta, max_position_embeddings)
    params = (; (Symbol(k) => v for (k, v) in pairs(params))...)
    rope_type = get(params, :rope_type, get(params, :type, "default"))
    theta = Float64(get(params, :rope_theta, rope_theta))
    rope_type == "default" && return (; rope_type, rope_theta = theta)
    rope_type in ("linear", "llama3") ||
        error("`rope_type = $(repr(rope_type))` is not supported by the Metalhead port of $name; supported: \"default\", \"linear\" and \"llama3\"")
    get(params, :partial_rotary_factor, 1) == 1 ||
        error("`partial_rotary_factor` is not supported by the Metalhead port of $name")
    factor = Float64(params.factor)
    rope_type == "linear" && return (; rope_type, rope_theta = theta, factor)
    return (; rope_type, rope_theta = theta, factor,
        low_freq_factor = Float64(params.low_freq_factor),
        high_freq_factor = Float64(params.high_freq_factor),
        original_max_position_embeddings = get(params, :original_max_position_embeddings,
            max_position_embeddings))
end

# transformers' `head_dim` and `num_key_value_heads` of an attention layer, from their
# config values, which may be `nothing`.
function attention_heads(; hidden_size, num_attention_heads, num_key_value_heads, head_dim)
    if head_dim === nothing
        hidden_size % num_attention_heads == 0 ||
            error("`hidden_size` ($hidden_size) must be divisible by `num_attention_heads` ($num_attention_heads)")
        head_dim = hidden_size ÷ num_attention_heads
    end
    num_key_value_heads = something(num_key_value_heads, num_attention_heads)
    num_attention_heads % num_key_value_heads == 0 ||
        error("`num_attention_heads` ($num_attention_heads) must be divisible by `num_key_value_heads` ($num_key_value_heads)")
    return head_dim, num_key_value_heads
end

# transformers' `layer_types` of a model with optional sliding-window attention (Qwen2, Qwen3),
# computed as its config's `__post_init__` does when the config has none. Only full attention
# is supported.
function check_full_attention(name; num_hidden_layers, use_sliding_window, sliding_window,
        max_window_layers, layer_types)
    window = use_sliding_window ? sliding_window : nothing
    types = something(layer_types,
        [window !== nothing && i >= max_window_layers ? "sliding_attention" :
         "full_attention"
         for i in 0:(num_hidden_layers - 1)])
    all(==("full_attention"), types) ||
        error("`layer_types = $(repr(Tuple(types)))` is not supported by the Metalhead port of $name: only full attention is")
    return nothing
end

# `act(gate) .* up`, for the halves `gate` and `up` of the first dimension of `h`, as
# `act(gate) * up` with `gate, up = h.chunk(2, dim=-1)`. SiLU is NNlib's `swiglu`.
function gated(act, h)
    m = size(h, 1) ÷ 2
    halves = reshape(h, m, 2, :)
    y = act.(view(halves, :, 1, :)) .* view(halves, :, 2, :)
    return reshape(y, m, size(h)[2:end]...)
end
gated(::typeof(swish), h) = NNlib.swiglu(h)

# The grouping by expert of the (k, n) experts `index` of n tokens, copied to the CPU: the
# token of each of the k * n entries in the order of their experts (stable), the rank in
# that order of each entry, and `ends`, the cumulative numbers of entries per expert.
function expert_groups(index, num_experts)
    k = size(index, 1)
    index = vec(Array(index))
    ends = zeros(Int, num_experts)
    for e in index
        1 <= e <= num_experts || error("expert $e is not in 1:$num_experts")
        ends[e] += 1
    end
    cumsum!(ends, ends)
    next = [0; ends[1:(end - 1)]]
    token = similar(index, Int)
    rank = similar(index, Int)
    for (i, e) in enumerate(index)
        rank[i] = next[e] += 1
        token[rank[i]] = (i - 1) ÷ k + 1
    end
    return token, rank, ends
end
ChainRulesCore.@non_differentiable expert_groups(::Any...)

"""
    moe_experts(gate_up, down, act, x, top_k_index, top_k_weights)

The experts of a sparse mixture of experts, as transformers' `MixtralExperts`: each token,
a column of `x` (hidden, n), goes through its experts `top_k_index` (k, n), whose outputs
`down * (act(gate) .* up)` are summed with the weights `top_k_weights` (k, n). The stacked
weights of the experts are torch's `gate_up_proj` (num_experts, 2 * intermediate, hidden)
and `down_proj` (num_experts, hidden, intermediate), so `gate_up` has size
(hidden, 2 * intermediate, num_experts) and `down` (intermediate, hidden, num_experts).

The k * n pairs of a token and an expert are sorted by expert, so that each projection is
one `NNlib.grouped_mul` over the groups of different sizes, without padding. Each token then
gathers back the outputs of its experts. Unlike a scatter, this needs no atomic additions,
which are nondeterministic, and slow in `BFloat16` on GPUs before sm_90.
"""
function moe_experts(gate_up, down, act, x, top_k_index, top_k_weights)
    k, n = size(top_k_index)
    token, rank, ends = expert_groups(top_k_index, size(gate_up, 3))
    # NNlib checks host indices before copying them to the GPU.
    xs = NNlib.gather(x, token)
    h = gated(act, grouped_mul(batched_transpose(gate_up), xs, ends))
    y = grouped_mul(batched_transpose(down), h, ends)
    ys = reshape(NNlib.gather(y, rank), :, k, n) .* reshape(top_k_weights, 1, k, n)
    return dropdims(sum(ys; dims = 2); dims = 2)
end

"""
    TiedLMHead(weight)

The output projection `lm_head` of a language model with `tie_word_embeddings`: `weight` is the
`(hidden, vocab)` matrix of the input `Embedding` itself, so the two stay tied. Its key
`lm_head.weight` is an alias, which a checkpoint may omit.
"""
@concrete struct TiedLMHead
    weight
end
Flux.@layer TiedLMHead

layer_params(l::TiedLMHead) = [("weight", l.weight, :plain)]

function (l::TiedLMHead)(x)
    y = transpose(l.weight) * reshape(x, size(x, 1), :)
    return reshape(y, :, size(x)[2:end]...)
end
