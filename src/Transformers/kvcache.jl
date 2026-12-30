# The cache of the causal language models. Full attention reads its keys and values
# through `LayerCache` and `attend` (layers.jl).

# The attention layers that take a `LayerCache`
const CachedAttention = Union{LlamaAttention, Qwen3Attention, GraniteAttention}

cacheable(::CausalLM) = false
cacheable(m::CausalLM, inputs::NamedTuple) = cacheable(m) && isempty(inputs)
function cacheable(m::Union{LlamaForCausalLM, GraniteForCausalLM})
    # `all` over layers containing traced arrays gives a traced Bool (Reactant.jl#4096).
    for layer in m.model.layers
        layer.self_attn isa CachedAttention || return false
    end
    return true
end

function check_cacheable(m::CausalLM)
    cacheable(m) ||
        error("a key-value cache is not supported yet for a $(nameof(typeof(m))). " *
              "Llama, Qwen2, Qwen3, Qwen3 MoE, Granite models with full attention, " *
              "Gemma 3 and Qwen3.5 support caching")
    return nothing
end

"""
    KVCache(model, batch_size, max_len)

The key-value cache of a causal language model for `batch_size` sequences of up to `max_len`
tokens each. With it, each step of a generation loop runs the model on the new tokens only,
rather than on the whole sequence so far. It holds the keys and values of the tokens seen
by each full-attention layer in buffers allocated at their full length, with the type and
on the device of the model's weights. Keys are stored rotated, and `lengths` holds the
number of tokens of each sequence on the host, or on the device for Reactant. Qwen3.5
also stores the recurrent state and the causal convolution tail of each linear-attention
layer.

Llama, Qwen2, Qwen3, Qwen3 MoE and the Granite models with full attention support caching.
Gemma 3 keeps a window of keys and values in each sliding-window layer, with rotary
positions continuing from the length of the sequence.
Qwen3.5 supports text and image prompts. Pass the processor output to
`model(inputs; cache)` during prefill. The cache keeps each sequence's rotary position
offset after encoding its images, and later calls take only the new token indices.

`model(input_ids; cache)` runs the model on the token indices `input_ids` of size
`(n, batch_size)`, which follow the tokens in the cache, stores their keys and values and
returns `(logits, cache)`, the cache being updated in place;
`forward_features(model, input_ids; cache)` returns `(features, cache)` the same way. A
vector of token indices is a batch of one. The rotary positions of the new tokens continue
those of their sequence.

- The first call, with an empty cache, is the **prefill** of the prompts: a batch of
  sequences of different lengths is padded on the right, and its `attention_mask` (see
  [`llama_for_causal_lm`](@ref Metalhead.Transformers.llama_for_causal_lm)) sets the
  `lengths`. The logits at the real token positions match the full forward pass up to
  rounding. The logits of the next token of a sequence are at its last token,
  `logits[:, lengths[b], b]`. [`last_tokens`](@ref Metalhead.Transformers.last_tokens)
  picks them.
- The next calls are **steps** of `n ≥ 1` new tokens (the same number for all the
  sequences, without `attention_mask`), written after the tokens of each sequence, whatever
  the lengths of the others. A step of a few tokens, such as the chunk of a long prompt,
  attends to the cache and, causally, to the tokens of the chunk. Their logits are those of
  the same tokens in a forward pass of the whole sequence, up to rounding.

The sequences of a batch of the same length write their keys with one copy; otherwise, each
sequence writes its own. `max_len` bounds the first call too, padding included. The cache is
for inference: gradients do not flow through it. `empty!(cache)` makes it ready for new
sequences.

On a Reactant device, pass the cache as an argument to the function you compile.
Each execution updates its buffers and lengths in place. The compiled function cannot
check the values of the lengths or mask. A call with a mask, which must pad on the right,
starts new sequences, as after `empty!(cache)`. Make sure each step fits within `max_len`:
the tokens past it are not stored, and the `lengths` above `max_len` tell which sequences
overflowed. [`generate`](@ref) handles this automatically.

# Examples

A greedy loop over a batch of two texts of different lengths (`tok` is a
[`TextProcessor`](@ref Metalhead.TextProcessor)):

```julia
using Metalhead.Transformers: KVCache, last_tokens

inputs = tok(["The capital of France is", "Hello"])           # padded on the right
cache = KVCache(model, size(inputs.input_ids, 2), 64)
logits, _ = model(inputs.input_ids; inputs.attention_mask, cache)    # prefill
next = argmax.(eachcol(last_tokens(logits, cache.lengths)))     # one token per sequence
for _ in 1:8
    logits, _ = model(reshape(next, 1, :); cache)               # a step of one token
    next = argmax.(eachcol(dropdims(logits; dims = 2)))
end
```
"""
struct KVCache{A <: AbstractArray, P, S, L <: AbstractVector}
    keys::Vector{A}
    values::Vector{A}
    lengths::L
    position_embeddings::P
    linear_states::S
    rope_deltas::Union{Nothing, Vector{Int}}
    max_len::Int
end

function KVCache(keys::Vector, values::Vector, lengths::AbstractVector, positions,
        max_len = size(first(keys), 3))
    return KVCache(keys, values, lengths, positions, nothing, nothing, max_len)
end

function KVCache(model::CausalLM, batch_size::Integer, max_len::Integer)
    check_cacheable(model)
    batch_size >= 1 && max_len >= 1 || throw(ArgumentError(
        "`batch_size` ($batch_size) and `max_len` ($max_len) must be positive"))
    return build_kv_cache(first(decoder(model)), Int(batch_size), Int(max_len))
end

cache_capacity(attention, max_len) = max_len

function kv_buffers(weight, attentions, batch_size, max_len)
    # zeros: the masked keys of a buffer must not be NaN, which the weights of 0 would keep
    function buffer(attention)
        kv_heads = size(attention.k_proj.weight, 1) ÷ attention.head_dim
        capacity = cache_capacity(attention, max_len)
        return fill!(similar(weight, attention.head_dim, kv_heads, capacity, batch_size), 0)
    end
    A = typeof(similar(weight, 0, 0, 0, 0))
    return A[buffer(a) for a in attentions], A[buffer(a) for a in attentions]
end

function build_kv_cache(model::DecoderModel, batch_size, max_len)
    return build_kv_cache(model.embed_tokens.weight, model, batch_size, max_len)
end

function build_kv_cache(weight, model, batch_size, max_len)
    keys, values = kv_buffers(weight, (layer.self_attn for layer in model.layers),
        batch_size, max_len)
    lengths = Flux.get_device_type(weight) <: Flux.ReactantDevice ?
              fill!(similar(weight, Int, batch_size), 0) : zeros(Int, batch_size)
    return KVCache(keys, values, lengths,
        rotary_tables(model.rotary_emb, weight, max_len), max_len)
end

function Base.show(io::IO, c::KVCache)
    n = length(c.keys) + length(something(c.linear_states, ()))
    return print(io, "KVCache(", n, " layers, ", length(c.lengths),
        " sequences of up to ", c.max_len, " tokens, lengths = ", c.lengths, ")")
end

function Base.empty!(c::KVCache)
    fill!(c.lengths, 0)
    c.linear_states === nothing || fill!(c.linear_states, nothing)
    c.rope_deltas === nothing || fill!(c.rope_deltas, 0)
    return c
end

# The lengths before and after a call, and those of the prompts of a padded prefill.
function cache_step_lengths(cache, input_ids, attention_mask)
    n, batch_size = size(input_ids)
    batch_size == length(cache.lengths) ||
        error("the cache is for $(length(cache.lengths)) sequences, the token indices have $batch_size")
    start = copy(cache.lengths)
    kv_lengths = kv_lengths_of(attention_mask, input_ids)
    if Flux.get_device_type(start) <: Flux.ReactantDevice
        n <= cache.max_len || error("the cache holds $(cache.max_len) tokens per sequence")
        # The prefill of a cache that a compiled call cannot check to be empty
        kv_lengths === nothing || fill!(start, 0)
    else
        kv_lengths === nothing || all(iszero, start) ||
            error("`attention_mask` only goes with the first call of an empty cache: later calls add the same number of tokens to every sequence")
        maximum(start) + n <= cache.max_len ||
            error("the cache holds $(cache.max_len) tokens per sequence: " *
                  "$(maximum(start)) cached and $n new ones don't fit")
    end
    stop = start .+ something(kv_lengths, n)
    return start, stop, kv_lengths
end

# `m` on the new tokens `input_ids`, after the tokens of `cache`; updates the cache.
function cached_forward(m::DecoderModel, input_ids, attention_mask, cache::KVCache)
    length(cache.keys) == length(m.layers) ||
        error("the cache has $(length(cache.keys)) layers, the model $(length(m.layers))")
    start, stop, kv_lengths = cache_step_lengths(cache, input_ids, attention_mask)
    x = input_embeddings(m, input_ids)
    offset = if Flux.get_device_type(x) <: Flux.ReactantDevice
        Flux.get_device_type(start) <: Flux.ReactantDevice ||
            error("build the KVCache on the Reactant model before compiling")
        # A mask unambiguously identifies a prefill. Otherwise even the first
        # execution of a compiled step must read the current positions.
        kv_lengths === nothing ? start : 0
    else
        allequal(start) ? first(start) : device_indices(x, start)
    end
    x = cached_decode(m, x, cache, start, stop, kv_lengths, offset)
    cache.lengths .= stop
    return x, cache
end

function cached_decode(m::DecoderModel, x, cache, start, stop, kv_lengths, offset)
    return with_block_cache(x) do scratch
        h = x
        for (i, layer) in enumerate(m.layers)
            layer_cache = LayerCache(cache.keys[i], cache.values[i], start, stop, offset)
            h = run_block(scratch, h, layer, h, cache.position_embeddings, kv_lengths,
                layer_cache)
        end
        return m.norm(h)
    end
end

# Use one copy when all sequences have the same valid range.
function window_batches(c::LayerCache)
    batches = axes(c.keys, 4)
    isuniform(c) && allequal(c.stop) && return ((batches, first(c.start), first(c.stop)),)
    return ((b:b, start, stop) for (b, start, stop) in zip(batches, c.start, c.stop))
end

# The slots of `n` consecutive tokens in a ring buffer, in chronological order.
function window_slots(start, n, capacity)
    offset = mod(start, capacity)
    first_len = min(n, capacity - offset)
    return ((offset + 1):(offset + first_len), 1:(n - first_len))
end

function copy_kv!(dest, rows, src, tokens, batch)
    for (a, b) in zip(dest, src)
        copyto!(view(a, :, :, rows, batch), view(b, :, :, tokens, batch))
    end
    return nothing
end

function store_window!(c::LayerCache, k, v)
    capacity = size(c.keys, 3)
    for (batch, start, stop) in window_batches(c)
        n = min(stop - start, capacity)
        skipped = stop - start - n
        for slots in window_slots(stop - n, n, capacity)
            isempty(slots) && continue
            tokens = (skipped + 1):(skipped + length(slots))
            copy_kv!((c.keys, c.values), slots, (k, v), tokens, batch)
            skipped += length(slots)
        end
    end
    return nothing
end

# Pack the previous keys needed by the first query, then the new chunk, in order.
function window_context(c::LayerCache, k, v, history)
    n = size(k, 3)
    capacity = size(c.keys, 3)
    shape = (size(k, 1), size(k, 2), maximum(history) + n, size(k, 4))
    keys, values = fill!(similar(k, shape), 0), fill!(similar(v, shape), 0)
    for (batch, start, _) in window_batches(c)
        past = history[first(batch)]
        offset = 0
        for slots in window_slots(start - past, past, capacity)
            isempty(slots) && continue
            rows = (offset + 1):(offset + length(slots))
            copy_kv!((keys, values), rows, (c.keys, c.values), slots, batch)
            offset += length(slots)
        end
        copy_kv!((keys, values), (past + 1):(past + n), (k, v), 1:n, batch)
    end
    return keys, values
end

function attend_window(q, k, v, kv_lengths, cache::LayerCache, window; kwargs...)
    if isprefill(cache)
        y = attend(q, k, v, kv_lengths, nothing; window, kwargs...)
        store_window!(cache, k, v)
        return y, nothing
    end
    capacity = size(cache.keys, 3)
    n = size(q, 3)
    if n == 1
        # The overwritten token has left the window. All remaining keys are visible,
        # so the query can attend to the ring buffer in its physical order.
        store_window!(cache, k, v)
        lengths = min.(cache.stop, capacity)
        valid = all(==(capacity), lengths) ? nothing : lengths
        y = NNlib.scaled_dot_product_attention(q, cache.keys, cache.values;
            kv_lengths = valid, kwargs...)
        return y, nothing
    end
    history = min.(cache.start, capacity - 1)
    keys, values = window_context(cache, k, v, history)
    y = NNlib.scaled_dot_product_attention(q, keys, values; is_causal = true,
        window = attention_window(size(keys, 3), window), q_offset = history,
        kv_lengths = history .+ n, kwargs...)
    # A chunk can overwrite keys still needed by its first query on retry.
    return y, (k, v)
end

"""
    last_tokens(x, lengths)

The columns of `x`, of size `(features, seq_len, batch_size)`, at the position `lengths[b]`
of each sequence `b`: an array of size `(features, batch_size)`. For the logits of a
[`KVCache`](@ref Metalhead.Transformers.KVCache) prefill, with `cache.lengths` as `lengths`,
these are the logits of the next token of each sequence of a batch padded on the right,
whose last position is padding for the shorter ones.
"""
function last_tokens(x::AbstractArray{<:Any, 3}, lengths::AbstractVector{<:Integer})
    check_last_tokens(x, lengths)
    return reduce(hcat, [x[:, l, b] for (b, l) in enumerate(lengths)])
end

function check_last_tokens(x, lengths)
    length(lengths) == size(x, 3) ||
        throw(DimensionMismatch("$(length(lengths)) lengths for $(size(x, 3)) sequences"))
    all(l -> 1 <= l <= size(x, 2), lengths) ||
        error("the lengths $lengths are not within the $(size(x, 2)) positions")
    return nothing
end
