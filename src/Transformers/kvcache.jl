# The cache of the causal language models. Full attention reads its keys and values
# through `LayerCache` and `attend` (layers.jl).

# The attention layers that take a `LayerCache`
const CachedAttention = Union{LlamaAttention, Qwen3Attention, GraniteAttention}

cacheable(::CausalLM) = false
cacheable(m::CausalLM, inputs::NamedTuple) = cacheable(m) && isempty(inputs)
function cacheable(m::Union{LlamaForCausalLM, GraniteForCausalLM})
    return all(layer -> layer.self_attn isa CachedAttention, m.model.layers)
end

function check_cacheable(m::CausalLM)
    cacheable(m) ||
        error("a key-value cache is not supported yet for a $(nameof(typeof(m))). " *
              "Llama, Qwen2, Qwen3, Qwen3 MoE, Granite models with full attention and " *
              "Qwen3.5 support caching")
    return nothing
end

"""
    KVCache(model, batch_size, max_len)

The key-value cache of a causal language model for `batch_size` sequences of up to `max_len`
tokens each. With it, each step of a generation loop runs the model on the new tokens only,
rather than on the whole sequence so far. It holds the keys and values of the tokens seen
by each full-attention layer in buffers allocated at their full length, with the type and
on the device of the model's weights. Keys are stored rotated, and `lengths` is a
`Vector{Int}` on the host with the number of tokens of each sequence. Qwen3.5 also stores
the recurrent state and the causal convolution tail of each linear-attention layer.

Llama, Qwen2, Qwen3, Qwen3 MoE and the Granite models with full attention support caching.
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
struct KVCache{A <: AbstractArray, P, S}
    keys::Vector{A}
    values::Vector{A}
    lengths::Vector{Int}
    position_embeddings::P
    linear_states::S
    rope_deltas::Union{Nothing, Vector{Int}}
    max_len::Int
end

function KVCache(keys::Vector, values::Vector, lengths::Vector{Int}, positions)
    return KVCache(keys, values, lengths, positions, nothing, nothing, size(first(keys), 3))
end

function KVCache(model::CausalLM, batch_size::Integer, max_len::Integer)
    check_cacheable(model)
    batch_size >= 1 && max_len >= 1 || throw(ArgumentError(
        "`batch_size` ($batch_size) and `max_len` ($max_len) must be positive"))
    return build_kv_cache(first(decoder(model)), batch_size, max_len)
end

function kv_buffers(weight, attentions, batch_size, max_len)
    # zeros: the masked keys of a buffer must not be NaN, which the weights of 0 would keep
    function buffer(attention)
        kv_heads = size(attention.k_proj.weight, 1) ÷ attention.head_dim
        return fill!(similar(weight, attention.head_dim, kv_heads, max_len, batch_size), 0)
    end
    A = typeof(similar(weight, 0, 0, 0, 0))
    return A[buffer(a) for a in attentions], A[buffer(a) for a in attentions]
end

function build_kv_cache(model::DecoderModel, batch_size, max_len)
    weight = model.embed_tokens.weight
    keys, values = kv_buffers(weight, (layer.self_attn for layer in model.layers),
        batch_size, max_len)
    return KVCache(keys, values, zeros(Int, batch_size),
        rotary_tables(model.rotary_emb, weight, max_len))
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
    kv_lengths === nothing || all(iszero, start) ||
        error("`attention_mask` only goes with the first call of an empty cache: later calls add the same number of tokens to every sequence")
    maximum(start) + n <= cache.max_len ||
        error("the cache holds $(cache.max_len) tokens per sequence: " *
              "$(maximum(start)) cached and $n new ones don't fit")
    stop = start .+ something(kv_lengths, n)
    return start, stop, kv_lengths
end

# `m` on the new tokens `input_ids`, after the tokens of `cache`; updates the cache.
function cached_forward(m::DecoderModel, input_ids, attention_mask, cache::KVCache)
    length(cache.keys) == length(m.layers) ||
        error("the cache has $(length(cache.keys)) layers, the model $(length(m.layers))")
    start, stop, kv_lengths = cache_step_lengths(cache, input_ids, attention_mask)
    x = input_embeddings(m, input_ids)
    offset = allequal(start) ? first(start) : device_indices(x, start)
    for (i, layer) in enumerate(m.layers)
        layer_cache = LayerCache(cache.keys[i], cache.values[i], start, stop, offset)
        x = layer(x, cache.position_embeddings, kv_lengths, layer_cache)
    end
    cache.lengths .= stop
    return m.norm(x), cache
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
    length(lengths) == size(x, 3) ||
        throw(DimensionMismatch("$(length(lengths)) lengths for $(size(x, 3)) sequences"))
    all(l -> 1 <= l <= size(x, 2), lengths) ||
        error("the lengths $lengths are not within the $(size(x, 2)) positions")
    return reduce(hcat, [x[:, l, b] for (b, l) in enumerate(lengths)])
end
