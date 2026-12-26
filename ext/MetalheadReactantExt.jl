module MetalheadReactantExt

using Metalhead: Transformers, SentenceTransformers, forward_features, forward_head
using Metalhead.Transformers: KVCache, LayerCache, last_tokens, isprefill, attend
using Flux: Flux
using Functors: Functors
using NNlib: NNlib
using Reactant: Reactant

const TracedCache = LayerCache{<:Reactant.TracedRArray}

# Flatten the sequence and batch dimensions so a single scatter writes each
# sequence at its own position, including on repeated calls of a compiled step.
function columns(rows, x)
    return rows .+ reshape(size(x, 3) .* (0:(size(x, 4) - 1)), 1, :)
end

function write_rows!(c, k, v, rows)
    d, h = size(c.keys, 1), size(c.keys, 2)
    idx = columns(rows, c.keys)
    for (buf, x) in ((c.keys, k), (c.values, v))
        NNlib.scatter!((_, token) -> token, reshape(buf, d, h, :), x, idx)
    end
    return nothing
end

function Transformers.store!(c::TracedCache, k, v)
    capacity, b = size(c.keys, 3), size(c.keys, 4)
    rows = (1:size(k, 3)) .+ reshape(c.start, 1, :)
    # Rows past the capacity would fall in the next sequence. XLA drops the updates
    # past the end of the flattened buffer.
    return write_rows!(c, k, v, ifelse.(rows .> capacity, capacity * b + 1, rows))
end

function read_rows(x, rows)
    flat = reshape(x, size(x, 1), size(x, 2), :)
    return NNlib.gather(flat, columns(rows, x))
end

function Transformers.store_window!(c::TracedCache, k, v)
    n, capacity = size(k, 3), size(c.keys, 3)
    start = reshape(c.start, 1, :)
    if n > capacity
        # A long padded prefill can end at a different token in each column.
        skipped = max.(reshape(c.stop, 1, :) .- start .- capacity, 0)
        rows = (1:capacity) .+ skipped
        k, v = read_rows(k, rows), read_rows(v, rows)
        start = start .+ skipped
    end
    slots = mod.(start .+ (0:(size(k, 3) - 1)), capacity) .+ 1
    return write_rows!(c, k, v, slots)
end

function Transformers.attend_window(q, k, v, kv_lengths, c::TracedCache, window; kwargs...)
    n, capacity = size(q, 3), size(c.keys, 3)
    if isprefill(c)
        y = attend(q, k, v, kv_lengths, nothing; window, kwargs...)
    elseif n == 1
        Transformers.store_window!(c, k, v)
        y = NNlib.scaled_dot_product_attention(q, c.keys, c.values;
            kv_lengths = min.(c.stop, capacity), kwargs...)
        return y, nothing
    else
        # A fixed-size history, left padded where the window is not yet full.
        h = capacity - 1
        slots = mod.(reshape(c.start, 1, :) .+ ((-h):-1), capacity) .+ 1
        keys = cat(read_rows(c.keys, slots), k; dims = 3)
        values = cat(read_rows(c.values, slots), v; dims = 3)
        mask = (1:(h + n)) .> h .- reshape(c.start, 1, 1, 1, :)
        y = NNlib.scaled_dot_product_attention(q, keys, values;
            mask, window, is_causal = true, q_offset = h, kwargs...)
    end
    Transformers.store_window!(c, k, v)
    return y, nothing
end

function Transformers.last_tokens(x::AbstractArray{<:Any, 3},
        lengths::Reactant.TracedRArray{<:Integer, 1})
    d, n, b = size(x)
    length(lengths) == b ||
        throw(DimensionMismatch("$(length(lengths)) lengths for $b sequences"))
    return NNlib.gather(reshape(x, d, :), lengths .+ n .* (0:(b - 1)))
end

# The program depends on no model: it owns itself, and all the caches share it.
gather_last(::Nothing, x, lengths) = last_tokens(x, lengths)
function Transformers.last_tokens(x::AbstractArray{<:Any, 3},
        lengths::Reactant.AbstractConcreteArray{<:Integer, 1})
    host = Array(lengths)
    Flux.get_device_type(x) <: Flux.ReactantDevice || return last_tokens(x, host)
    Transformers.check_last_tokens(x, host)
    f = compiled(gather_last, gather_last, nothing, x, lengths)
    return f(nothing, x, lengths)
end

# These fixed inference calls take independent buffers. Weights and KV state
# are inputs to every execution. Keep the 16 most recently used programs.
const COMPILE_CACHE = NamedTuple[]
const COMPILE_LOCK = ReentrantLock()
const MAX_EXECUTABLES = 16

# Reactant specializes on the model's non-array fields (including dropout mode).
# Keep array identities for tied weights without retaining any device buffers.
function model_signature(m)
    return Functors.fmapstructure(m) do x
        return x isa Reactant.AbstractConcreteArray ? (objectid(x), size(x)) : x
    end
end

shape(x::AbstractArray) = size(x)
shape(x::NamedTuple) = map(shape, x)
shape(n::Int) = n
shape(c::KVCache) = (length(c.lengths), c.max_len)

function compiled(f, owner, m, args...)
    key = (f, typeof(m), model_signature(m), typeof(args), map(shape, args),
        Reactant.DOT_GENERAL_PRECISION[], Reactant.DOT_GENERAL_ALGORITHM[])
    return lock(COMPILE_LOCK) do
        filter!(e -> e.owner.value !== nothing, COMPILE_CACHE)
        i = findfirst(e -> e.owner.value === owner && isequal(e.key, key), COMPILE_CACHE)
        if i !== nothing
            entry = popat!(COMPILE_CACHE, i)
            push!(COMPILE_CACHE, entry)
            return entry.executable
        end
        executable = Reactant.@compile f(m, args...)
        length(COMPILE_CACHE) == MAX_EXECUTABLES && popfirst!(COMPILE_CACHE)
        push!(COMPILE_CACHE, (; owner = WeakRef(owner), key, executable))
        return executable
    end
end

# Mixtures of experts group the tokens by expert on the host (#432).
function Transformers.expert_groups(::Reactant.AnyTracedRArray, num_experts)
    throw(ArgumentError("mixtures of experts are not supported on Reactant: " *
                        "run the model on the CPU or CUDA"))
end

# Construct the buffers and rotary tables in one program when the caller
# allocates a cache outside a compiled function.
function Transformers.build_kv_cache(weight::Reactant.AbstractConcreteArray, m, b, n)
    f = compiled(Transformers.build_kv_cache, weight, m, b, n)
    return f(m, b, n)
end

function padded(x, n, b, value)
    size(x) == (n, b) && return x
    out = fill(value, n, b)
    out[axes(x, 1), axes(x, 2)] .= x
    return out
end

# Converting a lazy reshape to Array would compile a copy on every call.
embeddings(m, inputs) = Reactant.materialize_traced_array(m(inputs).sentence_embedding)

function SentenceTransformers.encode_batch(device::Flux.ReactantDevice, m, features, b)
    n = nextpow(2, size(features.input_ids, 1))
    n = min(n, something(m[1].max_seq_length, n))
    inputs = device((; input_ids = padded(features.input_ids, n, b, 1),
        attention_mask = padded(features.attention_mask, n, b, 0),
        prompt_length = [get(features, :prompt_length, 0)]))
    weight = m[1].auto_model.embed_tokens.weight
    f = compiled(embeddings, weight, m, inputs)
    y = Array(f(m, inputs))
    return size(features.input_ids, 2) == b ? y : y[:, axes(features.input_ids, 2)]
end

logits(m, x) = Reactant.materialize_traced_array(forward_head(m, x))

function prefill(m, ids, attention_mask, capacity)
    cache = KVCache(m, size(ids, 2), capacity)
    x, _ = forward_features(m, ids; attention_mask, cache)
    return logits(m, last_tokens(x, cache.lengths)), cache
end

function step(m, ids, cache)
    x, _ = forward_features(m, ids; cache)
    return logits(m, dropdims(x; dims = 2))
end

grow(m, cache, capacity) = Transformers.grown(cache, m, capacity)

# The cache has room for `headroom` tokens after the prompts, then grows when full: the
# `max_length` of some checkpoints is that of their context. Each capacity compiles a new
# step, so it grows by 4 rather than by 2 as in eager execution.
function Transformers.decoding(weight::Reactant.AbstractConcreteArray, m, ids, mask,
        lengths, pad, max_len, model_inputs; headroom = 256)
    isempty(model_inputs) ||
        throw(ArgumentError("Reactant generation takes text prompts only"))
    all(>(0), lengths) || throw(ArgumentError("each prompt must have at least one token"))
    device = Flux.get_device(weight)
    n, b = size(ids)
    len = nextpow(2, n)
    capacity = nextpow(2, min(max_len, len + headroom))
    used = maximum(lengths)
    cache = nothing
    step! = nothing
    function decode(next)
        if next === nothing
            input = device(padded(ids, len, b, 1))
            attention_mask = device(Int.((1:len) .<= reshape(lengths, 1, :)))
            f = compiled(prefill, weight, m, input, attention_mask, capacity)
            logits, cache = f(m, input, attention_mask, capacity)
            return Array(logits)
        end
        if used == capacity
            capacity = min(4 * capacity, nextpow(2, max_len))
            cache = compiled(grow, weight, m, cache, capacity)(m, cache, capacity)
            step! = nothing
        end
        used += 1
        input = device(reshape(next, 1, :))
        step! === nothing && (step! = compiled(step, weight, m, input, cache))
        return Array(step!(m, input, cache))
    end
    return decode
end

end
