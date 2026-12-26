module MetalheadCUDAExt

using Metalhead: Metalhead, Flux, NNlib
using CUDA: CUDA, CuArray
using GPUArrays: GPUArrays

function Metalhead.with_block_cache(f, x::CuArray)
    # Both the backward pass and CUDA graphs can outlive a block's temporaries.
    (NNlib.within_gradient(x) || CUDA.is_capturing()) && return f(nothing)
    cache = GPUArrays.AllocCache()
    try
        return f(cache)
    finally
        GPUArrays.unsafe_free!(cache)
    end
end

function Metalhead.run_blocks(chain::Flux.Chain{<:AbstractVector}, x::CuArray)
    return Metalhead.run_blocks(chain.layers, x)
end

function Metalhead.run_block(cache::GPUArrays.AllocCache, dest, block, args...; kwargs...)
    return GPUArrays.@cached cache save_result(dest, block(args...; kwargs...))
end

save_result(dest::Tuple, result::Tuple) = map(save_result, dest, result)

function save_result(dest, result)
    if dest !== nothing && size(dest) == size(result) && eltype(dest) === eltype(result)
        return copyto!(dest, result)
    end
    return GPUArrays.@uncached copy(result)
end

## bs is `clipped_block_size`
# Dispatch for GPU
Metalhead.Layers.dropblock_mask(rng::CUDA.RNG, x::CuArray, gamma, bs) = Metalhead.Layers._dropblock_mask(rng, x, gamma, bs)
function Metalhead.Layers.dropblock_mask(rng, x::CuArray, gamma, bs)
    throw(ArgumentError("x isa CuArray, but rng isa $(typeof(rng)). dropblock only supports
                        CUDA.RNG for CuArrays."))
end

end
