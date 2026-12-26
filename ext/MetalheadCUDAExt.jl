module MetalheadCUDAExt

using Metalhead: Metalhead, Diffusers
using Metalhead.Diffusers: NNlib
using CUDA: CUDA, CuArray
using GPUArrays: GPUArrays

function Diffusers.with_block_cache(f, x::CuArray)
    # Both the backward pass and CUDA graphs can outlive a block's temporaries.
    (NNlib.within_gradient(x) || CUDA.is_capturing()) && return f(nothing)
    cache = GPUArrays.AllocCache()
    try
        return f(cache)
    finally
        GPUArrays.unsafe_free!(cache)
    end
end

# Copy back into the transformer's private embeddings before the next block can
# reuse the storage of the result.
function Diffusers.run_block(cache::GPUArrays.AllocCache,
        block::Diffusers.Flux2TransformerBlock, x, context, args...)
    GPUArrays.@cached cache begin
        c, y = block(x, context, args...)
        copyto!(context, c)
        copyto!(x, y)
    end
    return context, x
end

function Diffusers.run_block(cache::GPUArrays.AllocCache,
        block::Diffusers.Flux2SingleTransformerBlock, x, args...)
    GPUArrays.@cached cache copyto!(x, block(x, args...))
    return x
end

## bs is `clipped_block_size`
# Dispatch for GPU
Metalhead.Layers.dropblock_mask(rng::CUDA.RNG, x::CuArray, gamma, bs) = Metalhead.Layers._dropblock_mask(rng, x, gamma, bs)
function Metalhead.Layers.dropblock_mask(rng, x::CuArray, gamma, bs)
    throw(ArgumentError("x isa CuArray, but rng isa $(typeof(rng)). dropblock only supports
                        CUDA.RNG for CuArrays."))
end

end
