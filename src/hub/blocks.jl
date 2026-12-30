# CUDA can recycle a block's temporaries once its result has been saved in dest.
# Only use this for blocks that don't retain any other arrays from the forward pass.
with_block_cache(f, x) = f(nothing)
run_block(::Nothing, dest, block, args...; kwargs...) = block(args...; kwargs...)

run_blocks(chain, x) = chain(x)

function run_blocks(blocks::AbstractVector, x, args...; kwargs...)
    return with_block_cache(x) do cache
        h = x
        for block in blocks
            # The input may belong to the caller. Only reuse our own outputs.
            dest = h === x ? nothing : h
            h = run_block(cache, dest, block, h, args...; kwargs...)
        end
        return h
    end
end
