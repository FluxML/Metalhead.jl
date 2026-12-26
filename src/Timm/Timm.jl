"""
    Metalhead.Timm

Flux ports of [timm](https://github.com/huggingface/pytorch-image-models) models.
Each ported model mirrors the PyTorch module tree, so that pretrained `state_dict`s
load by name; build them with [`Metalhead.create_model`](@ref).
"""
module Timm

using Flux
using NNlib
using ConcreteStructs: @concrete
using MLUtils: chunk
using Statistics: mean
using ChainRulesCore: ChainRulesCore
using ..Metalhead: with_block_cache, run_block, run_blocks
using ..Metalhead: ArchSpec, AbstractConfigFormat, JSON, register!, model_source, nt,
                   init_layer, init_array, init_parameter!, weight_init_context,
                   source_file, image_array, image_batch, convert_to_rgb,
                   AbstractImageProcessor, processor_from_entries, jsonvalue, @processor
import ..Metalhead: layer_params, architecture_of, model_args, skip_prefix,
                    direct_weight_init, checkpoint_tensor
import ..Metalhead: forward_features, forward_head, forward_intermediates, feature_info
import ..Metalhead: instantiate_processor, ignored_keys, standardize_settings

include("config.jl")
include("pil.jl")
include("transforms.jl")
include("layers.jl")
include("pos_embed.jl")
include("features.jl")
include("resnet.jl")
include("res2net.jl")
include("vit.jl")
include("convnext.jl")
include("mlp_mixer.jl")
include("convmixer.jl")
include("inception_v3.jl")
include("inception_v4.jl")
include("inception_resnet_v2.jl")
include("xception.jl")
include("vgg.jl")
include("densenet.jl")
include("efficientnet_blocks.jl")
include("efficientnet_builder.jl")
include("efficientnet.jl")
include("mobilenetv3.jl")

# `public` is a syntax error before Julia 1.11.
VERSION >= v"1.11.0-DEV.469" && eval(Expr(:public, :EvalTransform, :pretrained_cfg))

end # module
