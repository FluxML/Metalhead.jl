using Metalhead, Test
using Flux: Flux
include("parity_setup.jl")
using .ParitySetup

# XLA can share a GPU with the CUDA test workers.
get!(ENV, "XLA_REACTANT_GPU_PREALLOCATE", "false")
using Reactant: Reactant

if haskey(ENV, "METALHEAD_REACTANT_BACKEND")
    Reactant.set_default_backend(ENV["METALHEAD_REACTANT_BACKEND"])
end
const DEVICE = Flux.reactant_device(; force = true)
const BACKEND = Reactant.XLA.platform_name(Reactant.XLA.default_backend())
const RTOL = BACKEND == "cpu" ? 1e-5 : 1e-3
const FIXTURES = [
    "convmixer", "convnext_linear_mlp", "densenet_basic", "efficientnet_edge",
    "inception_v3", "mixer", "mobilenetv3_large", "res2net", "resnet_basic",
    "vgg_plain", "vit_tiny", "xception_aligned",
    "bert_tiny", "clip_tiny", "gemma3_tiny", "granite_tiny", "llama_tiny",
    "modernbert_tiny", "qwen3_tiny", "sam3_options", "siglip_tiny", "xlm_roberta_tiny",
    "transformer_flux2_tiny", "autoencoder_kl_tiny", "st_qwen3_lasttoken"]

const BROKEN = [
    # TextEncoder dispatches on Integer, which excludes traced token IDs.
    "bert_tiny", "modernbert_tiny", "xlm_roberta_tiny",
    # kv_lengths_of copies the attention mask to the host.
    "clip_tiny", "st_qwen3_lasttoken",
    # device_array converts traced position embeddings to Array.
    "sam3_options"]

function fixture_family(name)
    config = Metalhead.source_config(Metalhead.model_source(fixture(name), nothing))
    _, arch = Metalhead.identify(config)
    return Metalhead.lookup(arch).family
end

function reactant_inputs(dir)
    acts = Metalhead.Checkpoint(joinpath(dir, "acts.safetensors"))
    if haskey(acts, "calls/1/input_ids")
        # The first call of st_qwen3_lasttoken, already padded on the right.
        inputs = (; input_ids = acts["calls/1/input_ids"] .+ 1,
            attention_mask = acts["calls/1/attention_mask"])
        return (inputs,), (;)
    end
    return Flux.f32(fixture_inputs(acts))
end

forward(model, args, kwargs) = model(args...; kwargs...)

function compiled_forward(model, args, kwargs)
    # Keep Float32 precision on GPUs that default to TF32.
    f = Reactant.with_config(; dot_general_precision = Reactant.PrecisionConfig.HIGHEST,
        convolution_precision = Reactant.PrecisionConfig.HIGHEST) do
        Reactant.@compile forward(model, args, kwargs)
    end
    return f(model, args, kwargs)
end

function output_error(y::AbstractArray, ref::AbstractArray)
    Flux.get_device_type(y) <: Flux.ReactantDevice || return Inf
    size(y) == size(ref) || return Inf
    return relerr(Array(y), ref)
end

function output_error(y::NamedTuple, ref::NamedTuple)
    keys(y) == keys(ref) || return Inf
    return maximum(k -> output_error(y[k], ref[k]), keys(ref))
end

@test sort(fixture_family.(FIXTURES)) ==
      sort!(collect(keys(list_models(; byfamily = true))))

@testset "$name" for name in FIXTURES
    dir = fixture(name)
    model = fixture_model(dir; eltype = Float32)
    args, kwargs = reactant_inputs(dir)
    ref = forward(model, args, kwargs)
    inputs = DEVICE((model, args, kwargs))
    @test output_error(compiled_forward(inputs...), ref) <= RTOL broken = name in BROKEN
end
