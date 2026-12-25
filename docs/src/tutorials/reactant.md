# [Compiling with Reactant](@id reactant)

[Reactant.jl](https://github.com/EnzymeAD/Reactant.jl) compiles the forward pass of a model
into a single XLA program, for the CPU, NVIDIA GPUs and TPUs. On the Metalhead revision
tested in the [RTX 5090 benchmark](https://github.com/FluxML/Metalhead.jl/blob/master/benchmark/reactant/README.md),
seven `BFloat16` forward passes ran 1.16 to 1.76 times as fast as with CUDA.jl and used less
peak memory. Compilation took 5 to 26 seconds per input shape, so it pays off when you run
many batches of the same shape.

This page covers what is specific to Metalhead's models. Read it along with
[Flux's Reactant guide](https://fluxml.ai/Flux.jl/stable/guide/reactant/), which explains
compilation, devices and training loops.

## Set up

```julia
using Pkg
Pkg.add(["Metalhead", "Flux", "Reactant", "FileIO", "ImageIO", "ImageCore", "HuggingFaceTokenizers"])
```

The text examples use Reactant 0.2.324 or later and Metalhead support added after 0.10.0.
If you have Metalhead 0.10.0, install the development version with
`Pkg.add(url = "https://github.com/FluxML/Metalhead.jl.git", rev = "master")`.
Reactant comes with its own CUDA libraries, so the environment doesn't need CUDA.jl.
Recent versions of the two packages can require incompatible dependencies.

## Which models compile

The [test suite](@ref validation) compiles one small model of each family, on the CPU and on a
GPU. We also compiled most of the other test models on the CPU, with Reactant 0.2.324:

| Models | Does the forward pass compile? |
|:--|:--|
| timm image models | Yes, except with `dynamic_img_size = true` ([#430](https://github.com/FluxML/Metalhead.jl/issues/430)) |
| CLIP, SigLIP | Yes, except with `interpolate_pos_encoding = true` ([#430](https://github.com/FluxML/Metalhead.jl/issues/430)) |
| SigLIP 2 | Yes for the fixed-size checkpoints, no for the NaFlex ones ([#432](https://github.com/FluxML/Metalhead.jl/issues/432)) |
| Llama, Qwen2, Qwen3, Gemma 3, Granite | Yes |
| Qwen3 MoE, Granite MoE | No ([#432](https://github.com/FluxML/Metalhead.jl/issues/432)) |
| Qwen3.5 | No ([#432](https://github.com/FluxML/Metalhead.jl/issues/432)) |
| BERT, XLM-RoBERTa, ModernBERT | Yes |
| Qwen3-Embedding | Yes |
| SAM 3 | Yes |
| FLUX.2, Z-Image | Yes for the transformer and the autoencoder, each on its own. The pipelines are untested |

A model that doesn't compile raises an error from `Reactant.@compile`. Run it without
Reactant, on the CPU or on a GPU with [CUDA.jl](@ref quickstart).

## Compiling an image model

Move the model and its input to the Reactant device, compile the call once, then use the
compiled function in its place:

```julia
using Metalhead, Flux, Reactant, FileIO, ImageCore
using Downloads: download

device = reactant_device()     # a GPU if Reactant finds one, else the CPU

repo = "timm/resnet50.a1_in1k"
model = create_model(repo) |> device
transform = create_processor(repo)

img = load(download("http://images.cocodataset.org/val2017/000000039769.jpg"))
x = device(transform([img, img]))        # 224 × 224 × 3 × 2

classify = Reactant.@compile model(x)    # slow: traces and compiles the forward pass
logits = cpu(classify(x))                # fast: 1000 × 2, back on the host
```

The processor runs on the host as usual, and only its output moves to the device. Two rules
follow from compilation:

- **Always call the compiled function.** `model(x)` on the Reactant device is not compiled,
  and usually stops with the error "Scalar indexing is disallowed".
- **Compile once for each input size.** `classify` takes batches of two images of 224 × 224
  pixels, and any other size is an error. Fill up a smaller last batch, or compile a second
  function for it.

`forward_features`, `forward_head` and `forward_intermediates` compile too. Wrap what you need
in a function, which can take the model as an argument:

```julia
embed_images(model, x) = forward_head(model, forward_features(model, x); pre_logits = true)

embed = Reactant.@compile embed_images(model, x)
embeddings = cpu(embed(model, x))        # 2048 × 2
```

## Fixed-length batches for text forward passes

Texts have different lengths, and each length would need its own compilation. Pad the output
of the processor to a fixed length instead. The `attention_mask` keeps the padding out of the
result:

```julia
# Pad a batch from a text processor on the right to `len` tokens.
function pad_inputs(inputs, len)
    n = len - size(inputs.input_ids, 1)
    n >= 0 || throw(ArgumentError("a text is longer than $len tokens"))
    function pad_field(key, value)
        value isa AbstractMatrix || return value
        fill_value = key == :input_ids ? 1 : 0
        return pad_constant(value, (0, n, 0, 0), fill_value)
    end
    return (; (key => pad_field(key, value) for (key, value) in pairs(inputs))...)
end
```

`pad_inputs` takes a batch, the output of the processor for a vector of texts. This example
scores passages for a query with a BERT cross-encoder:

```julia
using HuggingFaceTokenizers

repo = "cross-encoder/ms-marco-MiniLM-L6-v2"
reranker = create_model(repo) |> device
proc = create_processor(repo)

query = "what is a panda?"
passages = ["The giant panda is a bear.", "Paris is in France."]
inputs = device(pad_inputs(proc(fill(query, 2); text_pair = passages), 64))

score = Reactant.@compile reranker(inputs)
cpu(score(inputs))                       # 1 × 2: 6.28, -11.19
```

For texts of very different lengths, compile the function for a few lengths, such as 64, 256
and 1024, and pad each batch to the shortest one that fits.

!!! warning "The padding must be on the right"
    Metalhead's processors pad on the right, as the models require. Run without Reactant, a
    model checks this and raises an error for a mask padded on the left. A compiled function
    can't check the values of its input, and returns wrong results without an error. Check
    masks that you make yourself before passing them.

## Text generation

Move the language model to the Reactant device and pass the processor output on the host to
[`generate`](@ref). Metalhead rounds the prompt length and cache capacity up to powers of two
to reuse the compiled prefill and one-token step across requests.

```julia
repo = "Qwen/Qwen3-0.6B"
lm = create_model(repo) |> device
tok = create_processor(repo)
prompts = ["The capital of France is", "Hello, my name"]

tokens = generate(lm, tok(prompts); max_new_tokens = 8, do_sample = false)
[decode(tok, column) for column in eachcol(tokens)]
```

See [Generation on Reactant](@ref) for the supported models and for compiling a custom
decoding loop with [`KVCache`](@ref Metalhead.Transformers.KVCache).

### Next-token logits

Qwen3 produces 151,936 logits per position. If you only need next-token logits, apply the
output head to the last unmasked position of each nonempty prompt.

```julia
using Metalhead.Transformers: last_tokens

function next_logits(model, inputs)
    x = forward_features(model, inputs)              # hidden_size × seq_len × batch
    lengths = sum(inputs.attention_mask; dims = 1)[1, :]
    return forward_head(model, last_tokens(x, lengths))  # vocab_size × batch
end

inputs = device(pad_inputs(tok(prompts), 64))
step = Reactant.@compile next_logits(lm, inputs)
[decode(tok, argmax(p)) for p in eachcol(cpu(step(lm, inputs)))]   # " Paris", " is"
```

## Text embeddings

`encode`, [`encode_query`](@ref) and [`encode_document`](@ref) compile the model when it is on
a Reactant device. Pass them strings and they handle tokenization and padding, then return
the embeddings on the host.

```julia
embedder = create_model("Qwen/Qwen3-Embedding-0.6B") |> device
queries = encode_query(embedder, ["What is the capital of China?"])
documents = encode_document(embedder, ["The capital of China is Beijing.",
    "Gravity attracts two bodies."])

similarity(embedder, queries, documents)  # 1 × 2
```

Metalhead reuses the compiled function across calls with the same padded shape.
See [Text embeddings](@ref embeddings) for the batching rules and how to select a prompt.

## Precision

On a GPU, Reactant by default multiplies `Float32` matrices, and convolves, in a faster and
less precise mode. The logits of ResNet-50 then differed from those computed on the CPU by a
relative error of 8e-4, above the 1e-4 to which Metalhead's checkpoints are
[validated](@ref validation). To get full `Float32` precision, set it when you compile:

```julia
using Reactant: PrecisionConfig

classify = Reactant.with_config(; dot_general_precision = PrecisionConfig.HIGHEST,
        convolution_precision = PrecisionConfig.HIGHEST) do
    Reactant.@compile model(x)
end
```

The error is then 2e-7. On the CPU, the default is already at full precision.

To save memory and time instead, load the model in `BFloat16`, and convert its input too:

```julia
using Flux: BFloat16

model16 = create_model("timm/resnet50.a1_in1k"; eltype = BFloat16) |> device
x16 = device(BFloat16.(transform([img, img])))
classify16 = Reactant.@compile model16(x16)
logits = Float32.(cpu(classify16(x16)))
```

## Choosing the device

`reactant_device()` uses a GPU if Reactant finds one. To choose the CPU, set it before you
move any array:

```julia
Reactant.set_default_backend("cpu")
```

Compiling helps there too: on a 16-core Threadripper PRO 9955WX, ResNet-50 took 0.08 seconds
for a batch of 8 images, and 0.41 seconds without Reactant.

On a GPU, Reactant reserves most of the memory when it starts. To share the GPU with other
programs, set this before `using Reactant`:

```julia
ENV["XLA_REACTANT_GPU_PREALLOCATE"] = "false"
```

## Training

[`Flux.train!`](https://fluxml.ai/Flux.jl/stable/guide/reactant/) and `Flux.trainstep!`
compile the whole training step: the forward pass, the gradients, computed by Enzyme, and the
update of the weights. Set up the optimiser after moving the model to the device:

```julia
model = create_model("timm/convnext_tiny.fb_in1k"; num_classes = 10) |> device
Flux.trainmode!(model)
opt_state = Flux.setup(AdamW(1f-4), model)

loss(m, x, y) = Flux.logitcrossentropy(m(x), y)
x, y = device((rand(Float32, 224, 224, 3, 8), rand(1:10, 8)))     # labels in 1:num_classes
for _ in 1:10
    l = Flux.trainstep!(loss, model, (x, y), opt_state)           # the first step compiles
end
```

!!! warning "Training is not tested yet"
    Metalhead's tests compile forward passes, not gradients. We tried a training step by hand
    with Reactant 0.2.324. It works for ConvNeXt, ViT, MLP-Mixer, DenseNet, Llama and Qwen3.
    It fails to compile for ResNet, EfficientNet, MobileNetV3 and VGG, because of bugs in
    Reactant ([#429](https://github.com/FluxML/Metalhead.jl/issues/429)). For another
    model, compare the first loss and gradients with those that Flux computes without Reactant.

For a model whose training step doesn't compile, you can still train a new classifier on its
features: compute them with a compiled function, such as `embed` above, and train a `Dense`
layer on them.
