using Pkg

# CUDA.jl 6.6 and Reactant 0.2.324 require different versions of KernelAbstractions.
function setup(backend, packages, revision)
    Pkg.activate(joinpath(@__DIR__, "..", "out", backend))
    common = ["Flux" => v"0.16.16", "NNlib" => v"0.9.62", "JSON" => v"1.14.0",
        "SafeTensors" => v"1.3.0"]
    specs = [Pkg.PackageSpec(; name, version) for (name, version) in [common; packages]]
    push!(specs, Pkg.PackageSpec(; url = "https://github.com/FluxML/Metalhead.jl.git",
        rev = revision))
    Pkg.add(specs)
end

revision = get(ARGS, 1, "404c058ebf70d9face838a5679da6321977a2e01")
setup("cuda", ["CUDA" => v"6.6.0", "cuDNN" => v"6.6.0"], revision)
setup("reactant", ["Reactant" => v"0.2.324"], revision)
