# Write docs/licenses.toml: the license of each checkpoint that the registry lists as validated,
# from its model card on the Hub at the validated revision. That is the card's `license`, or the
# `license_name` of an `other` license, as `card_license` of dump_reference.py records it in the
# metadata of a reference. docs/make.jl reads the file for the License column of the model list.
# Run it after adding a reference:
#
#   julia --project=.. licenses.jl
using Metalhead, Downloads, JSON, TOML

const OUT = normpath(joinpath(@__DIR__, "..", "docs", "licenses.toml"))

# "org/name", or "org/name/subfolder" for a component of a diffusers pipeline
base_repo(repo) = join(split(repo, '/')[1:2], '/')

function card_license(repo, sha)
    url = "https://huggingface.co/api/models/$(base_repo(repo))/revision/$sha"
    info = JSON.parse(String(take!(Downloads.download(url, IOBuffer()))))
    card = something(get(info, "cardData", nothing), Dict{String, Any}())
    license = get(card, "license", nothing)
    license == "other" && (license = something(get(card, "license_name", nothing), license))
    return something(license, "not stated")
end

references = sort!(unique([r for s in values(Metalhead.REGISTRY) for r in s.references]))
licenses = Dict(repo => card_license(repo, sha) for (repo, sha) in references)
open(OUT, "w") do io
    println(io, "# The license on the model card of each validated checkpoint, at its validated revision.")
    println(io, "# Written by porting/licenses.jl.")
    TOML.print(io, licenses; sorted = true)
end
println("$OUT: $(length(licenses)) checkpoints")
