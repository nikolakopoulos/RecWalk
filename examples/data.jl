using Pkg.Artifacts: artifact_exists, artifact_hash, ensure_artifact_installed
using SHA: sha256

const YAHOO_CHECKSUMS = (
    "yahoo.mat" => "5f059bb45b8956b25cbdcdc4dbbe20be5301cd1a110269039f9b82ea10fae227",
    "example.model" => "4ad1c99ba67bf52109802b0ecd709f8475c4447ececf20362869af33871925d3",
)

"""Locate the frozen Yahoo split and verify both files, including local copies."""
function yahoo_directory()
    dir = get(ENV, "RECWALK_YAHOO_DIR", nothing)
    if isnothing(dir)
        local_dir = joinpath(@__DIR__, "data")
        if any(pair -> isfile(joinpath(local_dir, first(pair))), YAHOO_CHECKSUMS)
            dir = local_dir
        else
            toml = joinpath(@__DIR__, "..", "Artifacts.toml")
            if !artifact_exists(artifact_hash("yahoo", toml))
                @info "Downloading the pinned Yahoo split and SLIM model"
            end
            tree = ensure_artifact_installed("yahoo", toml; quiet_download=true)
            dir = joinpath(tree, only(readdir(tree)))
        end
    end
    for (name, digest) in YAHOO_CHECKSUMS
        path = joinpath(dir, name)
        isfile(path) || throw(ArgumentError("Missing $path. See examples/data/README.md."))
        bytes2hex(open(sha256, path)) == digest ||
            throw(ArgumentError("Checksum mismatch for $path. See examples/data/README.md."))
    end
    return dir
end
