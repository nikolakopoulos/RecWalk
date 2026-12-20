# Install Yahoo-only dependencies in a project local to this checkout.
import Pkg
Pkg.activate(@__DIR__)
if VERSION < v"1.11" && !isfile(joinpath(@__DIR__, "Manifest.toml"))
    # Julia 1.10 predates the [sources] table in Project.toml.
    cd(@__DIR__) do
        Pkg.develop(path="..")
    end
end
Pkg.instantiate()
