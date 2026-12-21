# Optional macOS comparison. Load AppleAccelerate only in this process.
using AppleAccelerate, LinearAlgebra

haskey(ENV, "RECWALK_C_LIBRARY") &&
    error("Unset RECWALK_C_LIBRARY so C and Julia both use libblastrampoline")
include("compare_c.jl")

function compare_accelerate(args)
    limit = get(ENV, "VECLIB_MAXIMUM_THREADS", "unspecified")
    println("# AppleAccelerate.jl ", pkgversion(AppleAccelerate),
            " | VECLIB_MAXIMUM_THREADS=", limit, " requested")
    # OpenBLAS can still be listed as a fallback. Check both dense operations.
    for name in ("dgetrf_", "dgetrs_")
        backend = BLAS.lbt_find_backing_library(name, :ilp64)
        !isnothing(backend) && occursin("Accelerate.framework", backend.libname) ||
            error("Accelerate is not serving $name through Julia's ILP64 interface")
        println("# ", name, " ILP64 via ", backend.libname)
    end
    compare_yahoo(args)
end

if abspath(PROGRAM_FILE) == @__FILE__
    compare_accelerate(ARGS)
end
