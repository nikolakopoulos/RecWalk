"""Thin benchmark bindings. The C implementation has no Julia dependency."""
module RecWalkC

using LinearAlgebra, Libdl, SparseArrays, SHA

const root = normpath(joinpath(@__DIR__, "..", "c"))
const sources = [joinpath(root, "src", name * ".c") for name in ("model", "item_model", "walk", "solver")]
const cc = get(ENV, "CC", "cc")
const flags = ["-O3", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-fPIC", "-ffp-contract=off",
               "-DRW_LAPACK64", "-pthread", Sys.isapple() ? "-dynamiclib" : "-shared"]

# Link the two dense LAPACK calls to exactly the library loaded by Julia.
# The ordinary standalone CMake build instead links system LAPACK.
function build()
    BLAS.BlasInt == Int64 || error("the matched BLAS comparison needs a 64-bit Julia BLAS")
    lib = joinpath(mktempdir(), "librecwalk." * Libdl.dlext)
    blas = Libdl.dlpath(BLAS.libblastrampoline)
    run(`$cc $flags -I$(joinpath(root, "include")) $sources $blas -lm -o $lib`)
    return lib
end

const library = haskey(ENV, "RECWALK_C_LIBRARY") ? abspath(ENV["RECWALK_C_LIBRARY"]) : build()
const Handle = Ptr{Cvoid}
const Ids = Ptr{Csize_t}
const Values = Ptr{Cdouble}

struct CSC
    rows::Csize_t
    cols::Csize_t
    nnz::Csize_t
    ptr::Ids
    index::Ids
    value::Values
end

# Keep the Julia vectors alive while the C call reads their pointers.
struct Input
    rows::Int
    cols::Int
    ptr::Vector{Csize_t}
    index::Vector{Csize_t}
    value::Vector{Float64}
end

Input(a::SparseMatrixCSC) = Input(size(a)..., a.colptr .- 1, rowvals(a) .- 1, nonzeros(a))
raw(a::Input) = CSC(a.rows, a.cols, length(a.value), pointer(a.ptr), pointer(a.index), pointer(a.value))

function check(code)
    iszero(code) && return
    msg = ccall((:rw_strerror, library), Cstring, (Cint,), code)
    error("RecWalk C returned ", code, " (", unsafe_string(msg), ")")
end

function fit(r, w, alpha)
    model = Ref{Handle}(C_NULL)
    GC.@preserve r w check(ccall((:rw_fit, library), Cint, (Ref{Handle}, Ref{CSC}, Ref{CSC}, Cdouble),
                                model, raw(r), raw(w), alpha))
    return model[]
end

free_model(m) = ccall((:rw_model_free, library), Cvoid, (Handle,), m)
free_solver(s) = ccall((:rw_solver_free, library), Cvoid, (Handle,), s)

function copy_matrix(a::CSC)
    ptr = Int.(unsafe_wrap(Vector{Csize_t}, a.ptr, Int(a.cols) + 1)) .+ 1
    iszero(a.nnz) && return spzeros(Int(a.rows), Int(a.cols))
    ids = Int.(unsafe_wrap(Vector{Csize_t}, a.index, Int(a.nnz))) .+ 1
    vals = copy(unsafe_wrap(Vector{Float64}, a.value, Int(a.nnz)))
    return SparseMatrixCSC(Int(a.rows), Int(a.cols), ptr, ids, vals)
end

transition(m) = copy_matrix(ccall((:rw_transition, library), CSC, (Handle,), m))

function read_items(path, items)
    m = Ref{Handle}(C_NULL)
    check(ccall((:rw_read_item_model, library), Cint, (Ref{Handle}, Cstring, Csize_t), m, path, items))
    try
        return copy_matrix(ccall((:rw_item_view, library), CSC, (Handle,), m[]))
    finally
        ccall((:rw_item_model_free, library), Cvoid, (Handle,), m[])
    end
end

function kstep(model, user, items, k)
    out = Vector{Float64}(undef, items)
    check(ccall((:rw_kstep, library), Cint, (Handle, Csize_t, Csize_t, Values),
                model, user, k, out))
    return out
end

function pagerank(model, user, items, eta)
    out = Vector{Float64}(undef, items)
    check(ccall((:rw_pagerank, library), Cint, (Handle, Csize_t, Cdouble, Cdouble, Csize_t, Values),
                model, user, eta, 1e-12, 1000, out))
    return out
end

function solver(model, eta)
    s = Ref{Handle}(C_NULL)
    check(ccall((:rw_solver_create, library), Cint, (Ref{Handle}, Handle, Cdouble), s, model, eta))
    return s[]
end

function batch(model, users, candidates, rows, k, workers)
    out = Matrix{Float64}(undef, rows, length(users))
    check(ccall((:rw_kstep_batch, library), Cint,
                (Handle, Ids, Csize_t, Csize_t, Ids, Csize_t, Csize_t, Values),
                model, users, length(users), k, candidates, rows, workers, out))
    return out
end

function solve(s, users, candidates, rows, block)
    out = Matrix{Float64}(undef, rows, length(users))
    check(ccall((:rw_solve, library), Cint,
                (Handle, Ids, Csize_t, Ids, Csize_t, Csize_t, Values),
                s, users, length(users), candidates, rows, block, out))
    return out
end

end
