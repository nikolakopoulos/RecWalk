module RecWalk

using LinearAlgebra
using SparseArrays

export fit, kstep, pagerank, PageRankSolver, read_item_model, ranking_metrics

"""A sparse row-stochastic transition matrix with users first, then items."""
struct Model
    P::SparseMatrixCSC{Float64,Int}
    nusers::Int
end

function weights(A::AbstractMatrix)
    S = convert(SparseMatrixCSC{Float64,Int}, sparse(A))
    all(x -> isfinite(x) && x >= 0, nonzeros(S)) ||
        throw(ArgumentError("weights must be finite and nonnegative"))
    return S
end

function row_sums(A)
    sums = vec(sum(A; dims=2))
    all(isfinite, sums) || throw(ArgumentError("row weight sum exceeds Float64 range"))
    return sums
end

function normalize_rows(A, sums=row_sums(A))
    # Divide directly. The reciprocal of a tiny positive sum may overflow.
    H = dropzeros!(copy(A))
    for (i, row) in enumerate(rowvals(H))
        nonzeros(H)[i] /= sums[row]
    end
    return H
end

function item_transition(W)
    sums = row_sums(W)
    dmax = maximum(sums)
    iszero(dmax) && return sparse(I, size(W)...)
    # Use a common denominator and place the remaining mass on the diagonal.
    return W / dmax + spdiagm(1 .- sums ./ dmax)
end

"""
    fit(R, W; alpha=0.01)

Build RecWalk from a users × items interaction matrix R and an items × items
model W. Weights must be finite and nonnegative. The row and column sums
of R and row sums of W must fit in Float64. Each step crosses the
bipartite graph with probability alpha. At nodes with no interaction edges,
that part of the walk stays in place.
"""
function fit(R::AbstractMatrix, W::AbstractMatrix; alpha::Real=0.01)
    n, m = size(R)
    n > 0 && m > 0 || throw(ArgumentError("R must have users and items"))
    size(W) == (m, m) || throw(DimensionMismatch("W must be $m × $m"))
    0 <= alpha <= 1 || throw(ArgumentError("alpha must be between 0 and 1"))

    A = weights(R)
    At = sparse(transpose(A))
    user_sums, item_sums = row_sums(A), row_sums(At)
    Hui = normalize_rows(A, user_sums)
    Hiu = normalize_rows(At, item_sums)
    Mii = item_transition(weights(W))
    a = Float64(alpha)
    P = [(1 - a) * sparse(I, n, n)   a * Hui
         a * Hiu                     (1 - a) * Mii]
    isolated = vcat(user_sums, item_sums) .== 0
    if any(isolated)
        P += spdiagm(a .* isolated)
    end
    return Model(dropzeros!(P), n)
end

function start(model, user)
    user in 1:model.nusers || throw(ArgumentError("user must be in 1:$(model.nusers)"))
    x = zeros(size(model.P, 1))
    x[user] = 1
    return x
end

"""
    kstep(model, user; k=7)

Return one score per item after k steps starting at the given 1-based user ID.
"""
function kstep(model::Model, user::Integer; k::Integer=7)
    k >= 0 || throw(ArgumentError("k must be nonnegative"))
    x = start(model, user)
    y = similar(x)
    for _ in 1:k
        mul!(y, transpose(model.P), x)
        x, y = y, x
    end
    return x[model.nusers+1:end]
end

"""
    pagerank(model, user; eta=0.7, tol=1e-12, maxiter=1000)

Return personalized PageRank item probabilities. The walk restarts at the
user with probability 1 - eta. Use sparse matrix-vector products and stop
when the L1 error bound for the full probability vector is at most tol.
"""
function pagerank(model::Model, user::Integer; eta::Real=0.7, tol::Real=1e-12,
                  maxiter::Integer=1000)
    0 <= eta < 1 || throw(ArgumentError("eta must be in [0, 1)"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
    maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
    x = start(model, user)
    y = similar(x)
    for _ in 1:maxiter
        mul!(y, transpose(model.P), x)
        y .*= eta
        y[user] += 1 - eta
        # The PageRank update is a contraction with factor eta in the L1 norm.
        delta = 0.0
        for i in eachindex(x, y)
            delta += abs(y[i] - x[i])
        end
        delta <= tol * (1 - eta) && return y[model.nusers+1:end]
        x, y = y, x
    end
    error("PageRank did not converge in $maxiter iterations")
end

include("batch.jl")
include("pagerank.jl")

"""
    read_item_model(path, nitems)

Read whitespace-separated pairs of 1-based column IDs and weights.
Each line represents one row, including blank lines. Omitted trailing
rows are empty. Repeated entries sum as in Julia's sparse constructor.
"""
function read_item_model(path::AbstractString, nitems::Integer)
    nitems > 0 || throw(ArgumentError("nitems must be positive"))
    rows, cols, vals = Int[], Int[], Float64[]
    for (row, line) in enumerate(eachline(path))
        row <= nitems || throw(ArgumentError("$path:$row: too many rows"))
        tokens = split(line)
        iseven(length(tokens)) || throw(ArgumentError("$path:$row: incomplete item-weight pair"))
        for j in 1:2:length(tokens)
            col = tryparse(Int, tokens[j])
            value = tryparse(Float64, tokens[j+1])
            !isnothing(col) && 1 <= col <= nitems ||
                throw(ArgumentError("$path:$row: expected an item ID in 1:$nitems"))
            !isnothing(value) && isfinite(value) && value >= 0 ||
                throw(ArgumentError("$path:$row: expected a finite, nonnegative weight"))
            push!(rows, row)
            push!(cols, col)
            push!(vals, value)
        end
    end
    W = sparse(rows, cols, vals, nitems, nitems)
    all(isfinite, nonzeros(W)) || throw(ArgumentError("$path: combined weight exceeds Float64 range"))
    return W
end

"""
    ranking_metrics(scores, candidates; topn=10)

Compute (hr, rr, ndcg) for a single held-out target, the first item ID
in candidates. Tied candidates count ahead of the target, as in the
original Yahoo example.
"""
function ranking_metrics(scores, candidates; topn::Integer=10)
    topn > 0 || throw(ArgumentError("topn must be positive"))
    isempty(candidates) && throw(ArgumentError("expected a held-out item"))
    target = scores[first(candidates)]
    rank = count(candidates) do i
        score = scores[i]
        isfinite(score) || throw(ArgumentError("candidate scores must be finite"))
        score >= target
    end
    if 1 <= rank <= topn
        return (hr=1.0, rr=1.0 / rank, ndcg=1.0 / log2(rank + 1))
    end
    return (hr=0.0, rr=0.0, ndcg=0.0)
end

end
