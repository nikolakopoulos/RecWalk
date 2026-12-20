"""
    PageRankSolver(model::Model; eta=0.7)

Factor the item system once for repeated personalized PageRank queries on
a model returned by [`fit`](@ref). The continuation probability `eta` must
lie in [0, 1). Rebuild the solver if the model or `eta` changes.

For `m` items the dense LU factors take about `8m^2` bytes, in addition to
one sparse right-hand side per user. Factorization takes O(m³) work.
If `eta` is zero or no user can reach an item, all scores are zero and
factorization is skipped. Use `pagerank(model, user)` for large catalogs
or occasional queries.
"""
struct PageRankSolver{F}
    factors::F
    rhs::SparseMatrixCSC{Float64,Int}
end

function PageRankSolver(model::Model; eta::Real=0.7)
    η = Float64(eta)
    0 <= eta < 1 && η < 1 || throw(ArgumentError("eta must be in [0, 1) in Float64"))
    P, n = model.P, model.nusers
    m = size(P, 1) - n
    iszero(η) && return PageRankSolver(nothing, spzeros(m, n))

    # Eliminate the diagonal user block of (I - ηP')x = (1 - η)eᵤ.
    # B = (I - ηPᵤᵤ)⁻¹ ηPᵤᵢ. Store (1 - η)B' by user for later queries.
    rhs = sparse(transpose(P[1:n, n+1:end]))
    iszero(nnz(rhs)) && return PageRankSolver(nothing, rhs)

    # Accumulate Pᵢᵤ B as a sum of sparse outer products directly into the
    # LU buffer. The product itself may be nearly dense.
    S = zeros(m, m)
    for u in 1:n
        scale = η / (1 - η * P[u, u])
        for t in nzrange(rhs, u)
            j = rowvals(rhs)[t]
            b = scale * nonzeros(rhs)[t]
            nonzeros(rhs)[t] = (1 - η) * b
            @inbounds for p in nzrange(P, u)
                i = rowvals(P)[p] - n
                i > 0 && (S[i, j] += nonzeros(P)[p] * b)
            end
        end
    end

    # S = I - η(Pᵢᵢ + Pᵢᵤ B). Solve with its transpose at query time.
    for j in 1:m
        for p in nzrange(P, n + j)
            i = rowvals(P)[p] - n
            i > 0 && (S[i, j] += nonzeros(P)[p])
        end
    end
    S .*= -η
    for j in 1:m
        S[j, j] += 1
    end
    return PageRankSolver(lu!(S), rhs)
end

"""
    pagerank(solver::PageRankSolver, user::Integer)
    pagerank(solver::PageRankSolver, users; candidates=nothing, blocksize=256)

Return a vector of item scores for one user or a matrix with one column
per requested user. When given a matrix of item IDs, entry `(i, j)` scores
`candidates[i, j]` for `users[j]`. Order and repeated IDs are preserved.

All-item queries solve directly in the output. Candidate queries still
solve for all items, using a temporary buffer with at most `blocksize`
columns. A smaller positive block size reduces peak memory.
"""
pagerank(solver::PageRankSolver, user::Integer) = vec(pagerank(solver, [user]))

function pagerank(solver::PageRankSolver, users::AbstractVector{<:Integer};
                  candidates=nothing, blocksize::Integer=256)
    blocksize > 0 || throw(ArgumentError("blocksize must be positive"))
    m, n = size(solver.rhs)
    rows = _check_batch(n, m, users, candidates)
    scores = Matrix{Float64}(undef, rows, length(users))
    isempty(scores) && return scores
    isnothing(solver.factors) && return fill!(scores, 0.0)

    width = Int(min(blocksize, length(users)))
    buffer = isnothing(candidates) ? scores : Matrix{Float64}(undef, m, width)
    for lo in 1:width:length(users)
        cols = lo:min(lo + width - 1, length(users))
        block = view(buffer, :, isnothing(candidates) ? cols : (1:length(cols)))
        fill!(block, 0.0)
        @inbounds for (j, col) in enumerate(cols)
            u = Int(users[col])
            for p in nzrange(solver.rhs, u)
                block[rowvals(solver.rhs)[p], j] = nonzeros(solver.rhs)[p]
            end
        end
        ldiv!(transpose(solver.factors), block)
        if !isnothing(candidates)
            @inbounds for (j, col) in enumerate(cols), i in axes(scores, 1)
                scores[i, col] = block[Int(candidates[i, col]), j]
            end
        end
    end
    return scores
end
