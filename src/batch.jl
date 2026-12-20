# Each request has a user ID and optionally its own ordered list of item IDs.
# Validate indices before allocating workspaces or starting any worker tasks.
function _check_batch(nusers::Int, nitems::Int, users, candidates)
    Base.require_one_based_indexing(users)
    all(u -> 1 <= u <= nusers, users) ||
        throw(ArgumentError("user IDs must be in 1:$nusers"))
    isnothing(candidates) && return nitems
    candidates isa AbstractMatrix{<:Integer} ||
        throw(ArgumentError("candidates must be a matrix of integer item IDs"))
    Base.require_one_based_indexing(candidates)
    size(candidates, 2) == length(users) ||
        throw(DimensionMismatch("expected one candidate column per user request"))
    all(i -> 1 <= i <= nitems, candidates) ||
        throw(ArgumentError("candidate IDs must be in 1:$nitems"))
    return size(candidates, 1)
end

# Store the eight probabilities at each node together. A tuple lets Julia
# vectorize across requests while keeping the order of additions per user.
const _WALK_WIDTH = 8

function _advance!(Y, X, P, columns)
    @inbounds for j in columns
        scores = ntuple(_ -> 0.0, Val(_WALK_WIDTH))
        for p in nzrange(P, j)
            i, weight = rowvals(P)[p], nonzeros(P)[p]
            prev = scores
            scores = ntuple(l -> prev[l] + X[l, i] * weight, Val(_WALK_WIDTH))
        end
        for l in 1:_WALK_WIDTH
            Y[l, j] = scores[l]
        end
    end
end

# Column u of Pt contains outgoing edges from u. At step one the only
# source is the requested user, so step two can skip all other sources.
function _start_block!(X, Pt, users, requests, k)
    fill!(X, 0.0)
    @inbounds for (l, col) in enumerate(requests)
        for p in nzrange(Pt, Int(users[col]))
            j, weight = rowvals(Pt)[p], nonzeros(Pt)[p]
            if k == 1
                X[l, j] = weight
            else
                for q in nzrange(Pt, j)
                    X[l, rowvals(Pt)[q]] += weight * nonzeros(Pt)[q]
                end
            end
        end
    end
end

# No other node can affect an item after this last multiplication.
function _final_candidates!(out, X, model, requests, candidates)
    P = model.P
    @inbounds for (l, col) in enumerate(requests)
        for i in axes(out, 1)
            j = model.nusers + Int(candidates[i, col])
            score = 0.0
            for p in nzrange(P, j)
                score += X[l, rowvals(P)[p]] * nonzeros(P)[p]
            end
            out[i, col] = score
        end
    end
end

function _walk_blocks!(out, model, Pt, users, k, candidates, starts)
    P = model.P
    items = model.nusers+1:size(P, 1)
    # A task owns its buffers for the entire loop, even if it changes threads.
    X = Matrix{Float64}(undef, _WALK_WIDTH, size(P, 1))
    Y = k > 2 ? similar(X) : nothing
    for first in starts
        requests = first:min(first + _WALK_WIDTH - 1, length(users))
        _start_block!(X, Pt, users, requests, k)
        for _ in 3:k-1
            _advance!(Y, X, P, axes(P, 2))
            X, Y = Y, X
        end
        if k > 2
            if !isnothing(candidates)
                _final_candidates!(out, X, model, requests, candidates)
                continue
            end
            _advance!(Y, X, P, items)
            X, Y = Y, X
        end
        for (l, col) in enumerate(requests), i in axes(out, 1)
            item = isnothing(candidates) ? i : Int(candidates[i, col])
            out[i, col] = X[l, model.nusers + item]
        end
    end
end

"""
    kstep(model, users::AbstractVector; k=7, candidates=nothing, threaded=true)

Score a batch of user IDs. Column j contains the item scores for users[j].
Pass an integer matrix of 1-based item IDs as `candidates` to return only
the requested scores, in the same shape and order as that matrix. Repeated
users and items are allowed. Only the final step can omit other destinations.

The batch shares a sparse transpose and processes up to eight users at a
time per task. Set `threaded=false` to use one task, for example inside an
outer parallel loop. For a single query, `kstep(model, user)` uses less memory.
"""
function kstep(model::Model, users::AbstractVector{<:Integer}; k::Integer=7,
               candidates=nothing, threaded::Bool=true)
    k >= 0 || throw(ArgumentError("k must be nonnegative"))
    nitems = size(model.P, 1) - model.nusers
    rows = _check_batch(model.nusers, nitems, users, candidates)
    n = length(users)
    (k == 0 || rows == 0 || n == 0) && return zeros(rows, n)
    out = Matrix{Float64}(undef, rows, n)
    Pt = sparse(transpose(model.P))
    workers = threaded ? min(Threads.nthreads(), cld(n, _WALK_WIDTH)) : 1
    if workers == 1
        _walk_blocks!(out, model, Pt, users, k, candidates, 1:_WALK_WIDTH:n)
    else
        Threads.@threads for worker in 1:workers
            start = 1 + (worker - 1) * _WALK_WIDTH
            starts = start:workers*_WALK_WIDTH:n
            _walk_blocks!(out, model, Pt, users, k, candidates, starts)
        end
    end
    return out
end
