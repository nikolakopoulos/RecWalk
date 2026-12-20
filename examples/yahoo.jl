using LinearAlgebra
using MAT
using Printf
using RecWalk
using SparseArrays

include("data.jl")

# For the complete Yahoo split, reuse one factorization for every user.
# In (I - eta P') x = (1 - eta) e_u, the user block is diagonal, so
# eliminating it leaves a system of just 3312 items. This dense solve is
# specific to the small example. For large catalogues use pagerank instead.
function yahoo_pagerank(model, n; eta=0.7)
    P = model.P
    users = 1:model.nusers
    items = model.nusers+1:size(P, 1)
    d = 1 .- eta .* diag(P)[users]
    B = Diagonal(eta ./ d) * P[users, items]
    S = I - eta * (P[items, items] + P[items, users] * B)
    factors = lu!(Matrix(S))
    rhs = Matrix(transpose(B[1:n, :]))
    rhs .*= 1 - eta
    return ldiv!(transpose(factors), rhs)
end

function evaluate(score, name, candidates; topn=10)
    n = size(candidates, 2)
    results = zeros(3, n)
    Threads.@threads for user in 1:n
        metrics = ranking_metrics(score(user), view(candidates, :, user); topn)
        results[:, user] .= Tuple(metrics)
    end
    # Reduce in user order so the printed results don't depend on the thread count.
    hr, arhr, ndcg = sum(results; dims=2) ./ n
    @printf("%-18s HR=%.6f  ARHR=%.6f  NDCG=%.6f\n", name, hr, arhr, ndcg)
    return (hr=hr, arhr=arhr, ndcg=ndcg)
end

function main(args=ARGS)
    length(args) <= 1 || throw(ArgumentError("usage: yahoo.jl [number_of_users]"))
    dir = yahoo_directory()
    data = matread(joinpath(dir, "yahoo.mat"))
    R = data["TrainSet"]
    nusers, nitems = size(R)
    n = isempty(args) ? nusers : parse(Int, only(args))
    1 <= n <= nusers || throw(ArgumentError("select between 1 and $nusers users"))

    W = read_item_model(joinpath(dir, "example.model"), nitems)
    model = fit(R, W; alpha=0.005)
    candidates = vcat(transpose(data["Holdout"][1:n]), data["SampledUnwatched"][:, 1:n])
    println("Yahoo: evaluating $n of $nusers users at cutoff 10")
    Rt = sparse(transpose(R))
    base = evaluate(u -> transpose(W) * Rt[:, u], "Base Item Model", candidates)
    walk = evaluate(u -> kstep(model, u; k=7), "RecWalk K-Step", candidates)
    if n == nusers
        scores = yahoo_pagerank(model, n; eta=0.7)
        pr = evaluate(u -> view(scores, :, u), "RecWalk PR", candidates)
    else
        pr = evaluate(u -> pagerank(model, u; eta=0.7), "RecWalk PR", candidates)
    end
    return (base=base, walk=walk, pr=pr)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
