using LinearAlgebra
using MAT
using Printf
using RecWalk
using SparseArrays

include("data.jl")

# A smaller evaluation still uses the full training graph.
function yahoo_inputs(limit=nothing)
    dir = yahoo_directory()
    data = matread(joinpath(dir, "yahoo.mat"))
    R = data["TrainSet"]
    nusers, nitems = size(R)
    n = isnothing(limit) ? nusers : limit
    1 <= n <= nusers || throw(ArgumentError("select between 1 and $nusers users"))
    W = read_item_model(joinpath(dir, "example.model"), nitems)
    model = fit(R, W; alpha=0.005)
    candidates = Int.(vcat(transpose(data["Holdout"][1:n]), data["SampledUnwatched"][:, 1:n]))
    return (; R, W, model, candidates)
end

function evaluate(metrics, name, n)
    results = zeros(3, n)
    Threads.@threads for user in 1:n
        results[:, user] .= Tuple(metrics(user))
    end
    # Reduce in user order so the printed results don't depend on the thread count.
    hr, arhr, ndcg = sum(results; dims=2) ./ n
    @printf("%-18s HR=%.6f  ARHR=%.6f  NDCG=%.6f\n", name, hr, arhr, ndcg)
    return (hr=hr, arhr=arhr, ndcg=ndcg)
end

# Batch outputs already follow the candidate order, with the target first.
function evaluate(scores::AbstractMatrix, name)
    evaluate(name, size(scores, 2)) do u
        ranking_metrics(view(scores, :, u), axes(scores, 1))
    end
end

function main(args=ARGS)
    length(args) <= 1 || throw(ArgumentError("usage: yahoo.jl [number_of_users]"))
    limit = isempty(args) ? nothing : parse(Int, only(args))
    (; R, W, model, candidates) = yahoo_inputs(limit)
    users = axes(candidates, 2)
    println("Yahoo: evaluating $(length(users)) of $(size(R, 1)) users at cutoff 10")

    Rt = sparse(transpose(R))
    base = evaluate("Base Item Model", length(users)) do u
        ranking_metrics(transpose(W) * Rt[:, u], view(candidates, :, u))
    end
    walk = evaluate(kstep(model, users; k=7, candidates), "RecWalk K-Step")

    # Yahoo has only 3,312 items. A dense factorization is affordable here.
    solver = PageRankSolver(model; eta=0.7)
    pr = evaluate(pagerank(solver, users; candidates), "RecWalk PR")
    return (; base, walk, pr)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
