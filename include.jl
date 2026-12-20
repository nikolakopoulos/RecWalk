# Compatibility for scripts that used include("include.jl") with the Julia 0.6 example.
# New code can use the public API in src/RecWalk.jl directly.
import RecWalk as RW

RecWalk(R, W, α=0.01) = RW.fit(R, W; alpha=α).P
readItemModel(path, m) = RW.read_item_model(path, m)
Single_HR_RR_NDCG(scores, candidates, k) =
    Tuple(RW.ranking_metrics(scores, candidates; topn=k))

function RowStochastic(A, strategy="standard")
    if strategy == "standard"
        return RW.normalize_rows(RW.weights(A))
    elseif strategy == "dmax"
        return RW.item_transition(RW.weights(A))
    end
    throw(ArgumentError("expected standard or dmax"))
end
