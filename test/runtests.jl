using LinearAlgebra
using RecWalk
using SparseArrays
using Test

@testset "Transition probabilities" begin
    R = [1 0 1; 0 0 1]
    W = [0.0 2 0; 1 0 0; 0 0 0]
    model = fit(R, W; alpha=0.2)
    @test issparse(model.P)
    # Item 2 cannot cross the graph, so its cross-graph probability stays put.
    @test model.P ≈ [0.8 0   0.1 0   0.1
                     0   0.8 0   0   0.2
                     0.2 0   0   0.8 0
                     0   0   0.4 0.6 0
                     0.1 0.1 0   0   0.8]
    @test fit(sparse(R), sparse(W); alpha=0.2).P == model.P
    @test fit(zeros(2, 3), zeros(3, 3)).P == I
    @test fit(R, W; alpha=0).P[3:5, 3:5] ≈ [0 1 0; 0.5 0.5 0; 0 0 1]
    @test fit([2 1; 0 0], zeros(2, 2); alpha=1).P ≈ [0 0 2/3 1/3; 0 1 0 0; 1 0 0 0; 1 0 0 0]

    @test_throws ArgumentError fit(R, W; alpha=1.01)
    @test_throws ArgumentError fit(R, -W)
    @test_throws ArgumentError fit([NaN 0 1], W)
    @test_throws DimensionMismatch fit(R, zeros(2, 2))
end

@testset "Weight range and explicit sparse zeros" begin
    tiny, large = nextfloat(0.0), floatmax(Float64)
    R = sparse([1, 2], [1, 2], [tiny, 0.0], 2, 2)
    W = [0.0 tiny; 0.0 0.0]
    @test fit(R, W).P == fit([1 0; 0 0], [0 1; 0 0]).P
    @test nnz(R) == 2  # Normalization must leave the caller's matrix intact.
    @test_throws ArgumentError fit([large large], W)
    @test_throws ArgumentError fit([large 0; large 0], W)
    @test_throws ArgumentError fit(R, [large large; 0 0])
end

@testset "RecWalk scores against dense reference" begin
    model = fit([1 1 0; 1 0 1], [0 2 0; 1 0 2; 0 3 0]; alpha=0.3)
    P = Matrix(model.P)
    for u in 1:2
        for k in (0, 1, 2, 7)
            @test kstep(model, u; k) ≈ (P^k)[u, 3:end]
        end
        for eta in (0.0, 0.5, 0.7, 0.9)
            pr = (1 - eta) * inv(I - eta * P)
            @test pagerank(model, u; eta) ≈ pr[u, 3:end] atol=1e-12
        end
    end
    @test_throws ArgumentError kstep(model, 3)
    @test_throws ArgumentError kstep(model, 1; k=-1)
    @test_throws ArgumentError pagerank(model, 1; eta=1)
    @test_throws ErrorException pagerank(model, 1; maxiter=1)
end

@testset "Item model format" begin
    mktempdir() do dir
        path = joinpath(dir, "weights.model")
        write(path, "2 0.5 4 0.25\n\n 1 1.0\t1 0.5\n")
        @test read_item_model(path, 4) == [0 0.5 0 0.25; 0 0 0 0; 1.5 0 0 0; 0 0 0 0]
        write(path, "")
        @test read_item_model(path, 2) == spzeros(2, 2)
        for line in ("1", "0 1", "3 1", "a 1", "1 -1", "1 Inf", "1 NaN", "\n\n1 1",
                     "1 1e308 1 1e308")
            write(path, line)
            @test_throws ArgumentError read_item_model(path, 2)
        end
    end
end

@testset "Sampled ranking and pessimistic ties" begin
    scores = [0.2, 0.8, 0.2, 1.0]
    @test ranking_metrics(scores, [2, 3, 1]) == (hr=1.0, rr=1.0, ndcg=1.0)
    @test ranking_metrics(scores, [1, 2, 3]; topn=3) == (hr=1.0, rr=1/3, ndcg=0.5)
    @test ranking_metrics(scores, [1, 2, 3]; topn=2) == (hr=0.0, rr=0.0, ndcg=0.0)
    @test_throws ArgumentError ranking_metrics(scores, Int[])
    @test_throws ArgumentError ranking_metrics([NaN, 1.0], [1, 2])
    @test_throws ArgumentError ranking_metrics([1.0, Inf], [1, 2])
end

include("batch.jl")

module LegacyExample
using Test
include("../include.jl")

@testset "Original helper names" begin
    @test RecWalk([1 1], zeros(2, 2), 0.1) ≈ [0.9 0.05 0.05; 0.1 0.9 0; 0.1 0 0.9]
    @test RowStochastic([2 1; 0 0]) ≈ [2/3 1/3; 0 0]
    @test RowStochastic([0 2; 0 0], "dmax") == [0 1; 0 1]
    @test Single_HR_RR_NDCG([0.0, 1.0], [2, 1], 1) == (1, 1, 1)
end
end
