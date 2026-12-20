using Test
include("../../examples/yahoo.jl")

@testset "Yahoo inputs" begin
    W = read_item_model(joinpath(yahoo_directory(), "example.model"), 3312)
    @test size(W) == (3312, 3312)
    @test nnz(W) == 99266
    @test W[1, 30] == 0.049067
    mktempdir() do dir
        withenv("RECWALK_YAHOO_DIR" => dir) do
            @test_throws ArgumentError yahoo_directory()
            write(joinpath(dir, "yahoo.mat"), "wrong split")
            @test_throws ArgumentError yahoo_directory()
        end
    end
end

@testset "Batch PageRank matches the sparse solver" begin
    model = fit([1 1 0; 1 0 1; 0 0 0], [0 1 0; 1 0 2; 0 3 0]; alpha=0.3)
    scores = pagerank(PageRankSolver(model), 1:3; blocksize=2)
    for u in 1:3
        @test scores[:, u] ≈ pagerank(model, u) atol=1e-12
    end
end

@testset "Yahoo example, first 100 users" begin
    results = main(["100"])
    @test results.base.hr == 0.84
    @test results.walk.hr == 0.86
    @test results.pr.hr == 0.87
    @test results.base.arhr ≈ 0.591853 atol=1e-6
    @test results.walk.arhr ≈ 0.618980 atol=1e-6
    @test results.pr.arhr ≈ 0.624690 atol=1e-6
    @test results.base.ndcg ≈ 0.651430 atol=1e-6
    @test results.walk.ndcg ≈ 0.676351 atol=1e-6
    @test results.pr.ndcg ≈ 0.682827 atol=1e-6
end

if "--full" in ARGS
    @testset "Yahoo full split and batch solver" begin
        results = main(String[])
        for (scores, expected) in (
            (results.base, [0.872862, 0.591784, 0.659665]),
            (results.walk, [0.891337, 0.610782, 0.678634]),
            (results.pr,   [0.892021, 0.609711, 0.677918]),
        )
            @test collect(scores) ≈ expected atol=1e-6
        end
    end
end
