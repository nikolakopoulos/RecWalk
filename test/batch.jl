@testset "Batch scoring" begin
    # User 4 is isolated. Item 5 has no interactions but is reachable through W.
    R = [2 0 1 0 0
         0 1 0 1 0
         1 0 0 3 0
         0 0 0 0 0]
    W = [0 2 1 0 0
         0 0 0 0 2
         0 0 0 1 0
         1 0 0 0 0
         0 0 1 0 0]

    # Eleven requests leave a partial block. Repeated users can request
    # different candidates, and repeated item IDs must keep their positions.
    requests = Int32[2, 1, 3, 1, 4, 2, 3, 3, 1, 4, 2]
    users = @view requests[end:-1:1]
    pool = Int32[mod1(i + j, size(R, 2)) for i in 1:4, j in eachindex(users)]
    candidates = @view pool[[4, 1, 4], :]
    item_scores(A) = transpose(A[users, size(R, 1)+1:end])
    selected(S) = [S[candidates[i, j], j] for i in axes(candidates, 1), j in axes(candidates, 2)]

    @testset "Walk lengths and graph boundaries" begin
        for alpha in (0.0, 0.35, 1.0)
            model = fit(R, W; alpha)
            P = Matrix(model.P)
            for k in (0, 1, 2, 3, 4, 7)
                expected = item_scores(P^k)
                @test kstep(model, users; k, threaded=false) ≈ expected
                @test kstep(model, users; k, candidates) ≈ selected(expected)
            end
        end
    end

    model = fit(R, W; alpha=0.35)
    @testset "Reuse buffers across full and partial blocks" begin
        # Odd and even walk lengths swap the two buffers a different number of times.
        ids = repeat(collect(users), 5)
        choices = repeat(candidates, 1, 5)
        for k in (4, 7)
            reference = hcat([kstep(model, u; k) for u in ids]...)
            sampled = [reference[choices[i, j], j] for i in axes(choices, 1), j in eachindex(ids)]
            @test kstep(model, ids; k) ≈ reference
            serial = kstep(model, ids; k, candidates=choices, threaded=false)
            @test serial ≈ sampled
            @test kstep(model, ids; k, candidates=choices) == serial
        end
    end

    @testset "Reusable PageRank solver" begin
        for eta in (0.0, 0.83)
            solver = PageRankSolver(model; eta)
            expected = item_scores((1 - eta) * inv(I - eta * Matrix(model.P)))
            @test pagerank(solver, users; blocksize=9) ≈ expected atol=1e-12
            @test pagerank(solver, users; candidates, blocksize=3) ≈ selected(expected) atol=1e-12
            @test pagerank(solver, 3) ≈ pagerank(model, 3; eta) atol=1e-12
        end
        for alpha in (0.0, 1.0)
            edge = fit(R, W; alpha)
            solver = PageRankSolver(edge)
            @test pagerank(solver, users; blocksize=1) ≈
                  hcat([pagerank(edge, u) for u in users]...) atol=1e-12
        end
        @test iszero(pagerank(PageRankSolver(fit(zero(R), W)), users; candidates))
    end

    @testset "Empty dimensions and invalid inputs" begin
        solver = PageRankSolver(model)
        for (score, source) in ((kstep, model), (pagerank, solver))
            @test size(score(source, Int[])) == (5, 0)
            @test size(score(source, Int[]; candidates=zeros(Int, 3, 0))) == (3, 0)
            @test size(score(source, [1, 2]; candidates=zeros(Int, 0, 2))) == (0, 2)
            @test_throws ArgumentError score(source, [1, 0])
            @test_throws ArgumentError score(source, [5])
            @test_throws ArgumentError score(source, [1, 2]; candidates=[1 0])
            @test_throws ArgumentError score(source, [1, 2]; candidates=[6 1])
            @test_throws ArgumentError score(source, [1, 2]; candidates=[1.0 2.0])
            @test_throws DimensionMismatch score(source, [1, 2]; candidates=ones(Int, 2, 1))
        end
        @test_throws ArgumentError kstep(model, users; k=-1)
        @test_throws ArgumentError pagerank(solver, 0)
        @test_throws ArgumentError pagerank(solver, users; blocksize=0)
        for eta in (-0.1, 1.0, NaN)
            @test_throws ArgumentError PageRankSolver(model; eta)
        end
    end
end
