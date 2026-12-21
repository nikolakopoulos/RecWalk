using Random, RecWalk, SparseArrays, Test

include(joinpath(@__DIR__, "..", "benchmark", "c_api.jl"))
const C = RecWalkC

@testset "C and Julia item readers" begin
    mktemp() do path, file
        write(file, "4 0.25 2 1 4 0.5\n\n 1 1e-3\t3 0.5")
        close(file)
        @test C.read_items(path, 4) == read_item_model(path, 4)
        write(path, "1 5e-324")
        @test C.read_items(path, 4)[1, 1] == read_item_model(path, 4)[1, 1] == nextfloat(0.0)
        for weight in ("1e-400", "-1e-400")
            write(path, "1 $weight")
            @test_throws ArgumentError read_item_model(path, 4)
            @test_throws ErrorException C.read_items(path, 4)
        end
    end
end

@testset "C and Julia RecWalk" begin
    @testset "seed $seed" for seed in 1:16
        rng = MersenneTwister(seed)
        n, m = rand(rng, 2:9), rand(rng, 3:11)
        # Leave a user isolated and an item reachable only through W.
        R = sparse(rand(rng, 1:n-1, 3n), rand(rng, 1:m-1, 3n), rand(rng, 3n), n, m)
        W = sprand(rng, m, m, 0.35)
        W[1, m] = 1
        seed == 1 && (R = spzeros(n, m))
        seed == 2 && (W = spzeros(m, m))
        alpha = (rand(rng), 0.005, 1.0, 0.0)[mod1(seed, 4)]
        eta = (0.7, 0.85, 0.0)[mod1(seed, 3)]

        # Cover all eight tail sizes and repeat users with different requests.
        count = 16 + seed % 8
        users = vcat(n:-1:1, rand(rng, 1:n, count - n))
        pool = rand(rng, 1:m, 4, count)
        candidates = pool[[4, 2, 1, 4], :]
        ids, choices = Csize_t.(users .- 1), Csize_t.(candidates .- 1)
        model = fit(R, W; alpha)
        c = C.fit(C.Input(R), C.Input(W), alpha)
        try
            @test C.transition(c) ≈ model.P atol=1e-12 rtol=0
            @test C.batch(c, Csize_t[], C_NULL, m, 7, 2) == kstep(model, Int[])
            for k in (0, 1, 2, 3, 4, 7)
                for u in 1:n
                    @test C.kstep(c, u - 1, m, k) ≈ kstep(model, u; k) atol=1e-12 rtol=0
                end
                full = kstep(model, users; k, threaded=false)
                selected = kstep(model, users; k, candidates)
                @test C.batch(c, ids, C_NULL, m, k, 1) ≈ full atol=1e-12 rtol=0
                @test C.batch(c, ids, choices, 4, k, 2) ≈ selected atol=1e-12 rtol=0
            end

            for u in 1:n
                @test C.pagerank(c, u - 1, m, eta) ≈ pagerank(model, u; eta) atol=1e-12 rtol=0
            end
            solver = PageRankSolver(model; eta)
            s = C.solver(c, eta)
            try
                full = pagerank(solver, users; blocksize=7)
                selected = pagerank(solver, users; candidates, blocksize=5)
                @test C.solve(s, ids, C_NULL, m, 7) ≈ full atol=1e-12 rtol=0
                @test C.solve(s, ids, choices, 4, 5) ≈ selected atol=1e-12 rtol=0
                @test C.solve(s, Csize_t[], C_NULL, m, 1) == pagerank(solver, Int[])
            finally
                C.free_solver(s)
            end
        finally
            C.free_model(c)
        end
    end
end
