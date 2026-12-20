using BenchmarkTools, Printf, RecWalk, SparseArrays

# Fixed degrees isolate the effect of changing the number of nodes. Generate
# indices directly to avoid allocating dense fixtures or depending on RNGs.
function fixture(nitems)
    nusers = 2 * nitems
    users = repeat(1:nusers; inner=20)
    history = [mod1(37u + 11j, nitems) for u in 1:nusers for j in 1:20]
    R = sparse(users, history, ones(length(users)), nusers, nitems)

    source = repeat(1:nitems; inner=10)
    target = [mod1(i + j, nitems) for i in 1:nitems for j in 1:10]
    W = sparse(source, target, repeat(1.0 ./ (1:10), nitems), nitems, nitems)
    return R, W
end

function benchmarks(; smoke=false)
    println("# Julia ", VERSION, " | ", Sys.CPU_NAME, " | threads=", Threads.nthreads())
    println("users,items,transitions,operation,samples,median_ms,bytes,allocations")
    for n in (smoke ? (128,) : (500, 2_000, 8_000))
        R, W = fixture(n)
        model = fit(R, W; alpha=0.005)
        cases = (
            ("fit", @benchmarkable fit($R, $W; alpha=0.005)),
            ("kstep", @benchmarkable kstep($model, 1; k=7)),
            ("pagerank", @benchmarkable pagerank($model, 1; eta=0.7)),
        )
        for (operation, case) in cases
            trial = run(case; evals=1, samples=smoke ? 2 : 30, seconds=smoke ? 0.5 : 5.0)
            estimate = median(trial)
            @printf("%d,%d,%d,%s,%d,%.6f,%d,%d\n", size(R, 1), n, nnz(model.P),
                    operation, length(trial), estimate.time / 1e6, estimate.memory, estimate.allocs)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) || ARGS == ["--smoke"] || error("usage: benchmarks.jl [--smoke]")
    benchmarks(; smoke=!isempty(ARGS))
end
