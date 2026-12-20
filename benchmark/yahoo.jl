include(joinpath(@__DIR__, "..", "examples", "yahoo.jl"))

# Match the example's original threaded evaluation, collecting only the
# requested candidates so both implementations return the same matrix.
function scalar_scores(score, users, candidates)
    result = Matrix{Float64}(undef, size(candidates))
    Threads.@threads for j in eachindex(users)
        scores = score(users[j])
        for i in axes(candidates, 1)
            result[i, j] = scores[candidates[i, j]]
        end
    end
    return result
end

function sample_median(values)
    sort!(values)
    n = length(values)
    return (values[(n + 1) ÷ 2] + values[(n + 2) ÷ 2]) / 2
end

function measure(f, name, nusers, samples)
    f()  # Warm up the same workload before starting the clock.
    seconds, allocated = Float64[], Int[]
    for i in 1:samples
        GC.gc()
        trial = @timed f()
        push!(seconds, trial.time)
        push!(allocated, trial.bytes)
        # Keep only the last result for verification or reuse.
        if i == samples
            @printf("%s,%d,%d,%.6f,%.1f\n", name, nusers, samples,
                    sample_median(seconds), sample_median(allocated))
            return trial.value
        end
    end
end

# Include ties and check even those targets outside the example's top 10.
target_rank(scores) = count(>=(first(scores)), scores)

function verify_scores(name, reference, batch)
    size(batch) == size(reference) || error("$name returned the wrong dimensions")
    max_error = maximum(eachindex(reference, batch)) do i
        abs(reference[i] - batch[i])
    end
    max_error <= 1e-12 || error("$name maximum absolute error was $max_error")
    for j in axes(reference, 2)
        target_rank(view(reference, :, j)) == target_rank(view(batch, :, j)) ||
            error("$name changed the target rank for Yahoo user $j")
    end
    @printf("# %s matched %d target ranks, maximum absolute error %.3g\n",
            name, size(reference, 2), max_error)
end

function benchmark_yahoo(args=ARGS)
    length(args) <= 1 || throw(ArgumentError("usage: yahoo.jl [N|all]"))
    limit = isempty(args) ? 100 : only(args) == "all" ? nothing : parse(Int, only(args))
    samples = parse(Int, get(ENV, "RECWALK_SAMPLES", "3"))
    samples > 0 || throw(ArgumentError("RECWALK_SAMPLES must be positive"))
    (; model, candidates) = yahoo_inputs(limit)
    users = collect(axes(candidates, 2))
    n = length(users)

    println("# Julia ", VERSION, " | ", Sys.CPU_NAME, " | threads=", Threads.nthreads(),
            " | BLAS=", BLAS.get_config(), " | BLAS threads=", BLAS.get_num_threads())
    println("operation,users,samples,median_seconds,median_bytes")
    scalar = measure("kstep_scalar_threads", n, samples) do
        scalar_scores(u -> kstep(model, u; k=7), users, candidates)
    end
    batch = measure("kstep_batch", n, samples) do
        kstep(model, users; k=7, candidates)
    end
    verify_scores("kstep", scalar, batch)

    solver = measure("pagerank_setup", 0, samples) do
        PageRankSolver(model; eta=0.7)
    end
    scores = measure("pagerank_batch", n, samples) do
        pagerank(solver, users; candidates, blocksize=256)
    end
    subset = 1:min(n, 16)
    sparse_scores = scalar_scores(u -> pagerank(model, u; eta=0.7),
                                  users[subset], view(candidates, :, subset))
    verify_scores("pagerank", sparse_scores, view(scores, :, subset))
end

if abspath(PROGRAM_FILE) == @__FILE__
    benchmark_yahoo()
end
