# Compare the public scoring paths on the same inputs and BLAS implementation.
include(joinpath(@__DIR__, "..", "examples", "yahoo.jl"))
include("c_api.jl")
const C = RecWalkC

function check_scores(a, b; ranks=false)
    size(a) == size(b) || error("output shape mismatch")
    worst = maximum(i -> abs(a[i] - b[i]), eachindex(a, b))
    worst <= 1e-12 || error("maximum absolute error $worst exceeds 1e-12")
    if ranks
        # A target ties pessimistically, even for ranks beyond the cutoff.
        for j in axes(a, 2)
            ra = count(>=(a[1, j]), view(a, :, j))
            rb = count(>=(b[1, j]), view(b, :, j))
            ra == rb || error("target rank for user $j differs ($ra vs $rb)")
        end
    end
    return worst
end

function check_transition(model, cmodel)
    p, q = model.P, C.transition(cmodel)
    size(p) == size(q) && p.colptr == q.colptr && rowvals(p) == rowvals(q) ||
        error("transition graph mismatch")
    return check_scores(nonzeros(p), nonzeros(q))
end

function median_time(t)
    values = sort(t)
    n = length(t)
    return (values[(n+1)÷2] + values[(n+2)÷2]) / 2
end

# Specialize on each operation. Collection, validation and destruction
# happen outside the interval, while both result allocations are timed.
@noinline function timed_call(f::F) where F
    GC.gc()
    start = time_ns()
    result = f()
    return (time_ns() - start) * 1e-9, result
end

function compare(name, requests, samples, jf, cf; verify=check_scores, release=identity, ranks=0)
    jt, ct = Float64[], Float64[]
    for trial in 0:samples
        # Trial zero warms both implementations and must pass before timing.
        julia_first = isodd(trial)
        if julia_first
            tj, j = timed_call(jf)
            tc, c = timed_call(cf)
        else
            tc, c = timed_call(cf)
            tj, j = timed_call(jf)
        end
        err = try
            verify(j, c)
        finally
            release(c)
        end
        iszero(trial) && continue
        push!(jt, tj)
        push!(ct, tc)
        println(join((name, requests, trial, julia_first ? "julia" : "c",
                      tj, tc, err, ranks), ','))
        flush(stdout)
    end
    j, c = median_time(jt), median_time(ct)
    @printf("# %-20s julia=%.9f c=%.9f ratio=%.4f\n", name, j, c, j/c)
end

function compare_queries(model, cmodel, candidates, samples)
    rows, count = size(candidates)
    users = collect(1:count)
    ids = Csize_t.(users .- 1)
    items = Csize_t.(candidates .- 1)
    nitems = size(model.P, 1) - model.nusers
    workers = Threads.nthreads()
    compare("kstep_scalar", 1, samples,
            () -> kstep(model, 1; k=7),
            () -> C.kstep(cmodel, 0, nitems, 7))
    compare("pagerank_iterative", 1, samples,
            () -> pagerank(model, 1; eta=0.7),
            () -> C.pagerank(cmodel, 0, nitems, 0.7))

    check_batch = (a, b) -> check_scores(a, b; ranks=true)
    compare("kstep_batch", count, samples,
            () -> kstep(model, users; k=7, candidates),
            () -> C.batch(cmodel, ids, items, rows, 7, workers);
            verify=check_batch, ranks=count)

    function check_factors(a, b)
        return check_scores(pagerank(a, 1), C.solve(b, Csize_t[0], C_NULL, nitems, 1)[:, 1])
    end
    compare("pagerank_setup", 0, samples,
            () -> PageRankSolver(model; eta=0.7),
            () -> C.solver(cmodel, 0.7);
            verify=check_factors, release=C.free_solver)

    solver = PageRankSolver(model; eta=0.7)
    cs = C.solver(cmodel, 0.7)
    try
        compare("pagerank_batch", count, samples,
                () -> pagerank(solver, users; candidates, blocksize=256),
                () -> C.solve(cs, ids, items, rows, 256);
                verify=check_batch, ranks=count)
        # Independent check against sparse iteration, outside timing.
        subset = 1:min(16, count)
        direct = C.solve(cs, ids[subset], items[:, subset], rows, 256)
        sparse_scores = hcat([pagerank(model, j)[candidates[:, j]] for j in subset]...)
        err = check_batch(sparse_scores, direct)
        println("# sparse PageRank reference users=$(length(subset)) max_abs_error=$err")
    finally
        C.free_solver(cs)
    end
end

function compare_yahoo(args)
    length(args) <= 1 || error("usage: compare_c.jl [N|all]")
    samples = parse(Int, get(ENV, "RECWALK_SAMPLES", "4"))
    threads = parse(Int, get(ENV, "RECWALK_BLAS_THREADS", "1"))
    samples > 0 && threads > 0 || error("samples and BLAS threads must be positive")
    BLAS.set_num_threads(threads)
    BLAS.get_num_threads() == threads || error("could not set BLAS thread count")
    limit = isempty(args) ? 100 : only(args) == "all" ? nothing : parse(Int, only(args))
    (; R, W, model, candidates) = yahoo_inputs(limit)
    wfile = joinpath(yahoo_directory(), "example.model")
    C.read_items(wfile, size(W, 1)) == W || error("item model reader mismatch")
    r, w = C.Input(R), C.Input(W)

    println("# Julia ", VERSION, " | ", Sys.KERNEL, " ", Sys.ARCH, " | CPU=", Sys.CPU_NAME,
            " | workers=", Threads.nthreads(), " | BLAS=", BLAS.get_config(),
            " | BLAS threads=", BLAS.get_num_threads())
    if haskey(ENV, "RECWALK_C_LIBRARY")
        println("# External C library, check backend and thread settings independently")
    else
        println("# ", first(split(read(`$(C.cc) --version`, String), '\n')), " | ", join(C.flags, ' '))
    end
    println("# users=$(size(R,1)) items=$(size(R,2)) interactions=$(nnz(R)) transitions=$(nnz(model.P))",
            " candidates=$(size(candidates,1)) alpha=0.005 k=7 eta=0.7 blocksize=256")
    println("operation,requests,sample,first,julia_seconds,c_seconds,max_abs_error,ranks_checked")
    compare("fit", 0, samples, () -> fit(R, W; alpha=0.005), () -> C.fit(r, w, 0.005);
            verify=check_transition, release=C.free_model)
    cmodel = C.fit(r, w, 0.005)
    try
        compare_queries(model, cmodel, candidates, samples)
    finally
        C.free_model(cmodel)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    compare_yahoo(ARGS)
end
