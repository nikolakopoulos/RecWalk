# RecWalk benchmarks

## Yahoo batch scoring

Run [the Yahoo benchmark](yahoo.jl) from the repository root using the examples environment. It uses the [verified Yahoo split and SLIM model](../examples/data/README.md) and the same model construction as [the example](../examples/yahoo.jl).

```sh
julia examples/setup.jl
julia --project=examples -t 4 benchmark/yahoo.jl
julia --project=examples -t 4 benchmark/yahoo.jl 512
RECWALK_SAMPLES=5 julia --project=examples -t 4 benchmark/yahoo.jl all
```

The default selects the first 100 users. Supply a positive user count up to 7,307 or `all` for the full split. Every run fits the entire training graph with `alpha=0.005`. Each user has one target and 99 sampled alternatives.

* **K-step** compares threaded scalar calls with a batch call for `k=7`. Both return the same shape of candidate scores. The script checks every score and each target's exact rank, including ranks below the top 10. Ties count against the target.
* **PageRank** times construction of `PageRankSolver` with `eta=0.7` separately from scoring with the reusable solver in blocks of 256 users. The setup row has zero scored users. An untimed check compares scores and ranks for the first 16 users (or fewer on smaller runs) with sparse iteration. Both checks require absolute score errors at most `1e-12`.

Each operation runs once to warm up, followed by three timed samples by default. Set `RECWALK_SAMPLES` to a positive integer to change the count. The CSV rows give median elapsed seconds and median bytes allocated by Julia per invocation. Allocations include returned scores and exclude data loading, fitting, explicit garbage collection before each sample and verification. Peak memory may differ from cumulative allocation. Keep Julia and BLAS thread counts fixed when comparing results. The header records both counts, the CPU, Julia version and BLAS configuration.

### Example measurements

These measurements used the full Yahoo split on one Apple M4 with Julia 1.12.6, 10 Julia threads and four OpenBLAS threads. Each figure is the median of three timed runs after warm-up. Run `julia --project=examples -t 10 benchmark/yahoo.jl all` to repeat the comparison and check the thread counts in the header.

| Operation | Seconds | Allocated MiB |
| --- | ---: | ---: |
| K-step, threaded single-user calls | 17.431 | 1,576.8 |
| K-step, batched including sparse transpose | 3.022 | 32.6 |
| PageRank, one-time factorization | 0.672 | 96.0 |
| PageRank, batched with existing factors | 2.692 | 12.5 |

On this run the K-step methods agreed exactly on all 730,700 sampled scores and all 7,307 target ranks. The PageRank comparison with sparse iteration agreed on all 16 checked ranks with maximum absolute error below `1e-15`. Use these results as an example of the comparison. Performance depends on the graph, request size, hardware and thread settings.

## Sparse scaling benchmarks

The suite measures model construction and single-user scoring separately from input generation, package loading and Yahoo I/O. [BenchmarkTools](https://github.com/JuliaCI/BenchmarkTools.jl) is isolated in this directory's environment.

From the repository root, run

```sh
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=benchmark -t 1 benchmark/benchmarks.jl
```

Use `--smoke` for a quick execution check. Each row reports the fixture size, nonzero transition count, operation, number of samples, median milliseconds, allocated bytes and allocation count. A comment records the Julia version, CPU and Julia thread count.

The deterministic fixtures use 500, 2,000 and 8,000 items with twice as many users, 20 interactions per user and 10 outgoing links per item. Measurements use `alpha=0.005`, a fixed seven-step walk and PageRank with `eta=0.7`. The full run measures up to 30 samples or five seconds per case. Compare runs on the same machine and Julia version, keeping background load and thread counts similar. CI checks that the suite executes and imposes no wall-clock thresholds.
