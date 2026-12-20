# Sparse scaling benchmarks

The suite measures model construction and single-user scoring separately from input generation, package loading and Yahoo I/O. [BenchmarkTools](https://github.com/JuliaCI/BenchmarkTools.jl) is isolated in this directory's environment.

From the repository root, run

```sh
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=benchmark -t 1 benchmark/benchmarks.jl
```

Use `--smoke` for a quick execution check. Each row reports the fixture size, nonzero transition count, operation, number of samples, median milliseconds, allocated bytes and allocation count. A comment records the Julia version, CPU and Julia thread count.

The deterministic fixtures use 500, 2,000 and 8,000 items with twice as many users, 20 interactions per user and 10 outgoing links per item. Measurements use `alpha=0.005`, a fixed seven-step walk and PageRank with `eta=0.7`. The full run measures up to 30 samples or five seconds per case. Compare runs on the same machine and Julia version, keeping background load and thread counts similar. CI checks that the suite executes and imposes no wall-clock thresholds.
