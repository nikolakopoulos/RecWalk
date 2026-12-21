# RecWalk benchmarks

## C and Julia on Yahoo

On the full Yahoo split, C reduced seven-step scoring time by **9.4% with ten workers** and **2.5% with one** on an Apple M4. [PageRank scoring](#how-the-numerical-library-affects-pagerank-on-macos) took about 0.87 seconds in either language with Accelerate. Both methods matched every candidate score and target rank when using the same numerical library.

The [comparison driver](compare_c.jl) calls both the standalone [C11 implementation](../c/README.md) and the existing Julia package in the same process. See [pages 7–9 of the report](../output/pdf/recwalk-optimizations.pdf#page=7) for the cost of keeping a second sparse orientation and the spread across paired runs.

### Run the comparison

Use a 64-bit Julia installation with its standard ILP64 BLAS and a C11 compiler named `cc` or specified by `CC`. The matched comparison builds a temporary shared library from the C sources. Both languages call the same LAPACK routines through Julia's `libblastrampoline`. The [standalone CMake build](../c/README.md#build-and-run) uses the system LAPACK and has no Julia dependency.

```sh
julia examples/setup.jl
# Smoke test with a partial batch
RECWALK_SAMPLES=1 julia --startup-file=no --project=examples -t 2 benchmark/compare_c.jl 19

# Complete studies. Run separately on an otherwise idle machine.
export RECWALK_SAMPLES=6
RECWALK_BLAS_THREADS=4 julia --startup-file=no --project=examples -t 10 benchmark/compare_c.jl all > parallel.csv
RECWALK_BLAS_THREADS=1 julia --startup-file=no --project=examples -t 1 benchmark/compare_c.jl all > serial.csv
```

The default is 100 users, four timed pairs and one BLAS thread. Set the final argument to a user count or `all` for 7,307 users. The interaction and item matrices always include the full graph. Lines starting with `#` give the environment, median seconds and ratio of medians. Each CSV row records one pair in execution order. Both clocks include output allocation and the C clock includes the call from Julia.

1. Verify the [pinned inputs](../examples/data/README.md). Check that both item readers return identical weights. Materialize each implementation's native CSC and ID arrays before timing. Loading the MAT file, translating index bases, compiling and explicit garbage collection are outside the timed regions.
2. Warm each operation and compare its outputs. Alternate Julia-first and C-first in timed pairs. Check results and free handles outside the timers. Input data, model and factors stay fixed for the scoring trials.
3. Check sparse transition structure and values. Compare scalar paths for user 1 across all 3,312 items. Both batch operations check 100 candidates per user with a `1e-12` absolute tolerance. Require identical target ranks, including misses and pessimistic ties. A separate sparse iteration checks the first 16 users against the C factorization.

### Results on Apple M4

The [serial measurements](results/c-yahoo-m4-t1-b1.csv) use one worker and one BLAS thread. The [parallel measurements](results/c-yahoo-m4-t10-b4.csv) use ten walk workers and four BLAS threads, as in the earlier Julia study. Scalar methods and graph construction stay single-threaded. The host was a 10-core Apple M4 with 16 GiB, macOS 27.2.1, Julia 1.12.6 and Apple Clang 21.0.0. C used `-O3 -ffp-contract=off`. Each time is the median of six timed invocations. Ratios divide the Julia median by the C median, so values above one favor C.

| Operation | Serial Julia | Serial C | Ratio | Parallel Julia | Parallel C | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Model fit (ms) | 11.447 | 9.361 | 1.223 | 10.532 | 8.847 | 1.190 |
| K-step, user 1 (ms) | 6.801 | 4.440 | 1.532 | 6.407 | 4.099 | 1.563 |
| PageRank iteration, user 1 (ms) | 64.923 | 63.885 | 1.016 | 64.531 | 61.681 | 1.046 |
| K-step, all users (s) | 6.760 | 6.591 | 1.026 | 3.137 | 2.841 | 1.104 |
| PageRank setup (s) | 1.118 | 1.120 | 0.999 | 0.768 | 0.643 | 1.195 |
| PageRank, reused factors (s) | 5.956 | 5.990 | 0.994 | 2.709 | 2.673 | 1.013 |

With `alpha=0.005` and seven steps, C cut median batch time by 2.5% with one worker and 9.4% with ten. C finished first in five of six pairs at each setting. For personalized PageRank (`eta=0.7`, block size 256), the scoring medians were within 1.4% of each other. Factorization at four BLAS threads varied substantially. The individual Julia/C ratios ranged from 0.83 to 1.24.

In the OpenBLAS comparison, both implementations returned exactly the same 730,700 candidate scores and 7,307 target ranks for each batch method in every measured pair. The independent iterative PageRank check had maximum absolute error below `5.02e-16` with no rank differences.

The C model keeps both sparse orientations. It uses about 13.89 MiB more resident graph storage on this split. Julia builds a transpose inside each K-step batch. For one user, C starts by scattering only from reachable nodes and computes the final step only for items. Julia's scalar method performs seven full sparse products. The scalar comparison includes these algorithmic differences.

To test a separately built library, set `RECWALK_C_LIBRARY` to the absolute path of the installed `librecwalk.dylib` or `librecwalk.so`. This bypasses the temporary build. Backend and thread controls for that library may differ, so record them separately.

The measured Git blob IDs are `4804b9ab`, `0120bd87` and `cee59bd4` for the Julia model, batch and PageRank sources, `10eba516`, `def613f4` and `e4623a2a` for the C model, walk and solver sources, and `d350ef7c` and `76ecd553` for the Julia bindings and comparison driver. Use `git hash-object` on each file to check the version.

### How the numerical library affects PageRank on macOS

The [standalone macOS build](../c/README.md#build-and-run) links Accelerate. To separate the effect of the numerical library from the choice of language, we ran two additional comparisons with six pairs each on the same M4. The [mixed run](results/c-yahoo-m4-mixed.csv) used Julia with OpenBLAS and the CMake-built C library with Accelerate. The [matched Accelerate run](results/c-yahoo-m4-accelerate.csv) sent both implementations through Julia's ILP64 dispatcher. The [optional driver](accelerate.jl) checks which library actually provides `dgetrf` and `dgetrs` because OpenBLAS can still appear in the configuration as a fallback.

| Julia library | C library | Julia setup (s) | C setup (s) | Julia scoring (s) | C scoring (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| OpenBLAS | OpenBLAS | 0.768 | 0.643 | 2.709 | 2.673 |
| OpenBLAS | Accelerate | 0.676 | 0.388 | 2.842 | 0.978 |
| Accelerate | Accelerate | 0.409 | 0.388 | 0.873 | 0.875 |

The native builds gave a 2.91× ratio for scoring. With Accelerate serving both paths, the medians differed by 0.21%. On this M4, changing the Julia backend cut scoring time from 2.709 to 0.873 seconds across the two matched sessions. K-step uses no LAPACK calls. Variation between the K-step measurements illustrates why one should interpret small differences cautiously.

Candidate scores agreed exactly in both matched configurations. In the mixed run the largest absolute difference was below `7.03e-18`. All 7,307 target ranks agreed across both batch methods in every pair.

For both extra runs we requested four threads via `VECLIB_MAXIMUM_THREADS` before startup. Accelerate chooses its own parallelism, so the thread count printed by Julia does not verify how many cores Accelerate used. The standalone C interface uses 32-bit LAPACK integers. Both matched runs use 64-bit LAPACK integers. These medians come from separate sessions. Compare languages within each matched session.

To repeat the extra measurements, start with the macOS shared library in `build-c` and the examples environment prepared above. The second command group installs AppleAccelerate.jl 0.9.0 in a temporary project. It leaves the RecWalk package and examples dependencies unchanged.

```sh
RECWALK_C_LIBRARY="$PWD/build-c/librecwalk.dylib" VECLIB_MAXIMUM_THREADS=4 \
  RECWALK_BLAS_THREADS=4 RECWALK_SAMPLES=6 \
  julia --startup-file=no --project=examples -t 10 benchmark/compare_c.jl all > mixed.csv

apple_env=$(mktemp -d)
julia --startup-file=no --project="$apple_env" -e 'using Pkg; Pkg.add(name="AppleAccelerate", version="0.9.0")'
JULIA_LOAD_PATH="@:$apple_env:@stdlib" VECLIB_MAXIMUM_THREADS=4 \
  RECWALK_BLAS_THREADS=4 RECWALK_SAMPLES=6 \
  julia --startup-file=no --project=examples -t 10 benchmark/accelerate.jl all > accelerate.csv
```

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
