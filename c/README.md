# RecWalk in C11

This standalone library implements the same [RecWalk equations](../docs/method.md) as the Julia package. It supports K-step walks, personalized PageRank by sparse iteration or reusable factorization, per-request candidate lists and pessimistic target ranking. The C library and its tests run without Julia.

[Public header](include/recwalk.h) · [Example](examples/quickstart.c) · [C and Julia benchmarks](../benchmark/README.md#c-and-julia-on-yahoo) · [Technical report](../output/pdf/recwalk-optimizations.pdf#page=7)

## Build and run

Use a C11 compiler, CMake 3.22 or later, POSIX threads and double-precision LAPACK with 32-bit integers. On macOS use current Xcode Command Line Tools and Accelerate. On Ubuntu or Debian install `build-essential cmake libopenblas-dev`. Run from the repository root.

```sh
cmake -S c -B build-c -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build-c --parallel
ctest --test-dir build-c --output-on-failure
./build-c/recwalk_example
```

The example starts user 0 at item 0 with probability 0.2 on the first step. Item 0 then moves to item 1 with probability 0.8. The other unseen item cannot be reached in two steps.

```text
Unseen scores: 0.16, 0.00
Rank of target: 1
```

Omit `-DBUILD_SHARED_LIBS=ON` in a fresh build directory for a static library. To install locally and test the [downstream CMake project](tests/consumer/CMakeLists.txt), run

```sh
cmake --install build-c --prefix "$PWD/build-c/prefix"
cmake -S c/tests/consumer -B build-consumer -DCMAKE_PREFIX_PATH="$PWD/build-c/prefix"
cmake --build build-consumer
ctest --test-dir build-consumer --output-on-failure
```

In a CMake project, use `find_package(RecWalk 0.1 CONFIG REQUIRED)` and link your executable with `target_link_libraries(myapp PRIVATE RecWalk::recwalk)`. Include `<recwalk.h>` in your C source.

## Data and ownership

**In-memory user and item IDs are zero-based.** The Julia API and original item model text use one-based IDs. Both implementations put users before items in the transition matrix.

- Supply two `rw_csc` matrices in compressed sparse column order. `R` is users × items and `W` is items × items. In `W`, rows are sources and columns are destinations. Weights are finite and nonnegative. The sums used for normalization must fit in a `double`.
- A column `j` occupies the half-open range `[ptr[j], ptr[j+1])`. The `cols+1` offsets start at zero and end at `nnz`. Row indices increase strictly within each column. Combine duplicate entries before calling `rw_fit`. Explicit zeros are fine.
- `rw_read_item_model` reads the original text format with one row per line and whitespace-separated pairs of item ID and weight. It sums repeated entries and accepts blank or omitted trailing rows. Pass the borrowed `rw_item_view` to `rw_fit` and then free the reader with `rw_item_model_free`.
- A successful `rw_fit` owns both orientations of the transition graph. Release or reuse the input arrays after fitting. `rw_transition` borrows the model's CSC storage. Release the model with `rw_model_free`. A solver created by `rw_solver_create` owns its own factors and can outlive the model. Release it with `rw_solver_free`.
- Check each `rw_status` before reading results. `rw_strerror` describes errors. A failed constructor clears its output handle. All destructors accept `NULL`. Models and factors are read-only during scoring. Concurrent callers must use separate output buffers and wait for all calls to finish before freeing shared objects.

## Choose a scoring path

| C function | Julia counterpart | Use |
| --- | --- | --- |
| `rw_fit` | `fit` | Construct the model. Supply `alpha` in [0, 1]. |
| `rw_kstep` | `kstep(model, user)` | Score the full catalog for one user. Step zero gives all-zero item scores. |
| `rw_kstep_batch` | `kstep(model, users)` | Share sparse traversal across eight requests per block. Set `workers=1` for serial execution. |
| `rw_pagerank` | `pagerank(model, user)` | Iterate at `0 ≤ eta < 1`. A positive tolerance bounds the full-vector L1 error. The iteration cap returns `RW_NO_CONVERGENCE` if needed. |
| `rw_solver_create` and `rw_solve` | `PageRankSolver` and `pagerank(solver, users)` | Factor the dense item system once for this model and `eta`. Use a positive solve block size such as 256. |
| `rw_ranking_metrics` | `ranking_metrics` | Rank the first candidate against the list. Ties count against the target. Return the rank, hit, reciprocal rank and NDCG at the chosen cutoff. |

Scalar scorers fill a caller-owned array of `rw_items(model)` doubles. For a batch of `count` requests, allocate `rows * count` doubles. Entry `scores[j * rows + i]` is row `i` of request `j`. Pass `candidates=NULL` and `rows=rw_items(model)` for the full catalog. Otherwise put the item ID for that position in `candidates[j * rows + i]`. Repeated users and items retain their order. Arrays must have the advertised lengths and output buffers must be disjoint from all inputs.

For a large catalog use sparse PageRank. Dense factorization requires approximately `8 × items²` bytes for the factors and cubic setup work. Candidate selection reduces output storage but still requires a full solve per user. A K-step candidate query restricts only the last multiplication to requested destinations.

## Verify against Julia

The [native tests](tests/test_recwalk.c) include a hand-normalized graph and a separate geometric series for PageRank. The [cross-language suite](../test/c_api.jl) checks 16 seeded fixtures with repeated IDs, empty batches, partial blocks, isolated nodes and extreme mixing probabilities. To check the shared library you just built, use Julia 1.10 or later.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
lib="$PWD/build-c/librecwalk.$(julia -e 'using Libdl; print(Libdl.dlext)')"
RECWALK_C_LIBRARY="$lib" julia --project=. -t 2 test/c_api.jl
```

Without the environment override, the comparison builds a temporary copy of the same C sources against Julia's LAPACK dispatcher. The [benchmark guide](../benchmark/README.md#c-and-julia-on-yahoo) explains how to compare timings with both languages using the same numerical backend.
