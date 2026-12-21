# RecWalk

**Nearly uncoupled random walks for top-N recommendation** · [Julia 1.10+](#julia) · [C11](#c11) · [MIT](LICENSE)

[WSDM 2019 paper](https://nikolako.net/papers/ACM_WSDM2019_RecWalk.pdf) · [Method](docs/method.md) · [API](#api) · [Yahoo results](#reproduce-the-yahoo-example) · [Benchmarks](#tests-and-benchmarks) · [Technical report](output/pdf/recwalk-optimizations.pdf) · [Cite](#citation)

RecWalk turns an item-to-item model into a personalized recommender. A walk starts at a user, visits items from their history and follows links to related items. A small crossing probability `alpha` lets the walk explore related items for several steps before returning to users.

Both the [Julia package](src/RecWalk.jl) and the [standalone C11 library](c/README.md) support individual users, multithreaded batches and per-user candidate lists.

- **K-step** returns the probability of being at each item after exactly `k` steps.
- **Personalized PageRank** returns long-run item probabilities for a walk that restarts at the user with probability `1 - eta` at each step.

## Quick start

```sh
git clone https://github.com/nikolakopoulos/RecWalk.git
cd RecWalk
```

### Julia

Start Julia 1.10+ from the repository root, then enter `using RecWalk`. The package uses only the `LinearAlgebra` and `SparseArrays` standard libraries.

```sh
julia --project=. -t auto
```

### C11

The C library builds and runs without Julia. Use a C11 compiler, CMake 3.22+, POSIX threads and LAPACK with 32-bit integers.

```sh
cmake -S c -B build-c -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build-c --parallel
ctest --test-dir build-c --output-on-failure
```

The [C guide](c/README.md) covers platform dependencies, static builds and linking with `RecWalk::recwalk`. The [public header](c/include/recwalk.h) documents input layouts, buffer ownership and return codes.

## API

Supply two matrices with finite, nonnegative weights and the same item order. For offline evaluation, exclude held-out interactions from both.

| Input | Dimensions | Meaning |
| --- | --- | --- |
| `R` | Users × items | `R[u, i]` is the interaction weight for user `u` and item `i`. |
| `W` | Items × items | `W[i, j]` is the weight from item `i` to item `j`. |

Julia accepts dense or sparse matrices and uses **one-based IDs**. C uses [compressed sparse columns](c/README.md#data-and-ownership) and **zero-based IDs** in memory.

| Operation | Julia | C11 |
| --- | --- | --- |
| Build the [transition matrix](docs/method.md#the-transition-matrix) | `fit(R, W; alpha=0.01)` | `rw_fit` |
| K-step for one user | `kstep(model, user; k=7)` | `rw_kstep` |
| K-step for a batch | `kstep(model, users; k=7)` | `rw_kstep_batch` |
| PageRank by sparse iteration | `pagerank(model, user; eta=0.7)` | `rw_pagerank` |
| Factor the PageRank system | `PageRankSolver(model; eta=0.7)` | `rw_solver_create` |
| Score with existing factors | `pagerank(solver, users)` | `rw_solve` |

By default, scores follow the item order in `R`. Remove previously seen items before selecting the top N. In a batch, each column represents one request. Pass a `candidates` matrix of item IDs to return only those scores, preserving order and repeated IDs.

**K-step** shares graph traversals across up to eight requests at a time. Set `threaded=false` in Julia or `workers=1` in C when an outer loop already schedules the work.

**PageRank** can reuse a factorization while the model and `eta` stay fixed. The dense factors alone require about `8m²` bytes for `m` items. For large catalogs or occasional queries, use sparse iteration.

<details>
<summary>Model internals, evaluation and Julia compatibility</summary>

- `model.P` in Julia and `rw_transition` in C expose the sparse transition matrix, with users first and items second. A node with no interactions keeps its crossing probability as a self-loop. See the [equations](docs/method.md).
- `pagerank(solver, user)` returns one vector. For candidate queries, `pagerank(solver, users; candidates, blocksize=256)` and `rw_solve` solve for all items in blocks and return only the requested entries.
- `read_item_model(path, nitems)` and `rw_read_item_model` read the original sparse item format. Each line holds pairs of **one-based** column IDs and weights. A blank line preserves an empty row.
- `ranking_metrics(scores, candidates; topn=10)` and `rw_ranking_metrics` expect a full item score vector and a list of item IDs with the held-out target first. Both compute hit, reciprocal rank and NDCG.
- To use the checkout in another Julia project, activate that project and run `import Pkg; Pkg.develop(path="/path/to/RecWalk")`. The [compatibility file](include.jl) preserves the original helper names. The original command `julia --project=. -t auto RecWalkExample.jl` still runs the full Yahoo example.

</details>

## Reproduce the Yahoo example

The [Julia evaluation script](examples/yahoo.jl) covers **7,307 users** and **3,312 items**. For each user, the script ranks one held-out item against 99 sampled alternatives. All metrics use a cutoff of 10. Ties count against the target.

| Metric | SLIM | K-step | PageRank |
| --- | ---: | ---: | ---: |
| HR | 0.8729 | 0.8913 | **0.8920** |
| ARHR | 0.5918 | **0.6108** | 0.6097 |
| NDCG | 0.6597 | **0.6786** | 0.6779 |

On this split, PageRank puts the target in the top 10 most often. The seven-step walk has the highest [average reciprocal hit rank and NDCG](docs/method.md#evaluating-a-held-out-item) at the same cutoff.

Run these commands from the repository root. Setup installs MAT in a separate environment. The first evaluation downloads, verifies and caches the [original split and SLIM weights](examples/data/README.md).

```sh
julia examples/setup.jl
julia --project=examples -t auto examples/yahoo.jl
```

Append `100` to the second command for a quick check. The first 100 users give hit rates of 0.84 for SLIM, 0.86 for K-step and 0.87 for PageRank.

<details>
<summary>Experiment settings and full output</summary>

Both RecWalk methods use the full training graph, the same SLIM weights and `alpha=0.005`. K-step uses `k=7` and PageRank uses `eta=0.7`.

```text
Yahoo: evaluating 7307 of 7307 users at cutoff 10
Base Item Model    HR=0.872862  ARHR=0.591784  NDCG=0.659665
RecWalk K-Step     HR=0.891337  ARHR=0.610782  NDCG=0.678634
RecWalk PR         HR=0.892021  ARHR=0.609711  NDCG=0.677918
```

The [PerDif example](https://github.com/nikolakopoulos/Personalized-Diffusions) uses a different candidate set and item model, so its results are not directly comparable.

</details>

## Tests and benchmarks

### Julia and C on Yahoo

On an Apple M4, **C cut seven-step scoring time by 9.4% with ten workers** and 2.5% with one. For PageRank, switching from OpenBLAS to Accelerate brought both implementations from about **2.7 seconds to 0.87 seconds**.

| Batch scoring | Configuration | Julia | C11 |
| --- | --- | ---: | ---: |
| K-step | 1 worker | 6.760 s | 6.591 s |
| K-step | 10 workers | 3.137 s | 2.841 s |
| PageRank | OpenBLAS | 2.709 s | 2.673 s |
| PageRank | Apple Accelerate | 0.873 s | 0.875 s |

Times are medians of six paired runs after warm-up on the full Yahoo split with Julia 1.12.6 and Apple Clang 21. They exclude model construction and PageRank factorization. PageRank used four OpenBLAS threads or a requested limit of four for Accelerate.

With the same numerical library, Julia and C matched exactly on **730,700 candidate scores** and **7,307 target ranks** per method. C caches the transposed graph, using about 13.9 MiB of extra memory on Yahoo. Julia builds it once per K-step batch.

[Raw measurements](benchmark/results/) · [Benchmark protocol](benchmark/README.md#c-and-julia-on-yahoo) · [Technical report, pp. 7–9](output/pdf/recwalk-optimizations.pdf#page=7) · [LaTeX source](docs/recwalk-optimizations.tex)

<details>
<summary>Reproduce the comparison</summary>

Run from the repository root with 64-bit Julia, its default OpenBLAS library and a C11 compiler. The [comparison driver](benchmark/compare_c.jl) builds a temporary C library so both paths use Julia's numerical backend. The [macOS instructions](benchmark/README.md#how-the-numerical-library-affects-pagerank-on-macos) cover Accelerate.

```sh
julia examples/setup.jl
RECWALK_SAMPLES=6 RECWALK_BLAS_THREADS=1 \
  julia --startup-file=no --project=examples -t 1 benchmark/compare_c.jl all
RECWALK_SAMPLES=6 RECWALK_BLAS_THREADS=4 \
  julia --startup-file=no --project=examples -t 10 benchmark/compare_c.jl all
```

Replace `all` with `100` for a shorter run on the same training graph.

</details>

<details>
<summary>Julia batching and memory allocation</summary>

In a separate [Julia benchmark](benchmark/README.md#yahoo-batch-scoring), batching sped up seven-step scoring by **5.77×** over threaded single-user calls. All scores and target ranks agreed exactly.

| Seven-step scoring | Median time | Allocated per run |
| --- | ---: | ---: |
| Threaded single-user calls | 17.431 s | 1,576.8 MiB |
| Batched calls | 3.022 s | 32.6 MiB |

Medians cover three runs after warm-up with Julia 1.12.6, 10 Julia threads and four OpenBLAS threads on an Apple M4. Allocation is cumulative. After setting up the examples environment, run `julia --project=examples -t 10 benchmark/yahoo.jl all`.

</details>

### Run the tests

[![Julia CI](https://github.com/nikolakopoulos/RecWalk/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/nikolakopoulos/RecWalk/actions/workflows/ci.yml) [![C11 CI](https://github.com/nikolakopoulos/RecWalk/actions/workflows/c.yml/badge.svg?branch=master)](https://github.com/nikolakopoulos/RecWalk/actions/workflows/c.yml)

The [C tests](c/tests/test_recwalk.c), [Julia tests](test/runtests.jl) and [cross-language checks](test/c_api.jl) run without Yahoo data. Use the [C11 quick start](#c11) for CTest.

```sh
# Julia package
julia --project=. -e 'using Pkg; Pkg.test()'

# Julia and C together, with a C11 compiler
julia --project=. -t 2 test/c_api.jl

# Full Yahoo regression after running julia examples/setup.jl
julia --project=examples -t auto test/integration/yahoo.jl --full
```

[Yahoo regression tests](test/integration/yahoo.jl) · [Development guide](docs/development.md)

## Citation

Athanasios N. Nikolakopoulos and George Karypis. [RecWalk: Nearly Uncoupled Random Walks for Top-N Recommendation](https://doi.org/10.1145/3289600.3291016). WSDM 2019, pp. 150–158.

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{RecWalk:2019,
  author    = {Nikolakopoulos, Athanasios N. and Karypis, George},
  title     = {{RecWalk}: Nearly Uncoupled Random Walks for Top-{N} Recommendation},
  booktitle = {Proceedings of the Twelfth ACM International Conference on Web Search and Data Mining},
  year      = {2019},
  pages     = {150--158},
  doi       = {10.1145/3289600.3291016}
}
```

</details>
