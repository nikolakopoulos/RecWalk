# RecWalk · Nearly Uncoupled Random Walks for Top-N Recommendation

[Paper (PDF)](https://nikolako.net/papers/ACM_WSDM2019_RecWalk.pdf) · [WSDM 2019](https://doi.org/10.1145/3289600.3291016) · [Method](docs/method.md) · [Technical report (PDF)](output/pdf/recwalk-optimizations.pdf) · [Notebook](examples/walkthrough.ipynb) · [Benchmarks](benchmark/README.md) · [Cite](#citation)

RecWalk turns an item-to-item model into a personalized recommender. A walk starts at a user, visits items from their history and follows links to related items. By controlling how often the walk crosses between users and items, RecWalk can explore beyond immediate neighbors while retaining the influence of the starting user.

The core package uses only Julia's `LinearAlgebra` and `SparseArrays` standard libraries. [K-step scoring and personalized PageRank](docs/method.md) share a single sparse transition matrix.

## Quick start

From a checkout with Julia 1.10 or later, start Julia in the package environment.

```sh
julia --project=.
```

To use this checkout in a different Julia project, activate that project and run `import Pkg; Pkg.develop(path="/path/to/RecWalk")` once.

### Recommend unseen items

Each row of `R` is a user history. Each row of `W` gives outgoing weights from one item to the others. The example builds `W` from co-occurrence counts. Both matrices accept dense or sparse inputs with finite, nonnegative entries.

```julia
using RecWalk, LinearAlgebra

R = [1 1 0 0 0
     1 0 1 0 0
     0 1 1 0 0
     0 1 0 1 0
     0 0 1 0 1]

counts = R' * R
W = counts - Diagonal(diag(counts))
model = fit(R, W; alpha=0.2)

user = 1
scores = kstep(model, user; k=7)
unseen = findall(iszero, R[user, :])
sort(unseen; by=i -> scores[i], rev=true)  # [3, 4, 5]
```

For PageRank, replace the scoring line with `scores = pagerank(model, user; eta=0.7)`. Both functions return scores for every item in the original column order. Remove items the user has already seen before selecting recommendations.

The [interactive walkthrough](examples/walkthrough.ipynb) follows these five items step by step and explores what changes with cosine similarity. Open it with a Julia kernel. It requires no external data.

### Score several users

Pass a vector of user IDs to score a batch. Each column of the result belongs to one request, in order. Omit `candidates` for all items, or pass a matrix with one column of item IDs per request. The following example continues with the five-item model above.

```julia
users = [1, 2]
candidates = [3 2
              4 4
              5 5]
walk = kstep(model, users; k=7, candidates)
@assert walk[:, 1] ≈ kstep(model, 1)[[3, 4, 5]]

solver = PageRankSolver(model; eta=0.7)
pr = pagerank(solver, users; candidates)
@assert pr[:, 2] ≈ pagerank(model, 2)[[2, 4, 5]]
```

The matrix entry `walk[i, j]` scores `candidates[i, j]` for `users[j]`. Duplicate IDs keep their positions. K-step scoring shares graph traversals across requests and uses Julia threads when available. Pass `threaded=false` if an outer loop already schedules the work.

**Choose PageRank by catalog size and workload.** For occasional requests or large catalogs, `pagerank(model, user)` uses sparse iteration. For many requests on a fixed model with a modest catalog, build `PageRankSolver` once and reuse it. With `m` items the dense factors alone take about `8m²` bytes. Changing the model or `eta` requires a new solver. See the [method guide](docs/method.md) for memory costs and the equations.

The six-page report [*Efficient batch scoring in RecWalk*](output/pdf/recwalk-optimizations.pdf) derives both algorithms, counts sparse edge visits and explains the Yahoo measurements. The [LaTeX source](docs/recwalk-optimizations.tex) includes all figures and references.

## API

| Function | Purpose |
| --- | --- |
| `fit(R, W; alpha=0.01)` | Build a sparse transition matrix. At each step, the walk crosses the user–item graph with probability `alpha`. |
| `kstep(model, user; k=7)` | Return the item probabilities after exactly `k` steps. |
| `kstep(model, users; k=7, candidates=nothing, threaded=true)` | Score a vector of users in blocks of eight. |
| `pagerank(model, user; eta=0.7)` | Return stationary item probabilities for a walk that restarts at the user with probability `1 - eta`. |
| `PageRankSolver(model; eta=0.7)` | Factor the item system once for repeated PageRank queries. |
| `pagerank(solver, users; candidates=nothing, blocksize=256)` | Solve a batch in blocks. Use `pagerank(solver, user)` for a single vector. |
| `read_item_model(path, nitems)` | Load a sparse item model. Each line holds pairs of one-based column IDs and weights. Blank lines preserve empty rows. |
| `ranking_metrics(scores, candidates; topn=10)` | Evaluate a single held-out target, placed first in the list of candidate IDs. Return hit, reciprocal rank and NDCG. |

Inspect `model.P` to see the transition matrix. User nodes come first, followed by item nodes. The walk stays in place when it would cross from a node without interactions. The [source](src/RecWalk.jl) includes Julia docstrings for the public functions. The [compatibility file](include.jl) keeps the original helper names for scripts that use `include("include.jl")`.

## Reproduce the Yahoo example

The [Yahoo script](examples/yahoo.jl) uses a separate Julia project for MAT and its dependencies. Run these commands from the repository root. The first evaluation fetches and verifies the [original split and SLIM model](examples/data/README.md), then caches the data for offline use.

```sh
julia examples/setup.jl
julia --project=examples -t auto examples/yahoo.jl 100
```

Expect hit rates of 0.84 for the base model, 0.86 for K-step and 0.87 for PageRank. This command scores only the first 100 users and retains the full training graph. Omit the limit to score everyone.

```sh
julia --project=examples -t auto examples/yahoo.jl
```

For compatibility, `julia --project=. -t auto RecWalkExample.jl` still runs the full example, setting up the examples environment as needed.

The full run evaluates 7,307 users and 3,312 items. The table reports results on the supplied split with `alpha=0.005`, `k=7` and `eta=0.7`.

| Method | HR@10 | ARHR@10 | NDCG@10 |
| --- | ---: | ---: | ---: |
| Base item model | 0.872862 | 0.591784 | 0.659665 |
| RecWalk K-step | 0.891337 | 0.610782 | 0.678634 |
| RecWalk PageRank | 0.892021 | 0.609711 | 0.677918 |

`yahoo.mat` contains the training matrix, one held-out item per user and 99 sampled unseen alternatives. `example.model` contains the SLIM weights. HR is the fraction of targets in the top 10. ARHR averages reciprocal ranks. NDCG discounts a hit by the logarithm of its rank plus one. Ties count against the target, and misses contribute zero. The [PerDif example](https://github.com/nikolakopoulos/Personalized-Diffusions) uses a different candidate set and item model, so its scores are not directly comparable.

The Yahoo example requests only the 100 candidate scores for each user. The 3,312 items fit comfortably in a dense PageRank factorization of about 84 MiB. Solving 256 users at a time keeps the right-hand side below 6.5 MiB.

## Tests and benchmarks

Run the core tests independently of the Yahoo data and external packages.

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

The [unit tests](test/runtests.jl) check transition probabilities, both scoring methods against dense references, input parsing, ranking ties and compatibility helpers. After example setup, run the [integration tests](test/integration/yahoo.jl) to check the published example's inputs, the two PageRank solvers and the expected scores for the first 100 users and the full split.

```sh
julia --project=examples -t auto test/integration/yahoo.jl --full
```

Omit `--full` for a 100-user check. To compare the threaded single-user loop and batch implementation on the same Yahoo requests, run

```sh
julia --project=examples -t auto benchmark/yahoo.jl 512
```

Use `all` in place of `512` to check the complete split. The [benchmark guide](benchmark/README.md) explains the correctness checks, PageRank setup and solve timings, and the separate synthetic scaling suite. See the [development guide](docs/development.md) for the package layout, automated checks and release instructions.

## Citation

Athanasios N. Nikolakopoulos and George Karypis. [RecWalk: Nearly Uncoupled Random Walks for Top-N Recommendation](https://doi.org/10.1145/3289600.3291016). WSDM 2019, pp. 150–158.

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

[MIT License](LICENSE)
