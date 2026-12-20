# Developing RecWalk

All commands below assume the repository root as the working directory. Use a separate checkout when comparing two revisions. The package, examples and benchmark scripts resolve their dependencies independently.

| Area | Code | Check |
| --- | --- | --- |
| Core API | [src/RecWalk.jl](../src/RecWalk.jl) | `julia --project=. -e 'using Pkg; Pkg.test()'` |
| Teaching example | [examples/walkthrough.ipynb](../examples/walkthrough.ipynb) | Restart the Julia kernel and run all cells. |
| Yahoo experiment | [examples/yahoo.jl](../examples/yahoo.jl) | `julia examples/setup.jl` followed by `julia --project=examples -t auto test/integration/yahoo.jl --full` |
| Performance | [benchmark/benchmarks.jl](../benchmark/benchmarks.jl) | Follow the [benchmark instructions](../benchmark/README.md). |

## Changing the algorithm

Keep all scoring logic independent of MAT, Jupyter and the Yahoo data. The five exported functions form the public API. Use `fit` to build a model and treat `model.P` and `model.nusers` as read-only. The names defined in the root [include.jl](../include.jl) preserve legacy scripts. Use that file only in a scope where you have not already imported the `RecWalk` module under the same name.

For changes to the walk, add a small graph with a known result to [the core tests](../test/runtests.jl). Check the result against the [equations](method.md) independently of the sparse implementation. Use the integration suite to check the per-user and batch PageRank solvers. If ranking results change, identify the affected users and the cause before changing any reference values.

For reproducible experiments, record the Git revision, Julia version, thread counts and the environment's generated `Manifest.toml`. The repository pins [input data](../examples/data/README.md) independently of the software environment. A full experiment includes both `examples/Project.toml` and the local `examples/Manifest.toml`.

## Release checks

The [CI workflow](../.github/workflows/ci.yml) tests the core on macOS and Linux using the minimum supported Julia series and the current stable 1.x release. It also exercises downstream installation in a fresh project, the Yahoo regressions and a small benchmark. Run the full benchmark on a consistent host before comparing timings.

Version the public API using [Julia's compatibility rules](https://pkgdocs.julialang.org/v1/compatibility/). The package identifier in [Project.toml](../Project.toml) must stay stable. Before registering in General, check the [registry guidelines](https://juliaregistries.github.io/RegistryCI.jl/stable/guidelines/). The existing repository URL ends in `RecWalk.git`, while automatic merging expects `RecWalk.jl.git`. Keeping the original URL may require manual registry review. A repository rename would also require checking the documentation links and pinned artifact source.
