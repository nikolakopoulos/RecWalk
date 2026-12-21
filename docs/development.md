# Developing RecWalk

All commands below assume the repository root as the working directory. Use a separate checkout when comparing two revisions. The package, examples and benchmark scripts resolve their dependencies independently.

| Area | Code | Check |
| --- | --- | --- |
| Core API | [src/RecWalk.jl](../src/RecWalk.jl) | `julia --project=. -e 'using Pkg; Pkg.test()'` |
| Batch scoring | [K-step](../src/batch.jl) and [PageRank](../src/pagerank.jl) | `julia --project=. -t 4 test/runtests.jl` includes the [batch tests](../test/batch.jl). |
| C11 library | [C API and standalone build](../c/README.md) | Use CTest and the [Julia comparison suite](../test/c_api.jl). |
| Teaching example | [examples/walkthrough.ipynb](../examples/walkthrough.ipynb) | Restart the Julia kernel and run all cells. |
| Yahoo experiment | [examples/yahoo.jl](../examples/yahoo.jl) | `julia examples/setup.jl` followed by `julia --project=examples -t auto test/integration/yahoo.jl --full` |
| Performance | [Synthetic graphs](../benchmark/benchmarks.jl) and [Yahoo](../benchmark/yahoo.jl) | Follow the [benchmark instructions](../benchmark/README.md). |

## Changing the algorithm

Keep all scoring logic independent of MAT, Jupyter and the Yahoo data. The exported functions and `PageRankSolver` form the public API. Use `fit` to build a model and treat `model.P`, `model.nusers` and the solver's factors as read-only. The names defined in the root [include.jl](../include.jl) preserve legacy scripts. Use that file only in a scope where you have not already imported the `RecWalk` module under the same name.

For changes to the walk, add a small graph with a known result to [the core tests](../test/runtests.jl). Check the result against the [equations](method.md) independently of the sparse implementation. Use the integration suite to check the per-user and batch PageRank solvers. If ranking results change, identify the affected users and the cause before changing any reference values.

For reproducible experiments, record the Git revision, Julia version, thread counts and the environment's generated `Manifest.toml`. The repository pins [input data](../examples/data/README.md) independently of the software environment. A full experiment includes both `examples/Project.toml` and the local `examples/Manifest.toml`.

## Checking the C implementation

The [C workflow](../.github/workflows/c.yml) builds both shared and static libraries on macOS and Linux. It links an external CMake consumer after moving each installation. Native C tests use a small independent reference. Cross-language tests cover both the installed system LAPACK configuration and the comparison build linked to Julia's BLAS dispatcher.

When a change affects the algorithm, check the corresponding Julia and C paths with `julia --project=. -t 2 test/c_api.jl`. Follow the [matched Yahoo comparison](../benchmark/README.md#c-and-julia-on-yahoo) before drawing performance conclusions. The C tests are separate from `Pkg.test()` so a Julia user can run the core suite without a C compiler.

## Building the technical report

The [LaTeX source](recwalk-optimizations.tex) contains its own figures, equations and references. Rebuild the [PDF](../output/pdf/recwalk-optimizations.pdf) from the repository root with a full TeX Live 2026 installation. No Julia installation, external images, dataset or shell escape is needed to typeset it.

```sh
mkdir -p tmp/pdfs output/pdf
latexmk -pdf -halt-on-error -outdir=tmp/pdfs docs/recwalk-optimizations.tex
cp tmp/pdfs/recwalk-optimizations.pdf output/pdf/
```

When reporting new timings, follow the [benchmark protocol](../benchmark/README.md) and update the hardware, sample counts, comparisons and file identifiers together. Use `git hash-object src/batch.jl src/pagerank.jl benchmark/yahoo.jl` for the Julia benchmark. For the paired comparison, use `git hash-object c/src/model.c c/src/walk.c c/src/solver.c benchmark/compare_c.jl`.

## Release checks

The [CI workflow](../.github/workflows/ci.yml) tests the core on macOS and Linux using the minimum supported Julia series and the current stable 1.x release. It also exercises downstream installation in a fresh project, the Yahoo regressions and a small benchmark. Run the full benchmark on a consistent host before comparing timings.

Version the public API using [Julia's compatibility rules](https://pkgdocs.julialang.org/v1/compatibility/). The package identifier in [Project.toml](../Project.toml) must stay stable. Before registering in General, check the [registry guidelines](https://juliaregistries.github.io/RegistryCI.jl/stable/guidelines/). The existing repository URL ends in `RecWalk.git`, while automatic merging expects `RecWalk.jl.git`. Keeping the original URL may require manual registry review. A repository rename would also require checking the documentation links and pinned artifact source.
