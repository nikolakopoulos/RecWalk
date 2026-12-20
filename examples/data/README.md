# Yahoo example data

The [Yahoo script](../yahoo.jl) and [Yahoo benchmark](../../benchmark/yahoo.jl) read the original split and SLIM model from [commit 99c3ba8](https://github.com/nikolakopoulos/RecWalk/tree/99c3ba836fe324e0a928ccaff114fe7bd705a19b). The core package, unit tests, notebook and synthetic benchmarks run without these files.

On first use, Julia fetches an archive of that commit and caches it as a [lazy artifact](https://pkgdocs.julialang.org/v1/artifacts/). [Artifacts.toml](../../Artifacts.toml) pins the archive checksum and unpacked tree. Only the data files are read. The [loader](../data.jl) also verifies the SHA-256 of each file, including local copies.

| File | Contents |
| --- | --- |
| `yahoo.mat` | `TrainSet` (7,307 users × 3,312 items), `Holdout` (one target per user), `SampledUnwatched` (99 × 7,307 sampled negatives) |
| `example.model` | 3,312 rows of outgoing item links, with one-based destination IDs and nonnegative weights |

## Offline use

After setting up the examples environment, either run the example once with network access or place both files in this directory. A full Git clone already contains both blobs in its history. To extract them into an empty `examples/data/` from the repository root, run

```sh
git archive 99c3ba836fe324e0a928ccaff114fe7bd705a19b yahoo.mat example.model | tar -x -C examples/data
```

To use an existing copy elsewhere, set `RECWALK_YAHOO_DIR` to the directory containing the two files. This explicit path takes precedence over `examples/data/`, which takes precedence over the artifact. A missing or mismatched local file raises an error. Move both files out of this directory and unset the variable to return to the artifact.

For other datasets, supply your own matrices to [`fit`](../../README.md#quick-start). The Yahoo script deliberately verifies the original split so that reported scores remain comparable.
