# eca-umap

UMAP layouts as umap-learn 0.6 computes them with its new pipeline (`init="recursive"`,
`optimizer="adam"`), written in C++ for the CPU: multithreaded, with an epoch kernel built for each common
CPU family, and small in memory. It lays out a fuzzy graph you already have, for example scanpy's
`connectivities`, so a clustering and the layout use the same graph.

It was written for ECA-RSI, where the layout of a 120,000-cell atlas has to take seconds, not minutes.

## Use

```python
import scanpy as sc
import eca_umap

sc.pp.neighbors(adata)                          # the graph Leiden uses too
Y = eca_umap.umap(
    adata.obsm["X_pca"],                        # orients the layout (anchored on its PCA)
    graph=adata.obsp["connectivities"],
    min_dist=0.5,
    num_threads=8,
)
adata.obsm["X_umap"] = Y                        # n x 2, float32; cells without edges are NaN
```

Without a graph, give a kNN table instead: `eca_umap.umap(X, knn_indices=idx, knn_dists=dist)`. By
umap-learn's convention each row starts with the cell itself; `fix_self_nn=True` takes tables that hold
neighbours only. `eca_umap.fuzzy_graph(...)` returns the graph alone.

Parameters follow umap-learn: `min_dist`, `spread`, `n_epochs` (500 up to 10,000 cells, else 200),
`learning_rate`, `repulsion_strength`, `negative_sample_rate`, `negative_selection_range` (hard negatives
above 200,000 cells) and `seed`.

## Threads

- The layout does not depend on the number of threads: 1 and 16 threads give the same array, bit for bit.
  Another seed gives another layout.
- When `num_threads` equals the number of CPUs the process may run on (`len(os.sched_getaffinity(0))`), each
  thread is pinned to one of those CPUs for the duration of the call, and the CPU set is given back afterwards.
  Unpinned threads are now and then stacked on one core by the scheduler, which made runs 2 to 30 times slower
  on our nodes. `pin_threads=False` turns pinning off. With fewer threads than CPUs nothing is pinned.

## CPUs

The epoch kernel is compiled for AMD Zen 2 and Zen 4, Intel Skylake-SP, generic AVX-512, generic AVX2 and
baseline x86-64; the fastest one the CPU supports is chosen at run time. `eca_umap.kernel_name()` tells which;
`ECA_UMAP_ARCH=<name>` forces one. No `-ffast-math`: inputs with NaN or infinity are rejected.

## Differences from umap-learn 0.6

The statistical behaviour is umap-learn's; the implementation differs:

- Negatives are drawn by hashing (seed, level, epoch, cell, index) instead of shuffled tables.
- Each edge's schedule is computed in closed form instead of with per-edge counters. The two differ by one
  firing at most, where float rounding lands on an integer.
- The anchor's PCA uses the sample covariance, not a randomized SVD.
- Powers and tanh use low-degree polynomial and rational approximations: each force is within about 1.4e-4
  of the exact value (relative). Quality against umap-learn does not change (below).
- No densMAP, no `transform`, no aligned or parametric UMAP, Euclidean only.

## Speed

Rome (EPYC 7502), same graph and parameters (`min_dist` 0.5), timed from Python, one process per run.
eca-umap at commit 48c1ccd with pinned threads; umap-learn 0.6 and brisc from an earlier job on the same kind
of node:

| data | cells | eca-umap, 1 / 16 threads | umap-learn 0.6, 1 / 16 threads | brisc |
|---|---|---|---|---|
| lung zoom-in | 17,756 | 0.89 s / 0.16 s | 8.39 s / 1.01 s | 5.03 s |
| PBMC68k cross-sample | 67,573 | 3.73 s / 0.38 s | 40.3 s / 3.98 s | 20.5 s |
| lymph node | 122,695 | 6.88 s / 0.62 s | 73.6 s / 7.10 s | 37.5 s |

On the lymph node data with all of a node's 8 CPUs: 0.88 s on AMD Siena (EPYC 8224P), 1.80 s on Intel
Skylake-SP (Xeon Gold 5118). Peak memory on the lymph node data: 90 MB (1 thread) to 125 MB (16 threads) above
the Python process, against 370 MB for umap-learn.
Layout quality was compared with umap-learn's own spread over its seeds on five datasets: neighbour
preservation, cluster purity, distances between cluster centres, span and edge length. eca-umap's mean over 10
seeds falls inside umap-learn's range over 10 seeds for every dataset and measure (lymph node: 30 seeds against
20). Every experiment behind these numbers, kept or rejected, is in [docs/experiments.md](docs/experiments.md).

## Build

```bash
pip install .            # needs g++ with OpenMP, Cython 3, numpy, scipy
pytest tests             # with umap-learn 0.6 reference values stored in tests/data
```

## License

BSD 3-Clause. The algorithms are umap-learn's (Leland McInnes, BSD 3-Clause).
