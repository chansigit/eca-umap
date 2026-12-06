# eca-umap

UMAP layouts as umap-learn 0.6 computes them with its new pipeline (`init="recursive"`,
`optimizer="adam"`), written in C++ for the CPU: multithreaded, with an epoch kernel built for each common
CPU family, and small in memory; and in CUDA for NVIDIA GPUs (`device="cuda"`). It lays out a fuzzy graph you
already have, for example scanpy's `connectivities`, so a clustering and the layout use the same graph.

It was written for ECA-RSI, where the layout of a 120,000-cell atlas has to take seconds, not minutes.

## Install

```bash
pip install eca-umap
```

PyPI has wheels for Linux on x86-64 with glibc 2.28 or newer (RHEL 8, Ubuntu 20.04 and later), CPython 3.9 to
3.13; the GitHub releases carry the same wheels. Other x86-64 Linux systems can build from source (below); other
CPUs and systems are not supported.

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

Parameters follow umap-learn: `min_dist`, `spread`, `n_epochs` (500 up to 10,000 cells, else 1200; 0 returns the
scaled initialization; runs of at most 10 epochs drop the edges a default run would never use, umap-learn those of
its 200),
`learning_rate`, `repulsion_strength`, `negative_sample_rate`, `negative_selection_range` (hard negatives
above 200,000 cells), `init_scale` (umap-learn's `init_scale_factor`) and `seed`.

Two defaults differ from umap-learn 0.6's, both set through its own options:

- **`init_scale=0.15`** (umap-learn: 1). The layout starts at 0.15 of umap-learn's start size, about the size the
  0.5 layout starts from. Groups loosely tied to the rest then end next to it, as in umap-learn 0.5, instead of
  far out; distances between groups are compressed.
- **`n_epochs` 1200 above 10,000 cells** (umap-learn: 200). It is the fewest epochs at which neighbour
  preservation stopped changing on all of 19 datasets of 1,600 to 440,000 cells; at 200 it is 3 to 9 % short on
  the larger ones.

`init_scale=1, n_epochs=200` gives umap-learn 0.6's settings.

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

## GPUs

`device="cuda"` (in `umap` and `fuzzy_graph`) computes on the current CUDA device: from a kNN table the graph,
the initialization and the layout, from a graph the last two. NVIDIA GPUs from Volta (sm_70) on; the CUDA
runtime is linked in, so only the driver is needed. `eca_umap.gpu_info()` tells whether the current device
can run eca-umap and which it is, or why not (an older GPU, or one another process holds in
exclusive-process mode); `device="cuda"` then stops with the same reason.

- The same layout on every GPU, bit for bit, and from run to run. It is not the CPU's layout bit for bit (the
  order of each cell's sums differs) but the same in quality. The graph differs from the CPU's in the last bits
  of a few weights (CUDA's `exp` is not glibc's); the coarsening of the initialization is exactly the CPU's.
- Device memory comes from a pool of eca-umap's own, kept for the next call: a process holds up to its largest
  call's peak until it exits.
- Graphs of up to 2^31 - 1 entries (larger ones raise `OverflowError`; the CPU has no such limit).

## Differences from umap-learn 0.6

Besides the two defaults above, one change on purpose:

- The PCA anchor and the coarsest level of the initialization are scaled with one factor for both axes, as
  umap-learn's own final rescale does; umap-learn scales each axis by itself. When a small group makes up a
  principal axis on its own, per-axis scaling blows it up: on a lymph node atlas umap-learn put the myeloid cells
  7 to 10 times as far from the layout's centre as 90 % of the cells.

The rest is implementation:

- Negatives are drawn by hashing (seed, level, epoch, cell, index) instead of shuffled tables.
- Each edge's schedule is computed in closed form instead of with per-edge counters. The two differ by one
  firing at most, where float rounding lands on an integer.
- The anchor's PCA uses the sample covariance, not a randomized SVD.
- Powers and tanh use low-degree polynomial and rational approximations: each force is within about 1.4e-4
  of the exact value (relative). Quality against umap-learn does not change (below).
- No densMAP, no `transform`, no aligned or parametric UMAP, Euclidean only.

## Speed

Rome (EPYC 7502), same graph, `min_dist` 0.5, timed from Python, one process per run, pinned threads.
eca-umap at its defaults (1200 epochs on these three); umap-learn 0.6 and brisc (a Cython port of umap-learn
0.5's layout) at their own 200 epochs, from an earlier job on the same kind of node:

| data | cells | eca-umap, 1 / 16 threads | umap-learn 0.6, 1 / 16 threads | brisc, 1 thread |
|---|---|---|---|---|
| lung zoom-in | 17,756 | 4.90 s / 0.45 s | 8.39 s / 1.01 s | 5.03 s |
| PBMC68k cross-sample | 67,573 | 19.9 s / 1.49 s | 40.3 s / 3.98 s | 20.5 s |
| lymph node | 122,695 | 36.9 s / 2.63 s | 73.6 s / 7.10 s | 37.5 s |

The time grows with the epochs: with `n_epochs=200`, eca-umap takes 6.88 s / 0.62 s on the lymph node data
(commit 48c1ccd). The lymph node data with all of a node's 8 CPUs: 4.49 s on AMD Siena (EPYC 8224P), 8.53 s on
Intel Skylake-SP (Xeon Gold 5118). Peak memory on the lymph node data: 90 MB (1 thread) to 125 MB (16 threads)
above the Python process, against 370 MB for umap-learn.

On a GPU (`device="cuda"`), from the same kNN tables, against cuML's UMAP (RAPIDS 25.12 and 26.10, its spectral
start), each the whole call from the table (graph, start, layout), best of 3, the same L40S node; seconds at 200 /
1200 epochs:

| data | cells | eca-umap | cuML 25.12 | cuML 26.10 |
|---|---|---|---|---|
| lung zoom-in | 17,756 | 0.019 / 0.031 | 0.054 / 0.100 | 0.079 / 0.291 |
| PBMC68k cross-sample | 67,573 | 0.037 / 0.078 | 0.153 / 0.276 | 0.207 / 0.560 |
| lymph node | 122,695 | 0.049 / 0.110 | 0.249 / 0.404 | 0.336 / 0.811 |
| PanSci kidney | 438,842 | 0.153 / 0.449 | 2.13 / 2.50 | 2.29 / 3.31 |
| kidney, 4 times (synthetic) | 1,755,368 | 0.603 / 1.54 | 9.77 / 12.2 | 9.57 / 18.0 |

On an H100 the kidney takes 0.134 / 0.407 s, cuML 25.12 1.95 / 2.44 s.

## Quality

- **At umap-learn's settings** (`init_scale=1, n_epochs=200`), against umap-learn 0.6 over 10 seeds each on five
  datasets: eca-umap's mean neighbour preservation and cluster purity fall inside umap-learn's range (on the lymph
  node data neighbour preservation is above it). The distances between cluster centres are inside or above on
  four; on the lymph node they are a little lower (0.492 against 0.526, 30 seeds against 20), from the
  one-factor scaling above.
- **At the defaults**, against umap-learn 0.6's defaults on 19 datasets of 1,600 to 440,000 cells (3 seeds
  each): neighbour preservation is higher on 13 of the 14 sets above 10,000 cells (up to 7.9 %) and within 1.6 %
  elsewhere; cluster purity the same or higher; the distances between cluster centres are less faithful on 15 of
  19, the price of the compact start.

Every experiment behind these numbers, kept or rejected, is in [docs/experiments.md](docs/experiments.md).

## Build

```bash
pip install .            # x86-64 Linux; needs g++ with OpenMP, Cython 3, numpy, scipy
pytest tests             # with umap-learn 0.6 reference values stored in tests/data
```

`ECA_UMAP_CUDA=<CUDA toolkit> pip install .` adds the GPU path (nvcc 12; `ECA_UMAP_CUDA_ARCHS`, default
`70,75,80,86,89,90`, lists the GPU generations compiled); `CUDA=<toolkit>` does the same for
`tools/build-wheels.sh`.

The release wheels come from `tools/build-wheels.sh` (apptainer): `general` builds them in the manylinux_2_28
image for CPython 3.9 to 3.13; `image` builds one CPython 3.12 wheel in python:3.12-trixie for ECA-RSI's compute
image, its version marked with the commit (`0.1.1+g<commit>`; `eca_umap.__version__` reports it).

## Changes

- **0.1.1**: `device="cuda"`: the graph, the initialization and the layout on an NVIDIA GPU (above). Invalid
  input is rejected with an error instead of reaching the C++ code (a malformed CSR graph,
  `num_threads` below 1, float or repeated neighbour ids in a kNN table, NaN in any row of `data`, non-finite or
  out-of-range parameters); `n_epochs=0` returns the initialization; missing neighbours (-1) no longer move the
  bandwidth; strided CSR arrays are accepted; 64-bit offsets throughout; the epoch buffers are allocated once per
  layout, and a failed allocation is an error, not a crash. Valid input gives the same layouts as 0.1.0, bit for
  bit.
- **0.1.0**: first release.

## License

BSD 3-Clause. The algorithms are umap-learn's (Leland McInnes, BSD 3-Clause).
