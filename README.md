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
3.13, with the GPU path (below); the GitHub releases carry the same wheels. Other x86-64 Linux systems can build from source (below); other
CPUs and systems are not supported.

Since 0.1.3 there are wheels for glibc 2.17 (CentOS 7) too; pip takes them only where glibc is older than 2.28,
and they give the same layouts. numpy 2.3 and later have no wheels for glibc 2.17, so there install with
`pip install --prefer-binary eca-umap` (or install `numpy<2.3` first) rather than let pip build numpy from source.
glibc 2.17's `expf` differs from newer ones in the last bit for a few inputs, so a few fuzzy-graph weights, and the
layouts that follow from them, can differ in the last bits from those on newer systems.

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

The epoch kernel is compiled for AMD Zen 2 and Zen 4, generic AVX-512 (also Intel Skylake-SP's), generic AVX2
and baseline x86-64; the fastest one the CPU supports is chosen at run time. `eca_umap.kernel_name()` tells which;
`ECA_UMAP_ARCH=<name>` forces one. No `-ffast-math`: inputs with NaN or infinity are rejected.

## GPUs

`device="cuda"` (in `umap` and `fuzzy_graph`) computes on the current CUDA device, or on several (`devices=`,
below): from a kNN table the graph, the initialization and the layout, from a graph the last two. NVIDIA GPUs
from Volta (sm_70) on; the CUDA runtime is linked in, so only the driver is needed. `eca_umap.gpu_info()` tells
whether the current device can run eca-umap and which it is, or why not (an older GPU, or one another process
holds in exclusive-process mode); `device="cuda"` then stops with the same reason.

- The same layout on every GPU, bit for bit, and from run to run. It is not the CPU's layout bit for bit (the
  order of each cell's sums differs) but the same in quality. The graph differs from the CPU's in the last bits
  of a few weights (CUDA's `exp` is not glibc's); the coarsening of the initialization is exactly the CPU's.
- Device memory comes from a pool of eca-umap's own, kept for the next call: a process holds up to its largest
  call's peak until it exits.
- Up to 2^31 - 1 cells, with any number of graph entries (0.1.3 stopped at 2^31 - 1 entries, about 7.7e7 cells
  with 15 neighbours). 1e8 cells with 15 neighbours (2.4e9 entries, synthetic) needed 57 GB of device memory at
  the most: one 80 GB card. A level of the initialization's graph that takes more than an eighth of the device
  waits in host memory while it is not used, so 48 GB cards reach about 6-7e7 cells and 32 GB ones about 4e7.
- Host memory: give large inputs as a kNN table, int32 or int64 indices with float32 distances, which go up as they
  are (1e8 x 15 with int32: 12 GB); a scipy graph is copied into int64 / int32 / float32 arrays first (about 60 GB
  in all at 1e8 cells). The job of the 1e8-cell runs below peaked at 94 GB of host memory, 13 GB of it the
  inputs.
- **Several GPUs of one machine**: `devices=k` takes the first k of `eca_umap.gpu_count()`, `devices=[2, 3]` those
  two. The first builds the graph and the initialization; layouts of 2^20 cells or more are then split over all of
  them by rows, each GPU holding all the coordinates (8 bytes a cell) and its share of the graph. Any number of the
  same GPUs gives the same layout, bit for bit. The GPUs trade their new rows every epoch, directly where they have
  peer access (NVLink, or PCIe as on our L40S node) and through host memory where they do not (GeForce cards: two
  RTX 2080 Ti were slower than one). The caller's current device is restored.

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

## C interface (since 0.1.5)

The wheels carry `eca_umap/libeca_umap.so` and its header `eca_umap/eca_umap.h` for callers outside Python (it
needs no Python; libgomp is in the wheel's `eca_umap.libs/`). On the CPU it computes the same as the package, bit
for bit, from the same code:

- `eca_umap_fuzzy_graph`: a kNN table (int32 indices, float32 distances) to the symmetric fuzzy graph as canonical
  CSR (int64 row pointers, int32 columns, float32 weights) in caller-allocated arrays; it returns the number of
  entries, or minus the number needed when the arrays are too small (2·n·k entries are always enough);
- `eca_umap_layout`: the coordinates (n x d float32) and a CSR graph to the n x 2 layout, with `umap()`'s
  parameters; the fit of a, b and the anchor's PCA happen inside.

Plus `eca_umap_abi`, `eca_umap_version` and `eca_umap_init` (NULL when the library can run). The functions check
their scalar arguments; the caller checks the arrays (the header says what). The results do not depend on the
number of threads, nor on the CPU among those with AVX2 (the baseline kernel, for older CPUs, gives other bits).

## Speed

Against every other UMAP we could run, on the same kNN table (15 neighbours), `min_dist` 0.5 and the same number of
epochs, each tool at its own default start and in its own parallel mode, the call from the table to the layout
timed after a warm-up, one process per run. Finding the neighbours is not included (eca-umap does not do it).

On the CPU, a Rome node (EPYC 7502), 16 pinned threads; seconds at 200 / 1200 epochs:

| data | cells | eca-umap | brisc | umap-learn 0.6 | uwot | umappp | TorchDR |
|---|---|---|---|---|---|---|---|
| lung zoom-in | 17,756 | 0.16 / 0.43 | 0.50 / 2.13 | 1.01 / 4.93 | 1.33 / 4.77 | 4.75 / 27.2 | 3.21 / 18.1 |
| PBMC68k cross-sample | 67,573 | 0.41 / 1.50 | 2.67 / 9.36 | 3.96 / 20.2 | 4.16 / 17.6 | 18.4 / 105 | 12.6 / 72.6 |
| lymph node | 122,695 | 0.67 / 2.61 | 5.17 / 20.2 | 7.26 / 37.6 | 6.87 / 29.5 | 32.2 / 188 | 23.8 / 177 |
| PanSci kidney | 438,842 | 2.70 / 11.4 | 37.3 / 72.5 | 41.6 / 217 | 21.8 / 94.0 | 147 / 684 | 126 / 748 |

- brisc is a Cython port of umap-learn 0.5's layout (`hogwild` above one thread); umap-learn 0.6 runs its new
  pipeline (`compatibility_layout=False`) unseeded, its parallel mode; umappp 3.3.2 from a C++ driver of ours; uwot
  0.2.5 with `fast_sgd`, from the PCA start (`init="spca"`), its fastest: its default spectral start crashes on the
  kidney (in RSpectra) and is slower elsewhere; TorchDR 0.5 with the table put in where it would search.
- brisc, umap-learn and umappp ran on another Rome node the day before, with eca-umap 0.1.0 within 6 % of these
  times. eca-umap's kidney row is 0.1.2 (its hard negatives' order ranked in parallel) on a third Rome node, where
  0.1.1 took 5.05 / 27.0 s (0.1.0 here: 5.34 / 25.3 s); below 200,000 cells nothing changed.
- One thread, 200 epochs on the kidney: eca-umap 28.2 s (0.1.2; 0.1.0 29.1 s), uwot 123 s, brisc 153 s, umap-learn 0.6 303 s.
- eca-umap's default is 1200 epochs above 10,000 cells (200 leaves the kidney unfinished). The lymph node data at
  the defaults with all of a node's 8 CPUs: 4.49 s on AMD Siena (EPYC 8224P), 7.94 s on Intel Skylake-SP (Xeon
  Gold 5118; 0.1.2: 8.57 s). Peak memory on the lymph node data: 90 MB (1 thread) to 125 MB (16 threads) above the Python
  process, against 370 MB for umap-learn.

On a GPU (`device="cuda"`), one L40S node for all three, best of 3; cuML's UMAP (RAPIDS 25.12) from its spectral
start, TorchDR as above; seconds at 200 / 1200 epochs:

| data | cells | eca-umap | cuML 25.12 | TorchDR |
|---|---|---|---|---|
| lung zoom-in | 17,756 | 0.017 / 0.030 | 0.067 / 0.080 | 0.25 / 1.28 |
| PBMC68k cross-sample | 67,573 | 0.034 / 0.076 | 0.124 / 0.279 | 0.41 / 1.82 |
| lymph node | 122,695 | 0.044 / 0.105 | 0.242 / 0.372 | 0.68 / 3.01 |
| PanSci kidney | 438,842 | 0.135 / 0.443 | 2.09 / 2.48 | 3.17 / 14.6 |
| kidney, 4 times (synthetic) | 1,755,368 | 0.53 / 1.47 | 12.3 / 13.3 | 12.4 / 55.5 |

- TorchDR ran eager; its `compile=True` runs are in [docs/experiments.md](https://github.com/chansigit/eca-umap/blob/main/docs/experiments.md).
- cuML 26.10 was slower than 25.12 (on all five at 1200 epochs, four at 200). On an H100 the kidney takes 0.134 / 0.407 s, cuML 25.12
  1.95 / 2.44 s.
- The layouts are of like quality: cluster purity the same, eca-umap's neighbour preservation a little lower (its
  compact start; lung zoom-in 0.162 against 0.172 at 1200 epochs).

Larger inputs on one 4 x H100 SXM5 node (NVLink), seconds from the kNN table at the default 1200 epochs; the
inputs are PanSci kidney's kNN table copied 23 and 228 times with the copies wired to each other
(`bench/lift.py`); every GPU count gave the same layout, bit for bit:

| cells | 1 GPU | 2 GPUs | 4 GPUs |
|---|---|---|---|
| 10,093,366 | 14.3 | 9.1 | 6.8 |
| 100,055,976 | 211 | 147 | 122 |

At 1e8 cells the initialization, on the first GPU, took about 60 s whatever the number of GPUs, the layout after it
146 / 83 / 54 s.

A real atlas of that size: Tahoe-100M (95,624,334 cells, its kNN table from eca-neighbors' approximate search,
2.4e9 graph entries) took 178 s on one H100 80GB (initialization 30 s, layout 145 s), 52 GB of device memory at the
most.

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

Every experiment behind these numbers, kept or rejected, is in [docs/experiments.md](https://github.com/chansigit/eca-umap/blob/main/docs/experiments.md).

## Build

```bash
pip install .            # x86-64 Linux; needs g++ with OpenMP, Cython 3, numpy, scipy
pytest tests             # with umap-learn 0.6 reference values stored in tests/data
```

`ECA_UMAP_CUDA=<CUDA toolkit> pip install .` adds the GPU path (nvcc 12; `ECA_UMAP_CUDA_ARCHS`, default
`70,75,80,86,89,90`, lists the GPU generations compiled); `CUDA=<toolkit>` does the same for
`tools/build-wheels.sh`.

The release wheels come from `tools/build-wheels.sh` (apptainer): `general` builds them in the manylinux_2_28
image for CPython 3.9 to 3.13; `manylinux2014` the same for glibc 2.17 (CentOS 7) in the manylinux2014 image with
the GCC 13+ at `GCC=<prefix>` (libstdc++ linked in, its symbols hidden); `image` builds one CPython 3.12 wheel in
python:3.12-trixie for ECA-RSI's compute image, its version marked with the commit (`0.1.1+g<commit>`;
`eca_umap.__version__` reports it).

## Changes

- **0.1.5**: a C interface (above). The fit of a, b (umap-learn fits them with scipy) and the anchor's sample and
  PCA (with numpy) are eca-umap's own C++, shared by the package and the C interface, so the layouts differ from
  0.1.4's: a, b by about 4e-7, and above 16,384 cells the anchor's rows are drawn differently (up to 16,384 cells
  the anchor is the same). The rest of the layout is unchanged, bit for bit; the layouts' quality is that of
  0.1.4 (10 seeds on five data sets, docs/experiments.md). `fuzzy_graph` takes int32 kNN tables
  on the CPU too, without widening them.
- **0.1.4**: GPU inputs of any number of graph entries (up to 2^31 - 1 cells), 1e8 cells on one 80 GB card
  (less device memory throughout, large levels of the initialization waiting in host memory, the
  coarsening's single-threaded steps made parallel); `devices=` splits a layout over several GPUs of one machine with
  the same result, bit for bit; `gpu_count()`; Ctrl-C reaches GPU layouts. One GPU gives the same layouts as 0.1.3,
  bit for bit.
- **0.1.3**: Intel Skylake-SP runs the generic AVX-512 kernel, faster there than the Skylake-tuned build, which is
  gone (`ECA_UMAP_ARCH=skx` no longer exists): 6 to 16 % at the default epochs (Xeon Gold 5118, 8 threads: PanSci
  kidney 37.4 -> 31.5 s, lymph node 8.57 -> 7.94 s, with `fuzzy_graph`). `fuzzy_graph` transposes in parallel
  (PanSci kidney, 16 threads: 0.35 -> 0.22 s). Same layouts as 0.1.2, bit for bit.
- **0.1.2**: above `negative_selection_range` cells (200,000) the CPU layout ranks its hard negatives' order in
  parallel; 0.1.1 did it on one thread, half of each epoch at 16 threads (PanSci kidney, 438,842 cells, 16 threads:
  27.0 -> 11.4 s at the default 1200 epochs). Ctrl-C (any Python signal handler that raises) stops a CPU layout
  called from the main thread, checked between epochs. Same layouts as 0.1.1, bit for bit.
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
