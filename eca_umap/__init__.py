"""eca-umap: UMAP layouts after umap-learn 0.6's layout pipeline (recursive initialization + Adam), on the CPU.

    eca_umap.umap(data, graph=connectivities, min_dist=0.5, num_threads=16)

The result depends on the seed, not on the number of threads.
"""

import operator
from functools import lru_cache
from importlib import metadata

import numpy as np
import scipy.sparse as sp

from . import _core

try:  # the distribution's version: the image wheel's carries its commit (0.1.3+g<commit>)
    __version__ = metadata.version("eca-umap")
except metadata.PackageNotFoundError:  # an in-place build
    __version__ = "0.1.4"
__all__ = ["umap", "fuzzy_graph", "find_ab_params", "kernel_name", "gpu_info", "gpu_count"]

ANCHOR_SAMPLE = 16384
MAX_NODES = 2**31 - 1  # node ids are int32


def _count(name, v, lo):
    """v as an int >= lo (an integer type, not a bool or a float)."""
    if isinstance(v, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    try:
        v = operator.index(v)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None
    if v < lo:
        raise ValueError(f"{name} must be at least {lo}")
    return v


def _real(name, v, positive):
    """v as a finite float, > 0 (positive) or >= 0."""
    v = float(v)
    if not np.isfinite(v) or v < 0 or (positive and v == 0):
        raise ValueError(f"{name} must be finite and {'greater than' if positive else 'at least'} zero")
    return v


def _finite(x, name, rows=65536):
    """All of x is finite, checked a block of rows at a time (no n x d mask)."""
    for s in range(0, x.shape[0], rows):
        if not np.isfinite(x[s : s + rows]).all():
            raise ValueError(f"{name} must be finite")


def kernel_name():
    """The epoch kernel chosen for this CPU (ECA_UMAP_ARCH overrides it)."""
    return _core.kernel_name()


def gpu_info():
    """(available, the CUDA device's name or why there is none): what umap(device="cuda") would use."""
    return _core.gpu_info()


def gpu_count():
    """The CUDA devices this process sees (0 without CUDA): umap(devices=)'s choices."""
    return _core.cuda_devices()


def _devices(devices, device):
    """umap()'s devices as a list of device numbers, or None (the current device)"""
    if devices is None:
        return None
    if device != "cuda":
        raise ValueError('devices needs device="cuda"')
    count = gpu_count()
    if isinstance(devices, (int, np.integer)) and not isinstance(devices, bool):
        if not 1 <= devices <= count:
            raise ValueError(f"devices is {devices}, but there are {count} CUDA devices")
        return list(range(int(devices)))
    ds = [int(d) for d in devices]
    if not ds or len(set(ds)) != len(ds) or not all(0 <= d < count for d in ds):
        raise ValueError(f"devices must be distinct numbers of the {count} CUDA devices, got {devices!r}")
    return ds


@lru_cache(maxsize=None)
def find_ab_params(spread=1.0, min_dist=0.1):
    """a, b of the output kernel 1 / (1 + a d^(2b)), fitted as umap-learn does."""
    from scipy.optimize import curve_fit

    def curve(x, a, b):
        return 1.0 / (1.0 + a * x ** (2 * b))

    xv = np.linspace(0, spread * 3, 300)
    yv = np.zeros(xv.shape)
    yv[xv < min_dist] = 1.0
    yv[xv >= min_dist] = np.exp(-(xv[xv >= min_dist] - min_dist) / spread)
    params, _ = curve_fit(curve, xv, yv)
    return float(params[0]), float(params[1])


def fuzzy_graph(knn_indices, knn_dists, *, fix_self_nn=False, num_threads=1, device="cpu"):
    """umap-learn's fuzzy simplicial set of a kNN table, as a symmetric CSR matrix (float32).

    By umap-learn's convention each row of the table starts with the node itself (column 0 is skipped in the
    bandwidth search, whatever it holds). With fix_self_nn=True the table holds neighbours only, and each row gets
    the node itself first (distance 0). Indices are integers in [-1, n); -1 marks a missing neighbour, which counts
    nowhere (its distance is ignored). A row may not name the same neighbour twice. Distances are finite and
    non-negative.
    """
    num_threads = _count("num_threads", num_threads, 1)
    if device not in ("cpu", "cuda"):
        raise ValueError('device must be "cpu" or "cuda"')
    knn_indices, knn_dists = _knn_table(knn_indices, knn_dists, device)
    ptr, idx, w = _core.fuzzy_graph_csr(
        knn_indices, knn_dists, bool(fix_self_nn), num_threads, 1 if device == "cuda" else 0
    )
    n = knn_indices.shape[0]
    return sp.csr_matrix((w, idx, ptr), shape=(n, n))


def _knn_table(knn_indices, knn_dists, device="cpu"):
    """The kNN table as contiguous int64 / float32 arrays, checked as fuzzy_graph's docstring says. For the CUDA
    device int32 indices stay int32 and the values are checked there (no widening copy, no scans of the table)."""
    knn_indices = np.asarray(knn_indices)
    if not np.issubdtype(knn_indices.dtype, np.integer):
        raise TypeError("knn_indices must be an integer array")
    cuda = device == "cuda"
    keep = cuda and (knn_indices.dtype == np.int32 or knn_indices.dtype == np.int64)
    knn_indices = np.ascontiguousarray(knn_indices, dtype=knn_indices.dtype if keep else np.int64)
    knn_dists = np.ascontiguousarray(knn_dists, dtype=np.float32)
    if knn_indices.ndim != 2 or knn_indices.shape != knn_dists.shape:
        raise ValueError(
            "knn_indices and knn_dists must be 2-D arrays of the same shape"
        )
    n, k = knn_indices.shape
    if k < 1:
        raise ValueError("the kNN table needs at least one column")
    if n > MAX_NODES:
        raise ValueError(f"at most {MAX_NODES} nodes")
    if cuda:
        return knn_indices, knn_dists
    if knn_indices.size and (knn_indices.min() < -1 or knn_indices.max() >= n):
        raise ValueError("knn_indices must lie in [-1, n)")
    _finite(knn_dists, "knn_dists")
    if knn_dists.size and knn_dists.min() < 0:
        raise ValueError("knn_dists must be non-negative")
    return knn_indices, knn_dists


def _anchor(data, seed):
    """PCA coordinates of up to 16,384 sampled rows, scaled into [0, 10] with one factor for both axes, so they keep
    the PCA's shape (umap-learn scales each axis by itself): they orient the layout and place the coarsest level.

    Exact PCA of the sample (umap-learn uses a randomized SVD); the sign of each axis puts its largest loading
    positive, as scikit-learn's PCA does. `data` must be finite (checked by the caller).
    """
    n = data.shape[0]
    if n > ANCHOR_SAMPLE:
        sample = np.sort(
            np.random.default_rng(seed).choice(n, size=ANCHOR_SAMPLE, replace=False)
        ).astype(np.int64)
        x = np.asarray(data[sample], dtype=np.float64)
    else:
        sample = None
        x = np.asarray(data, dtype=np.float64)
    x = x - x.mean(axis=0)
    # coordinates of extreme magnitude are brought near 1 by a power of 2 (exact): the projection below is cast to
    # float32, where 1e40 is infinite and 1e-40 denormal. Other data are not touched, so their anchors stay the same.
    m = float(np.abs(x).max()) if x.size else 0.0
    if m > 1e30 or 0.0 < m < 1e-30:
        x = x * 2.0 ** -np.ceil(np.log2(m))
    _, v = np.linalg.eigh(x.T @ x)
    v = v[:, ::-1][:, :2]
    signs = np.sign(v[np.argmax(np.abs(v), axis=0), [0, 1]])
    signs[signs == 0] = 1.0
    a = (x @ (v * signs)).astype(np.float32)
    a -= a.min(axis=0)
    span = float(a.max())
    if span > 0.0:
        a *= np.float32(10.0 / span)
    if not np.isfinite(a).all():
        raise ValueError("the PCA of data is not finite")
    return np.ascontiguousarray(a), sample


def umap(
    data,
    *,
    graph=None,
    knn_indices=None,
    knn_dists=None,
    fix_self_nn=False,
    min_dist=0.1,
    spread=1.0,
    n_epochs=None,
    init_scale=0.15,
    learning_rate=1.0,
    repulsion_strength=1.0,
    negative_sample_rate=5,
    negative_selection_range=200_000,
    seed=0,
    num_threads=1,
    pin_threads=True,
    device="cpu",
    devices=None,
    _kernel=0,
):
    """UMAP layout (n x 2, float32) of `data` (n x d, d >= 2: PCA or batch-corrected coordinates).

    Give the fuzzy graph (`graph`, e.g. scanpy's connectivities: symmetric, finite non-negative weights; symmetry
    is not checked) or a kNN table (`knn_indices`, `knn_dists`, see fuzzy_graph). `data` (finite) only orients the
    layout: the initialization is anchored on its PCA. Nodes without edges get NaN. n_epochs None: 500 up to 10,000
    nodes, else 1200 (umap-learn: 200); 0: the scaled initialization, no optimization. Runs of at most 10 epochs
    drop the edges a run of the default length would never use (umap-learn: those of its 200).

    init_scale: umap-learn's init_scale_factor, the size of the start against umap-learn 0.6's (default 0.15,
    umap-learn's 1). From the smaller start, groups loosely tied to the rest end next to it, as in the 0.5
    layout; at 1 they end nearer their distance in `data`, some far out. init_scale=1, n_epochs=200 are
    umap-learn 0.6's settings.

    pin_threads: when `num_threads` equals the number of CPUs the calling thread may run on (a pool task, or
    num_threads=len(os.sched_getaffinity(0))), each thread runs on one of those CPUs during the call, and every
    thread gets the CPU set back afterwards. Unpinned threads are now and then stacked on one core, which makes a
    run several times slower. With fewer threads than CPUs nothing is pinned. Pass False to never pin.

    device: "cpu", or "cuda" for the current CUDA device: from a kNN table the graph, the initialization and the
    layout are computed there and the table goes up once; a given graph is copied up once. num_threads is not used.

    devices (device="cuda"): None, the current device; k, the first k devices (gpu_count()); or a list of device
    numbers. The first builds the graph and the initialization; every layout of at least 2^20 nodes is split over
    all of them by rows, each GPU holding all the coordinates (n x 8 bytes each, plus its share of the graph).
    The result is the same to the bit on any number of the same GPUs. The caller's current device is restored.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError('device must be "cpu" or "cuda"')
    data = np.asarray(data)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("data must be an n x d array with d >= 2")
    n = data.shape[0]
    if n > MAX_NODES:
        raise ValueError(f"at most {MAX_NODES} nodes")
    num_threads = _count("num_threads", num_threads, 1)
    n_epochs = -1 if n_epochs is None else _count("n_epochs", n_epochs, 0)
    nsr = _count("negative_sample_rate", negative_sample_rate, 0)
    nsel = _count("negative_selection_range", negative_selection_range, 1)
    min_dist = _real("min_dist", min_dist, False)
    spread = _real("spread", spread, True)
    learning_rate = _real("learning_rate", learning_rate, True)
    # 0 would make the start's size 0 (init_scale x log2(repulsion_strength + 1)): every node at the origin
    repulsion_strength = _real("repulsion_strength", repulsion_strength, True)
    init_scale = _real("init_scale", init_scale, True)
    _finite(data, "data")
    devs = _devices(devices, device)
    own = graph is None  # built here: a valid CSR graph by construction
    if graph is None:
        if knn_indices is None or knn_dists is None:
            raise ValueError("give graph, or knn_indices and knn_dists")
        if device == "cuda":
            knn_indices, knn_dists = _knn_table(knn_indices, knn_dists, device)
            if knn_indices.shape[0] != n:
                raise ValueError(f"the kNN table has {knn_indices.shape[0]} rows, data has {n}")
            if n == 0:
                return np.empty((0, 2), dtype=np.float32)
            a, b = find_ab_params(spread, min_dist)
            anchor, sample = _anchor(data, seed)
            return _core.layout_knn(
                knn_indices,
                knn_dists,
                bool(fix_self_nn),
                anchor,
                sample,
                a,
                b,
                n_epochs,
                repulsion_strength,
                learning_rate,
                nsr,
                nsel,
                int(seed) & 0xFFFFFFFFFFFFFFFF,
                init_scale,
                devs,
            )
        graph = fuzzy_graph(
            knn_indices, knn_dists, fix_self_nn=fix_self_nn, num_threads=num_threads, device=device
        )
    graph = sp.csr_matrix(graph)
    if graph.shape != (n, n):
        raise ValueError(f"graph is {graph.shape}, data has {n} rows")
    # the whole structure before anything reads it: indptr from 0, non-decreasing, up to nnz; indices in [0, n)
    if not own:
        graph.check_format(full_check=True)
        if not graph.has_canonical_format:
            graph = graph.copy()
            graph.sum_duplicates()
    w = np.ascontiguousarray(graph.data, dtype=np.float32)
    if not own and (not np.isfinite(w).all() or (w < 0).any()):
        raise ValueError("graph weights must be finite and non-negative")
    if n == 0:
        return np.empty((0, 2), dtype=np.float32)
    a, b = find_ab_params(spread, min_dist)
    anchor, sample = _anchor(data, seed)
    return _core.layout(
        np.ascontiguousarray(graph.indptr, dtype=np.int64),
        np.ascontiguousarray(graph.indices, dtype=np.int32),
        w,
        anchor,
        sample,
        a,
        b,
        n_epochs,
        repulsion_strength,
        learning_rate,
        nsr,
        nsel,
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        num_threads,
        int(_kernel),
        bool(pin_threads),
        init_scale,
        1 if device == "cuda" else 0,
        devs,
    )
