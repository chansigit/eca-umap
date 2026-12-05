"""eca-umap: UMAP layouts after umap-learn 0.6's layout pipeline (recursive initialization + Adam), on the CPU.

    eca_umap.umap(data, graph=connectivities, min_dist=0.5, num_threads=16)

The result depends on the seed, not on the number of threads.
"""

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from . import _core

__version__ = "0.1.0"
__all__ = ["umap", "fuzzy_graph", "find_ab_params", "kernel_name", "gpu_info"]

ANCHOR_SAMPLE = 16384


def kernel_name():
    """The epoch kernel chosen for this CPU (ECA_UMAP_ARCH overrides it)."""
    return _core.kernel_name()


def gpu_info():
    """(available, the CUDA device's name or why there is none): what umap(device="cuda") would use."""
    return _core.gpu_info()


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

    By umap-learn's convention each row of the table starts with the node itself. With fix_self_nn=True the
    table holds neighbours only, and each row gets the node itself first (distance 0).
    """
    knn_indices = np.ascontiguousarray(knn_indices, dtype=np.int64)
    knn_dists = np.ascontiguousarray(knn_dists, dtype=np.float32)
    if knn_indices.ndim != 2 or knn_indices.shape != knn_dists.shape:
        raise ValueError(
            "knn_indices and knn_dists must be 2-D arrays of the same shape"
        )
    n = knn_indices.shape[0]
    if knn_indices.size and (knn_indices.min() < -1 or knn_indices.max() >= n):
        raise ValueError("knn_indices must lie in [-1, n)")
    if not np.isfinite(knn_dists).all():
        raise ValueError("knn_dists must be finite")
    if device not in ("cpu", "cuda"):
        raise ValueError('device must be "cpu" or "cuda"')
    ptr, idx, w = _core.fuzzy_graph_csr(
        knn_indices, knn_dists, bool(fix_self_nn), int(num_threads), 1 if device == "cuda" else 0
    )
    return sp.csr_matrix((w, idx, ptr), shape=(n, n))


def _anchor(data, seed):
    """PCA coordinates of up to 16,384 sampled rows, scaled into [0, 10] with one factor for both axes, so they keep
    the PCA's shape (umap-learn scales each axis by itself): they orient the layout and place the coarsest level.

    Exact PCA of the sample (umap-learn uses a randomized SVD); the sign of each axis puts its largest loading
    positive, as scikit-learn's PCA does.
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
    if not np.isfinite(x).all():
        raise ValueError("data must be finite")
    x = x - x.mean(axis=0)
    _, v = np.linalg.eigh(x.T @ x)
    v = v[:, ::-1][:, :2]
    signs = np.sign(v[np.argmax(np.abs(v), axis=0), [0, 1]])
    signs[signs == 0] = 1.0
    a = (x @ (v * signs)).astype(np.float32)
    a -= a.min(axis=0)
    span = float(a.max())
    if span > 0.0:
        a *= np.float32(10.0 / span)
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
    _kernel=0,
):
    """UMAP layout (n x 2, float32) of `data` (n x d, d >= 2: PCA or batch-corrected coordinates).

    Give the fuzzy graph (`graph`, e.g. scanpy's connectivities) or a kNN table (`knn_indices`, `knn_dists`,
    see fuzzy_graph). `data` only orients the layout: the initialization is anchored on its PCA. Nodes without
    edges get NaN. n_epochs None: 500 up to 10,000 nodes, else 1200 (umap-learn: 200).

    init_scale: umap-learn's init_scale_factor, the size of the start against umap-learn 0.6's (default 0.15,
    umap-learn's 1). From the smaller start, groups loosely tied to the rest end next to it, as in the 0.5
    layout; at 1 they end nearer their distance in `data`, some far out. init_scale=1, n_epochs=200 are
    umap-learn 0.6's settings.

    pin_threads: when `num_threads` equals the number of CPUs the calling thread may run on (a pool task, or
    num_threads=len(os.sched_getaffinity(0))), each thread runs on one of those CPUs during the call, and every
    thread gets the CPU set back afterwards. Unpinned threads are now and then stacked on one core, which makes a
    run several times slower. With fewer threads than CPUs nothing is pinned. Pass False to never pin.

    device: "cpu", or "cuda" for the optimization on the current CUDA device (the graph and the initialization
    are still computed on the CPU with num_threads).
    """
    if device not in ("cpu", "cuda"):
        raise ValueError('device must be "cpu" or "cuda"')
    data = np.asarray(data)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("data must be an n x d array with d >= 2")
    n = data.shape[0]
    if graph is None:
        if knn_indices is None or knn_dists is None:
            raise ValueError("give graph, or knn_indices and knn_dists")
        graph = fuzzy_graph(
            knn_indices, knn_dists, fix_self_nn=fix_self_nn, num_threads=num_threads, device=device
        )
    graph = sp.csr_matrix(graph)
    if graph.shape != (n, n):
        raise ValueError(f"graph is {graph.shape}, data has {n} rows")
    if not graph.has_canonical_format:
        graph = graph.copy()
        graph.sum_duplicates()
    w = np.asarray(graph.data, dtype=np.float32)
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("graph weights must be finite and non-negative")
    if not (np.isfinite(init_scale) and init_scale > 0):
        raise ValueError("init_scale must be finite and greater than zero")
    a, b = find_ab_params(float(spread), float(min_dist))
    anchor, sample = _anchor(data, seed)
    return _core.layout(
        np.asarray(graph.indptr, dtype=np.int64),
        np.asarray(graph.indices, dtype=np.int32),
        w,
        anchor,
        sample,
        a,
        b,
        0 if n_epochs is None else int(n_epochs),
        float(repulsion_strength),
        float(learning_rate),
        int(negative_sample_rate),
        int(negative_selection_range),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        int(num_threads),
        int(_kernel),
        bool(pin_threads),
        float(init_scale),
        1 if device == "cuda" else 0,
    )
