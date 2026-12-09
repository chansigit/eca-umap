"""The C interface (eca_umap.h, libeca_umap.so) through ctypes: the fuzzy graph and the layout the same as the Python
package's, bit for bit, for any number of threads; the cap protocol; the argument checks. And the parts it shares
with the package since 0.1.5: the fit of a, b against scipy's, the anchor's sample and PCA."""

import ctypes
import os

import numpy as np
import pytest
import scipy.sparse as sp

import eca_umap
from eca_umap import _core

LIB = ctypes.CDLL(os.path.join(os.path.dirname(eca_umap.__file__), "libeca_umap.so"))
F32 = np.ctypeslib.ndpointer(np.float32, flags="C")
I32 = np.ctypeslib.ndpointer(np.int32, flags="C")
I64 = np.ctypeslib.ndpointer(np.int64, flags="C")
c = ctypes
LIB.eca_umap_version.restype = c.c_char_p
LIB.eca_umap_init.restype = c.c_char_p
LIB.eca_umap_fuzzy_graph.restype = c.c_int64
LIB.eca_umap_fuzzy_graph.argtypes = [
    I32,
    F32,
    c.c_int64,
    c.c_int,
    c.c_int,
    c.c_int,
    I64,
    I32,
    F32,
    c.c_int64,
    c.c_char_p,
    c.c_int,
]
LIB.eca_umap_layout.argtypes = [
    F32,
    c.c_int64,
    c.c_int,
    I64,
    I32,
    F32,
    c.c_double,
    c.c_double,
    c.c_int,
    c.c_double,
    c.c_double,
    c.c_double,
    c.c_int,
    c.c_int64,
    c.c_uint64,
    c.c_int,
    F32,
    c.c_char_p,
    c.c_int,
]


def blobs(n, dim=10, seed=0):
    g = np.random.default_rng(seed)
    return (
        g.normal(scale=8.0, size=(3, dim))[g.integers(0, 3, n)]
        + g.normal(size=(n, dim))
    ).astype(np.float32)


def knn(X, k=15):
    from scipy.spatial import cKDTree

    d, i = cKDTree(X).query(X, k)
    return i.astype(np.int32), d.astype(np.float32)


def c_graph(idx, dist, fix_self, threads, cap=None):
    n, k = idx.shape
    cap = 2 * n * (k + fix_self) if cap is None else cap
    ptr, gi, gw, err = (
        np.empty(n + 1, np.int64),
        np.empty(cap, np.int32),
        np.empty(cap, np.float32),
        c.create_string_buffer(256),
    )
    nnz = LIB.eca_umap_fuzzy_graph(
        idx, dist, n, k, fix_self, threads, ptr, gi, gw, cap, err, 256
    )
    return nnz, ptr, gi[: max(nnz, 0)], gw[: max(nnz, 0)], err.value


def c_layout(
    X,
    G,
    threads,
    seed=0,
    n_epochs=-1,
    min_dist=0.1,
    spread=1.0,
    init_scale=0.15,
    lr=1.0,
    gamma=1.0,
    nsr=5,
    nsel=200_000,
):
    G = sp.csr_matrix(G)
    xy, err = np.empty((X.shape[0], 2), np.float32), c.create_string_buffer(256)
    rc = LIB.eca_umap_layout(
        X,
        X.shape[0],
        X.shape[1],
        G.indptr.astype(np.int64),
        G.indices.astype(np.int32),
        G.data.astype(np.float32),
        min_dist,
        spread,
        n_epochs,
        init_scale,
        lr,
        gamma,
        nsr,
        nsel,
        seed,
        threads,
        xy,
        err,
        256,
    )
    return rc, xy, err.value


def test_identity():
    assert LIB.eca_umap_abi() == 1
    assert LIB.eca_umap_version().decode() == eca_umap.__version__
    assert LIB.eca_umap_init() is None


@pytest.mark.parametrize("fix_self", [0, 1])
def test_graph_same_as_python(fix_self):
    X = blobs(3000)
    idx, dist = knn(X, 16)
    if fix_self:
        idx, dist = np.ascontiguousarray(idx[:, 1:]), np.ascontiguousarray(dist[:, 1:])
    idx[5, 3] = -1  # a missing neighbour
    ref = eca_umap.fuzzy_graph(
        idx.astype(np.int64), dist, fix_self_nn=bool(fix_self), num_threads=2
    )
    assert np.array_equal(
        ref.toarray(),
        eca_umap.fuzzy_graph(idx, dist, fix_self_nn=bool(fix_self)).toarray(),
    )
    for t in (1, 3, 4):
        nnz, ptr, gi, gw, _ = c_graph(idx, dist, fix_self, t)
        assert nnz == ref.nnz and nnz % 2 == 0
        assert (
            np.array_equal(ptr, ref.indptr)
            and np.array_equal(gi, ref.indices)
            and np.array_equal(gw, ref.data)
        )


def test_graph_cap_and_errors():
    idx, dist = knn(blobs(500))
    nnz = c_graph(idx, dist, 0, 2)[0]
    assert c_graph(idx, dist, 0, 2, cap=nnz - 1)[0] == -nnz
    assert c_graph(idx, dist, 0, 2, cap=nnz)[0] == nnz
    bad = idx.copy()
    bad[7, 4] = bad[7, 3]
    r = c_graph(bad, dist, 0, 2)
    assert r[0] == -1 and b"row 7" in r[4]
    for n, k, t in [(-1, 15, 1), (500, 0, 1), (500, 15, 0), (2**31, 15, 1)]:
        err = c.create_string_buffer(256)
        out = (
            np.empty(n + 1 if 0 <= n < 1000 else 1, np.int64),
            np.empty(1, np.int32),
            np.empty(1, np.float32),
        )
        assert LIB.eca_umap_fuzzy_graph(idx, dist, n, k, 0, t, *out, 0, err, 256) == -1
        assert err.value.startswith(b"eca_umap: ")


@pytest.mark.parametrize(
    "n,epochs", [(3000, -1), (20_000, 5)]
)  # 20,000: the anchor on a sample of 16,384 rows
def test_layout_same_as_python(n, epochs):
    X = blobs(n)
    G = eca_umap.fuzzy_graph(*knn(X), num_threads=4)
    kw = dict(
        min_dist=0.3,
        spread=1.2,
        init_scale=0.5,
        learning_rate=0.8,
        repulsion_strength=1.5,
        negative_sample_rate=4,
        negative_selection_range=1000,
        seed=7,
    )
    ref = eca_umap.umap(
        X, graph=G, n_epochs=None if epochs < 0 else epochs, num_threads=2, **kw
    )
    for t in (1, 3):
        rc, xy, err = c_layout(
            X,
            G,
            t,
            seed=7,
            n_epochs=epochs,
            min_dist=0.3,
            spread=1.2,
            init_scale=0.5,
            lr=0.8,
            gamma=1.5,
            nsr=4,
            nsel=1000,
        )
        assert rc == 0, err
        assert np.array_equal(xy, ref)


def test_layout_errors():
    X = blobs(300)
    G = eca_umap.fuzzy_graph(*knn(X))
    for kw in [
        dict(min_dist=-1.0),
        dict(spread=0.0),
        dict(init_scale=float("nan")),
        dict(lr=0.0),
        dict(gamma=0.0),
        dict(n_epochs=-2),
        dict(nsr=-1),
        dict(nsel=0),
        dict(threads=0),
    ]:
        t = kw.pop("threads", 1)
        rc, _, err = c_layout(X, G, t, **kw)
        assert rc == 1 and err.startswith(b"eca_umap: ")
    rc, _, err = c_layout(np.ascontiguousarray(X[:, :1]), G, 1)
    assert rc == 1


def test_ab_params_fit_as_scipy():
    from scipy.optimize import curve_fit

    for spread, min_dist in [
        (1.0, 0.1),
        (1.0, 0.5),
        (1.0, 0.0),
        (2.0, 0.3),
        (0.5, 0.05),
        (3.0, 1.5),
    ]:
        xv = np.linspace(0, spread * 3, 300)
        yv = np.where(xv < min_dist, 1.0, np.exp(-(xv - min_dist) / spread))
        want, _ = curve_fit(lambda x, a, b: 1.0 / (1.0 + a * x ** (2 * b)), xv, yv)
        got = np.array(eca_umap.find_ab_params(spread, min_dist))
        assert np.allclose(got, want, rtol=1e-5), (spread, min_dist, got, want)


def test_anchor_sample_and_threads():
    s = _core.sample_rows(100_000, 3, 16384)
    assert (
        len(s) == 16384
        and len(np.unique(s)) == 16384
        and (np.diff(s) > 0).all()
        and s[-1] < 100_000
    )
    assert _core.sample_rows(16384, 3, 16384) is None
    assert not np.array_equal(s, _core.sample_rows(100_000, 4, 16384))
    X = blobs(5000, dim=40)
    a1 = _core.pca_anchor(X, 1)
    assert np.array_equal(a1, _core.pca_anchor(X, 5))
    assert a1.min() == 0 and a1.max() == 10
    # the axes are the PCA's (numpy's eigh), up to rounding
    x = X.astype(np.float64) - X.mean(0)
    v = np.linalg.eigh(x.T @ x)[1][:, ::-1][:, :2]
    v *= np.sign(v[np.argmax(np.abs(v), 0), [0, 1]])
    p = x @ v
    p = (p - p.min(0)) * (10 / (p - p.min(0)).max())
    assert np.abs(p - a1).max() < 1e-4
