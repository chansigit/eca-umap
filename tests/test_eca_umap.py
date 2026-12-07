"""eca-umap's tests. Reference values from umap-learn 0.6 are stored in data/umap06.npz (bench/make_fixtures.py)."""

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import eca_umap
from eca_umap import _core

F = np.load(Path(__file__).parent / "data" / "umap06.npz")


def blobs(n, centres=3, dim=10, sep=8.0, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.normal(scale=sep, size=(centres, dim))
    lab = rng.integers(0, centres, n)
    return (c[lab] + rng.normal(size=(n, dim))).astype(np.float32), lab


def knn(X, k):
    idx, dist = [], []
    for r in range(0, X.shape[0], 1000):  # 1,000 rows at a time: the same values, bounded memory
        d = np.sqrt(np.maximum(((X[r:r + 1000, None, :] - X[None, :, :]) ** 2).sum(-1), 0))
        i = np.argsort(d, axis=1, kind="stable")[:, :k]
        idx.append(i)
        dist.append(np.take_along_axis(d, i, 1))
    idx, dist = np.concatenate(idx), np.concatenate(dist)
    idx[:, 0] = np.arange(X.shape[0])  # duplicates: the cell itself first
    dist[:, 0] = 0.0
    return idx.astype(np.int64), dist.astype(np.float32)


def graph_of(X, k=15):
    return eca_umap.fuzzy_graph(*knn(X, k), num_threads=2)


def csr_parts(G):
    G = sp.csr_matrix(G)
    return np.asarray(G.indptr, np.int64), G.indices.astype(np.int32), G.data.astype(np.float32)


def test_fuzzy_graph_matches_umap_learn():
    G = eca_umap.fuzzy_graph(F["knn_idx"], F["knn_dist"], num_threads=3)
    assert np.array_equal(G.indptr, F["G_ptr"])
    assert np.array_equal(G.indices, F["G_idx"])
    assert np.array_equal(G.data, F["G_w"])


def test_threads_do_not_change_the_graph():
    # from 8,192 nodes on the transpose splits the columns among the threads; the union counts rows in parallel
    from scipy.spatial import cKDTree

    X, _ = blobs(20000)
    d, i = cKDTree(X).query(X, k=15)
    ref = eca_umap.fuzzy_graph(i, d.astype(np.float32), num_threads=1)
    for t in (2, 3, 8):
        G = eca_umap.fuzzy_graph(i, d.astype(np.float32), num_threads=t)
        assert np.array_equal(G.indptr, ref.indptr) and np.array_equal(G.indices, ref.indices)
        assert np.array_equal(G.data, ref.data)


def test_fix_self_nn_prepends_the_cell():
    G0 = eca_umap.fuzzy_graph(F["knn_idx"], F["knn_dist"])
    G1 = eca_umap.fuzzy_graph(F["knn_idx"][:, 1:], F["knn_dist"][:, 1:], fix_self_nn=True)
    assert np.array_equal(G0.indptr, G1.indptr) and np.array_equal(G0.indices, G1.indices)
    assert np.array_equal(G0.data, G1.data)


def test_coarsening_matches_umap_learn():
    C = _core._coarsen(np.asarray(F["G_ptr"], np.int64), F["G_idx"].astype(np.int32), F["G_w"], None,
                       int(F["parts"]), 1, 2)
    assert np.array_equal(C["labels"], F["labels"])
    for (p, i, w), key in ((C["S"], "S"), (C["T"], "T")):
        assert np.array_equal(p, F[f"{key}_ptr"]) and np.array_equal(i, F[f"{key}_idx"])
        assert np.array_equal(w, F[f"{key}_w"])


def test_alpha_schedules_match_umap_learn():
    keys = [k for k in F.files if k.startswith("alpha_")]
    assert keys
    for key in keys:
        _, E, a0, good = key.split("_")
        np.testing.assert_allclose(_core._alpha_schedule(int(E), float(a0), good == "1"), F[key], rtol=0, atol=1e-15)


def test_closed_form_schedule_close_to_counters():
    rng = np.random.default_rng(1)
    w = np.concatenate([rng.random(20000), [1.0, 0.5, 1 / 3, 0.25, 0.2]]).astype(np.float32)
    for E, nsr in ((200, 5), (500, 5), (98, 1)):
        fc, gc = _core._schedule(w, E, nsr, True)
        fx, gx = _core._schedule(w, E, nsr, False)
        assert np.abs(fc - fx).max() <= 1 and np.mean(fc != fx) < 1e-3
        assert np.abs(gc - gx).max() <= 4 and np.mean(gc != gx) < 1e-3
        assert abs(int(gc.sum()) - int(gx.sum())) <= 5


# With hard negatives (nsel 500) only 4 epochs: a cell's rank in the projection can swap with a nearly tied one's, and
# the layouts part ways (docs/experiments.md). The kernel's math is off by up to 1.4e-4; Adam's first steps amplify
# that for cells whose forces nearly cancel, hence the max of 1e-2 against moves of 0.4 to 1. A wrong lane or negative
# would move most cells (the median) or some by a whole step (the max).
@pytest.mark.parametrize("nsel,epochs", [(200_000, 9), (500, 5)])
def test_kernel_matches_the_port(nsel, epochs):
    X, _ = blobs(3000)
    ptr, idx, w = csr_parts(graph_of(X))
    xy0 = (np.random.default_rng(0).normal(size=(3000, 2)) * 10).astype(np.float32)
    a, b = eca_umap.find_ab_params(1.0, 0.5)
    out = []
    for kernel in (2, 0):  # the line-by-line port on the closed-form schedule; the optimized kernel
        xy = xy0.copy()
        _core._optimize(ptr, idx, w, xy, a, b, epochs, 1.0, 1.0, 5, nsel, True, False, 3, 2, kernel)
        out.append(xy)
    d = np.abs(out[0] - out[1])
    assert d.max() < 1e-2 and np.median(d) < 1e-5
    assert np.abs(out[0] - xy0).max() > 0.01


def test_threads_do_not_change_the_layout():
    X, _ = blobs(3000)
    G = graph_of(X)
    ys = [eca_umap.umap(X, graph=G, seed=4, num_threads=t) for t in (1, 2, 3, 8)]
    assert all(np.array_equal(ys[0], y) for y in ys[1:])
    assert not np.array_equal(ys[0], eca_umap.umap(X, graph=G, seed=5, num_threads=2))


def test_threads_do_not_change_the_hard_negatives():
    # the projection order of the hard negatives (nsel below n) is sorted in parallel from 4,097 nodes on
    X, _ = blobs(6000)
    G = graph_of(X)
    ys = [eca_umap.umap(X, graph=G, seed=4, n_epochs=60, negative_selection_range=1000, num_threads=t)
          for t in (1, 2, 3, 8)]
    assert all(np.array_equal(ys[0], y) for y in ys[1:])


@pytest.mark.parametrize("n", [5000, 40_000, 200_003])
def test_hard_negative_order_is_a_stable_bucket_sort(n):
    # the window's projection order: nodes by bucket, inside a bucket by id, at every thread count (so every
    # chunking of the counting sort); repeated points included
    rng = np.random.default_rng(n)
    xy = rng.normal(size=(n, 2)).astype(np.float32)
    xy[::7] = xy[0]
    theta = 2.0
    c, s = np.float32(np.cos(theta)), np.float32(np.sin(theta))
    key = xy[:, 0] * c + xy[:, 1] * s
    B = min(16384, max(16, n // 8))
    kmin, kmax = key.min(), key.max()
    bucket = np.clip(((key - kmin) * (np.float32(B) / (kmax - kmin))).astype(np.int64), 0, B - 1)
    want = np.argsort(bucket, kind="stable")
    for t in (1, 2, 3, 8):
        assert np.array_equal(_core._projection_order(xy, theta, t), want)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs signal.setitimer")
def test_a_signal_handler_ends_the_layout():
    # Python's signal handlers run between the CPU's epochs (main thread): Ctrl-C's KeyboardInterrupt, here a
    # handler's own exception; without the check the layout would run for minutes. A pinned team (one thread per
    # CPU) gives the handler the caller's own CPUs and all of them back after the throw; the next call is as before.
    class Stop(Exception):
        pass

    cpus = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    seen = []

    def stop(*_):
        if cpus is not None:
            seen.append(os.sched_getaffinity(0))
        raise Stop

    X, _ = blobs(3000)
    G = graph_of(X)
    eca_umap.find_ab_params(1.0, 0.1)  # its first call imports scipy.optimize: the alarm must land in the layout
    T = len(cpus) if cpus and len(cpus) >= 2 else 2
    old = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        t = time.perf_counter()
        with pytest.raises(Stop) as e:
            eca_umap.umap(X, graph=G, n_epochs=300_000, num_threads=T)
        assert time.perf_counter() - t < 5
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert any(f.filename.endswith("_core.pyx") for f in traceback.extract_tb(e.value.__traceback__))
    if cpus is not None:
        assert seen == [cpus] and os.sched_getaffinity(0) == cpus
    assert np.array_equal(eca_umap.umap(X, graph=G, seed=4, num_threads=2),
                          eca_umap.umap(X, graph=G, seed=4, num_threads=1))


@pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 2, reason="needs 2 or more CPUs"
)
def test_pinned_threads_leave_the_callers_cpus_alone():
    X, _ = blobs(3000)
    G = graph_of(X)
    before = os.sched_getaffinity(0)
    pinned = eca_umap.umap(X, graph=G, seed=4, num_threads=len(before))  # one thread per CPU: pinned
    assert os.sched_getaffinity(0) == before
    assert np.array_equal(pinned, eca_umap.umap(X, graph=G, seed=4, num_threads=2, pin_threads=False))


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 2, reason="needs 2 or more CPUs")
def test_pinned_threads_each_keep_a_cpu_of_their_own():
    # libgomp ends the threads a smaller team leaves out and starts new ones later, which inherit the pinned calling
    # thread's single CPU; so while pinned, every parallel region must use the whole team (team() in eca_umap.hpp)
    X, _ = blobs(3000)
    G = graph_of(X)
    samples, done = [], threading.Event()

    def sample():
        while not done.is_set():
            single = []
            for t in os.listdir("/proc/self/task"):
                try:
                    with open(f"/proc/self/task/{t}/status") as f:
                        allowed = f.read().split("Cpus_allowed_list:")[1].split()[0]
                except (OSError, IndexError):
                    continue
                if "," not in allowed and "-" not in allowed:
                    single.append(allowed)
            samples.append(single)

    th = threading.Thread(target=sample)
    th.start()
    try:
        eca_umap.umap(X, graph=G, seed=4, num_threads=len(os.sched_getaffinity(0)))
    finally:
        done.set()
        th.join()
    assert any(samples), "no pinned thread seen"
    assert all(len(s) == len(set(s)) for s in samples), "two threads pinned to one CPU"


def test_blobs_are_separated():
    X, lab = blobs(3000, sep=10.0)
    Y = eca_umap.umap(X, graph=graph_of(X), num_threads=2)
    assert Y.shape == (3000, 2) and Y.dtype == np.float32 and np.isfinite(Y).all()
    c = np.stack([Y[lab == k].mean(0) for k in range(3)])
    spread = max(np.percentile(np.linalg.norm(Y[lab == k] - c[k], axis=1), 95) for k in range(3))
    gaps = [np.linalg.norm(c[i] - c[j]) for i in range(3) for j in range(i + 1, 3)]
    assert min(gaps) > 2 * spread


def test_from_knn_table_equals_from_graph():
    X, _ = blobs(1500)
    idx, dist = knn(X, 15)
    Y1 = eca_umap.umap(X, knn_indices=idx[:, 1:], knn_dists=dist[:, 1:], fix_self_nn=True, seed=2)
    Y2 = eca_umap.umap(X, graph=eca_umap.fuzzy_graph(idx, dist), seed=2)
    assert np.array_equal(Y1, Y2)


def test_isolated_nodes_get_nan():
    X, _ = blobs(2000)
    G = graph_of(X).tolil()
    G[0, :] = 0
    G[:, 0] = 0
    G = G.tocsr()
    G.eliminate_zeros()
    Y = eca_umap.umap(X, graph=G, num_threads=2)
    assert np.isnan(Y[0]).all() and np.isfinite(Y[1:]).all()


@pytest.mark.parametrize("n", [40, 1024, 1025, 2100])
def test_sizes(n):
    X, _ = blobs(n, dim=6)
    Y = eca_umap.umap(X, graph=graph_of(X, k=min(15, n)), num_threads=2)
    assert Y.shape == (n, 2) and np.isfinite(Y).all()


def test_anchor_sampling(monkeypatch):
    monkeypatch.setattr(eca_umap, "ANCHOR_SAMPLE", 500)
    X, lab = blobs(2500, sep=10.0)
    Y = eca_umap.umap(X, graph=graph_of(X), num_threads=2)
    assert np.isfinite(Y).all()
    c = np.stack([Y[lab == k].mean(0) for k in range(3)])
    assert min(np.linalg.norm(c[i] - c[j]) for i in range(3) for j in range(i + 1, 3)) > 1.0


def test_disconnected_components_and_duplicates():
    X, lab = blobs(2000, centres=2, sep=50.0)
    same = np.flatnonzero(lab == 0)[:41]
    X[same] = X[same[0]]  # 41 identical cells
    idx, dist = knn(X, 15)
    assert (lab[idx] == lab[:, None]).all()  # no edge between the two blobs
    Y = eca_umap.umap(X, knn_indices=idx, knn_dists=dist, num_threads=2)
    assert np.isfinite(Y).all()


def test_a_group_on_an_axis_of_its_own_stays_near():
    # 100 cells far out along an axis of their own, tied to one blob by a thin bridge: the PCA's second axis is that
    # group against the rest, along which the rest is narrow. Scaling each anchor axis by itself, as umap-learn
    # does, put the group 5 to 6 x r90 from the layout's median; one factor for both axes keeps it near 3 at
    # umap-learn's start size (docs/experiments.md, "Groups thrown far from the rest"), and the smaller default start
    # puts it next to the rest, about 1.1 ("More compact").
    rng = np.random.default_rng(0)
    e = np.eye(10)
    X = np.concatenate([
        rng.normal(size=(1420, 10)),
        rng.normal(size=(1420, 10)) + 12 * e[0],
        rng.normal(size=(100, 10)) + 40 * e[1],
        np.linspace(0, 1, 60)[:, None] * 40 * e[1] + 0.3 * rng.normal(size=(60, 10)),
    ]).astype(np.float32)
    G = graph_of(X)
    for kw, limit in (({}, 2.0), ({"init_scale": 1.0}, 4.0)):
        Y = eca_umap.umap(X, graph=G, num_threads=2, **kw).astype(np.float64)
        r = np.linalg.norm(Y - np.median(Y, 0), axis=1)
        assert r.max() / np.quantile(r, 0.9) < limit, kw


@pytest.mark.skipif(shutil.which("objdump") is None, reason="needs objdump (binutils)")
def test_newer_instructions_only_in_their_kernels():
    # The kernels for newer CPUs are separate objects built with their own -march; an inline function or template
    # they instantiate, if the linker kept their copy, would run newer instructions on any CPU (bench/isa_check.py).
    check = Path(__file__).parent.parent / "bench" / "isa_check.py"
    r = subprocess.run([sys.executable, str(check), _core.__file__], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_rejects_bad_input():
    X, _ = blobs(200)
    G = graph_of(X)
    with pytest.raises(ValueError):
        eca_umap.umap(X[:, :1], graph=G)
    with pytest.raises(ValueError):
        eca_umap.umap(X[:100], graph=G)
    bad = G.copy()
    bad.data[0] = -1.0
    with pytest.raises(ValueError):
        eca_umap.umap(X, graph=bad)
    with pytest.raises(ValueError):
        eca_umap.umap(X)
    for s in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            eca_umap.umap(X, graph=G, init_scale=s)


def test_rejects_malformed_input():
    X, _ = blobs(200)
    G = graph_of(X)
    idx, dist = knn(X, 15)
    for t in (0, -1, 0.5, True):
        with pytest.raises((ValueError, TypeError)):
            eca_umap.umap(X, graph=G, num_threads=t)
        with pytest.raises((ValueError, TypeError)):
            eca_umap.fuzzy_graph(idx, dist, num_threads=t)
    # a CSR graph naming node n (sorted, one entry: canonical), and one naming -1
    for c in (200, -1):
        bad = sp.csr_matrix((np.ones(1, np.float32), np.array([c]), np.r_[0, np.ones(200, int)]), shape=(200, 200))
        with pytest.raises(ValueError):
            eca_umap.umap(X, graph=bad)
    with pytest.raises(TypeError):  # float neighbour ids are not truncated
        eca_umap.umap(X, knn_indices=idx.astype(np.float64), knn_dists=dist)
    rep = idx.copy()
    rep[5, 2] = rep[5, 1]  # row 5 names its nearest neighbour twice
    with pytest.raises(ValueError, match="row 5"):
        eca_umap.fuzzy_graph(rep, dist)
    neg = dist.copy()
    neg[3, 4] = -0.5
    with pytest.raises(ValueError):
        eca_umap.fuzzy_graph(idx, neg)
    with pytest.raises(ValueError):
        eca_umap.fuzzy_graph(idx[:, :0], dist[:, :0])
    bad_params = [{"min_dist": -0.1}, {"spread": 0.0}, {"learning_rate": float("inf")},
                  {"repulsion_strength": 0.0}, {"n_epochs": -1}, {"n_epochs": 2.5},
                  {"negative_sample_rate": -1}, {"negative_selection_range": 0}]
    for kw in bad_params:
        with pytest.raises((ValueError, TypeError)):
            eca_umap.umap(X, graph=G, **kw)
    with pytest.raises(OverflowError):  # the kernels' buffers would not fit int counts
        eca_umap.umap(X, graph=G, negative_sample_rate=10**9)


def test_nan_in_an_unsampled_row(monkeypatch):
    monkeypatch.setattr(eca_umap, "ANCHOR_SAMPLE", 100)
    X, _ = blobs(300)
    G = graph_of(X)
    sample = np.random.default_rng(0).choice(300, size=100, replace=False)
    X[np.setdiff1d(np.arange(300), sample)[0], 3] = np.nan
    with pytest.raises(ValueError, match="data must be finite"):
        eca_umap.umap(X, graph=G)


def test_n_epochs_zero_returns_the_initialization():
    X, _ = blobs(500)
    G = graph_of(X)
    Y0 = eca_umap.umap(X, graph=G, n_epochs=0)
    assert np.isfinite(Y0).all()
    assert np.array_equal(Y0, eca_umap.umap(X, graph=G, n_epochs=1))  # epoch 0 fires no edge either
    assert not np.array_equal(Y0, eca_umap.umap(X, graph=G))


def test_strided_csr_arrays_are_accepted():
    X, _ = blobs(300)
    G = graph_of(X)
    S = sp.csr_matrix((np.repeat(G.data, 2)[::2], G.indices, G.indptr), shape=G.shape)
    assert not S.data.flags.c_contiguous
    assert np.array_equal(eca_umap.umap(X, graph=S), eca_umap.umap(X, graph=G))


def test_missing_neighbours_count_nowhere():
    X, _ = blobs(300)
    idx, dist = knn(X, 15)
    idx[:, -1] = -1
    far = dist.copy()
    far[:, -1] = 99.0  # the distance of a missing neighbour must not move the bandwidth
    assert (eca_umap.fuzzy_graph(idx, dist) != eca_umap.fuzzy_graph(idx, far)).nnz == 0


def test_huge_coordinates_give_a_finite_anchor():
    X, _ = blobs(300)
    G = graph_of(X)
    assert np.isfinite(eca_umap.umap(X.astype(np.float64) * 1e40, graph=G)).all()
    # both brought to the same magnitude by an exact power of 2: the same layout
    big = eca_umap.umap(X.astype(np.float64) * 2.0**140, graph=G)
    assert np.array_equal(big, eca_umap.umap(X.astype(np.float64) * 2.0**-140, graph=G))


# ---------------------------------------------------------------- the CUDA path (skipped without a CUDA device)
cuda = pytest.mark.skipif(not eca_umap.gpu_info()[0], reason="needs a CUDA device")


def separated(Y, lab):
    c = np.stack([Y[lab == k].mean(0) for k in range(3)])
    spread = max(np.percentile(np.linalg.norm(Y[lab == k] - c[k], axis=1), 95) for k in range(3))
    return min(np.linalg.norm(c[i] - c[j]) for i in range(3) for j in range(i + 1, 3)) > 2 * spread


@cuda
def test_cuda_graph_and_coarsening_match_the_cpu():
    G0 = eca_umap.fuzzy_graph(F["knn_idx"], F["knn_dist"])
    G1 = eca_umap.fuzzy_graph(F["knn_idx"], F["knn_dist"], device="cuda")
    assert np.array_equal(G0.indptr, G1.indptr) and np.array_equal(G0.indices, G1.indices)
    np.testing.assert_array_max_ulp(G1.data, G0.data, 1)  # the device's float64 exp
    C = _core._coarsen(np.asarray(F["G_ptr"], np.int64), F["G_idx"].astype(np.int32), F["G_w"], None,
                       int(F["parts"]), 1, 1, 1)
    assert np.array_equal(C["labels"], F["labels"])
    for (p, i, w), key in ((C["S"], "S"), (C["T"], "T")):
        assert np.array_equal(p, F[f"{key}_ptr"]) and np.array_equal(i, F[f"{key}_idx"])
        assert np.array_equal(w, F[f"{key}_w"])


@cuda
def test_cuda_coarsening_in_chunks_and_walk_batches_matches_the_cpu(monkeypatch):
    # 300 components of 10 nodes, numbered at random, hubs in at most 30 of them: leftovers whose walks meet an
    # earlier leftover or nothing (random parts). The summed weights forced into chunks of 7 entries, one walk at a
    # time: the CPU's result, and the level below (with the sums of this one) too.
    rng = np.random.default_rng(3)
    X = (rng.normal(size=(300, 1, 4)) * 1e3 + rng.normal(size=(300, 10, 4))).reshape(3000, 4).astype(np.float32)
    perm = rng.permutation(3000)
    G = graph_of(X[perm], k=5)
    ptr, idx, w = csr_parts(G)
    C0 = _core._coarsen(ptr, idx, w, None, 30, 1, 1, 0)
    assert C0["random"] > 0 and C0["outliers"] > C0["random"]
    for env in ({}, {"ECA_UMAP_CUDA_CHUNK": "7", "ECA_UMAP_CUDA_WALKS": "1"}, {"ECA_UMAP_CUDA_WALKS": "3"}):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        C1 = _core._coarsen(ptr, idx, w, None, 30, 1, 1, 1)
        assert np.array_equal(C1["labels"], C0["labels"])
        for key in ("S", "T"):
            assert all(np.array_equal(a, b) for a, b in zip(C1[key], C0[key]))
        assert (C1["random"], C1["outliers"]) == (C0["random"], C0["outliers"])
        p2, i2, w2 = C0["T"]
        D0 = _core._coarsen(p2, i2, w2, C0["S"], 8, 2, 1, 0)
        D1 = _core._coarsen(p2, i2, w2, C0["S"], 8, 2, 1, 1)
        assert np.array_equal(D1["labels"], D0["labels"])
        for key in ("S", "T"):
            assert all(np.array_equal(a, b) for a, b in zip(D1[key], D0[key]))
        for k in env:
            monkeypatch.delenv(k)


@cuda
def test_cuda_layout_in_chunks_or_parked_is_the_same(monkeypatch):
    X, _ = blobs(5000)
    idx, dist = knn(X, 15)
    Y = eca_umap.umap(X, knn_indices=idx, knn_dists=dist, n_epochs=100, device="cuda")
    monkeypatch.setenv("ECA_UMAP_CUDA_CHUNK", "1000")
    monkeypatch.setenv("ECA_UMAP_CUDA_WALKS", "2")
    assert np.array_equal(Y, eca_umap.umap(X, knn_indices=idx, knn_dists=dist, n_epochs=100, device="cuda"))
    monkeypatch.setenv("ECA_UMAP_CUDA_PARK", "1")  # the top graph on the host during the coarse levels
    assert np.array_equal(Y, eca_umap.umap(X, knn_indices=idx, knn_dists=dist, n_epochs=100, device="cuda"))


multi = pytest.mark.skipif(eca_umap.gpu_count() < 2, reason="needs two CUDA devices")


@multi
@pytest.mark.parametrize("n", [1025, 3000, 20000])
@pytest.mark.parametrize("nsel", [200_000, 300])  # 300: hard negatives from a window, the adaptive scale
def test_cuda_several_gpus_give_one_gpus_bits(monkeypatch, n, nsel):
    # every layout split (the initialization's levels too), 2 to 4 GPUs and another first GPU: one GPU's bits
    monkeypatch.setenv("ECA_UMAP_CUDA_MULTI_MIN", "0")
    X, _ = blobs(n, sep=10.0)
    idx, dist = knn(X, 15)

    def run(devices):
        return eca_umap.umap(X, knn_indices=idx, knn_dists=dist, n_epochs=200, negative_selection_range=nsel,
                             device="cuda", devices=devices)

    Y = run(None)
    assert np.array_equal(Y, run([0]))
    for stage in ("0", "1"):  # peer copies (where the GPUs have peer access) and rows through the host
        monkeypatch.setenv("ECA_UMAP_CUDA_STAGE", stage)
        for k in range(2, min(4, eca_umap.gpu_count()) + 1):
            assert np.array_equal(Y, run(k)), (stage, k)
        assert np.array_equal(Y, run([1, 0])), stage
    monkeypatch.delenv("ECA_UMAP_CUDA_STAGE")
    G = eca_umap.fuzzy_graph(idx, dist, device="cuda")
    assert np.array_equal(eca_umap.umap(X, graph=G, n_epochs=200, negative_selection_range=nsel, device="cuda"),
                          eca_umap.umap(X, graph=G, n_epochs=200, negative_selection_range=nsel, device="cuda",
                                        devices=2))


@cuda
def test_cuda_devices_checked():
    X, _ = blobs(200)
    idx, dist = knn(X, 15)
    for bad in (0, eca_umap.gpu_count() + 1, [], [0, 0], [-1], [eca_umap.gpu_count()]):
        with pytest.raises(ValueError):
            eca_umap.umap(X, knn_indices=idx, knn_dists=dist, device="cuda", devices=bad)
    with pytest.raises(ValueError):
        eca_umap.umap(X, knn_indices=idx, knn_dists=dist, devices=1)  # device="cpu"
    assert np.array_equal(eca_umap.umap(X, knn_indices=idx, knn_dists=dist, n_epochs=50, device="cuda", devices=1),
                          eca_umap.umap(X, knn_indices=idx, knn_dists=dist, n_epochs=50, device="cuda"))


@cuda
@pytest.mark.parametrize("nsel", [200_000, 700])  # 700: hard negatives from a window, the adaptive scale
def test_cuda_blobs_are_separated_and_repeat(nsel):
    X, lab = blobs(3000, sep=10.0)
    idx, dist = knn(X, 15)
    Y = eca_umap.umap(X, knn_indices=idx, knn_dists=dist, negative_selection_range=nsel, device="cuda")
    assert Y.shape == (3000, 2) and Y.dtype == np.float32 and np.isfinite(Y).all()
    assert separated(Y, lab)
    assert np.array_equal(Y, eca_umap.umap(X, knn_indices=idx, knn_dists=dist, negative_selection_range=nsel,
                                           device="cuda"))


@cuda
def test_cuda_from_knn_table_equals_from_graph():
    X, _ = blobs(1500)
    idx, dist = knn(X, 15)
    Y1 = eca_umap.umap(X, knn_indices=idx, knn_dists=dist, seed=2, device="cuda")
    Y2 = eca_umap.umap(X, graph=eca_umap.fuzzy_graph(idx, dist, device="cuda"), seed=2, device="cuda")
    assert np.array_equal(Y1, Y2)


@cuda
def test_cuda_isolated_nodes_get_nan():
    X, _ = blobs(2000)
    G = graph_of(X).tolil()
    G[0, :] = 0
    G[:, 0] = 0
    G = G.tocsr()
    G.eliminate_zeros()
    Y = eca_umap.umap(X, graph=G, device="cuda")
    assert np.isnan(Y[0]).all() and np.isfinite(Y[1:]).all()


@cuda
@pytest.mark.parametrize("n", [40, 1024, 1025, 2100])
def test_cuda_sizes(n):
    X, _ = blobs(n, dim=6)
    idx, dist = knn(X, min(15, n))
    Y = eca_umap.umap(X, knn_indices=idx, knn_dists=dist, device="cuda")
    assert Y.shape == (n, 2) and np.isfinite(Y).all()


@cuda
def test_cuda_two_threads_at_once():
    # the call drops the GIL: two Python threads on the GPU at once get what one thread alone gets. In this process,
    # not a fresh one: GPUs in exclusive-process mode (Sherlock's default) refuse a second process
    X, _ = blobs(2000)
    idx, dist = knn(X, 15)
    one = eca_umap.umap(X, knn_indices=idx, knn_dists=dist, device="cuda")
    go = threading.Barrier(2)

    def run():
        go.wait()
        return eca_umap.umap(X, knn_indices=idx, knn_dists=dist, device="cuda")

    with ThreadPoolExecutor(2) as ex:
        res = [f.result() for f in [ex.submit(run) for _ in range(2)]]
    assert all(np.array_equal(r, one, equal_nan=True) for r in res)


@cuda
def test_cuda_takes_int32_and_checks_the_table_on_the_device():
    X, _ = blobs(1500)
    idx, dist = knn(X, 15)
    Y = eca_umap.umap(X, knn_indices=idx, knn_dists=dist, device="cuda")
    assert np.array_equal(Y, eca_umap.umap(X, knn_indices=idx.astype(np.int32), knn_dists=dist, device="cuda"))
    G = eca_umap.fuzzy_graph(idx.astype(np.int32), dist, device="cuda")
    assert (G != eca_umap.fuzzy_graph(idx, dist, device="cuda")).nnz == 0

    def broken(what):
        i, d = idx.copy(), dist.copy()
        if what == "big":
            i[700, 3] = 1500
        elif what == "small":
            i[5, 2] = -2
        elif what == "nan":
            d[1499, 1] = np.nan
        elif what == "inf":
            d[0, 14] = np.inf
        elif what == "negative":
            d[9, 9] = -0.5
        else:
            i[20, 5] = i[20, 4]
        return i, d

    for what, words in (("big", "lie in"), ("small", "lie in"), ("nan", "finite"), ("inf", "finite"),
                        ("negative", "non-negative"), ("twice", "twice")):
        i, d = broken(what)
        for dev in ("cpu", "cuda"):  # the same words on both
            for ii in (i, i.astype(np.int32)):
                with pytest.raises(ValueError, match=words):
                    eca_umap.fuzzy_graph(ii, d, device=dev)
                with pytest.raises(ValueError, match=words):
                    eca_umap.umap(X, knn_indices=ii, knn_dists=d, device=dev)
