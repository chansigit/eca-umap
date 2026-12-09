# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False
"""Bindings of the C++ core. Arrays must already have the right dtype and be C-contiguous (eca_umap/__init__.py)."""
from libc.stdint cimport int32_t, int64_t, uint64_t
from libc.string cimport memcpy
from libcpp cimport bool as cbool
from libcpp.string cimport string
from libcpp.vector cimport vector

import threading

import numpy as np

cdef extern from "Python.h":
    int check_signals "PyErr_CheckSignals"() noexcept  # Python's signal handlers; -1 with their exception set


cdef int _signals() noexcept nogil:
    """The C++ core's interrupt check (UmapParams.check): Python's signal handlers run, and when one raises
    (Ctrl-C: KeyboardInterrupt) its exception stays set and the C++ call ends; Cython keeps that exception."""
    with gil:
        return check_signals() != 0

ctypedef fused index_t:  # kNN indices: int32 or int64 on the CUDA device, int64 on the CPU
    int32_t
    int64_t

cdef extern from "eca_umap.hpp" namespace "eu" nogil:
    cdef cppclass Csr:
        int64_t n
        vector[int64_t] ptr
        vector[int32_t] idx
        vector[float] w

    cdef cppclass CsrD:
        int64_t n
        vector[int64_t] ptr
        vector[int32_t] idx
        vector[double] w

    cdef cppclass LayoutParams:
        double a, b, gamma, alpha0
        int n_epochs, nsr
        int64_t nsel
        cbool good_init, adapt
        uint64_t seed
        int threads, kernel

    cdef cppclass InitParams:
        double a, b
        uint64_t seed
        int threads, kernel

    cdef cppclass UmapParams:
        double a, b, gamma, alpha0, init_scale
        int n_epochs, nsr
        int64_t nsel
        uint64_t seed
        int threads, kernel, device
        bint pin
        const int* devices
        int n_devices
        int (*check)() noexcept nogil

    cdef cppclass Coarse:
        vector[int32_t] labels
        int64_t parts
        CsrD S
        Csr T
        int iterations
        int64_t propagated, outliers, random

    Csr fuzzy_graph(int64_t n, int k, const int64_t* knn_idx, const float* knn_dist, cbool fix_self,
                    int threads) except +
    Csr fuzzy_graph(int64_t n, int k, const int32_t* knn_idx, const float* knn_dist, cbool fix_self,
                    int threads) except +
    void ab_params(double spread, double min_dist, double* a, double* b) except +
    vector[int64_t] anchor_sample(int64_t n, uint64_t seed, int64_t m_max) except +
    void anchor_of(const float* rows, int64_t m, int d, int threads, float* out) except +
    Csr gpu_fuzzy_graph(int64_t n, int k, const void* knn_idx, cbool idx32, const float* knn_dist,
                        cbool fix_self) except +
    void umap(int64_t n, const int64_t* ptr, const int32_t* idx, const float* w, const float* anchor,
              const int64_t* sample, int64_t m, const UmapParams& p, float* out) except +
    void optimize_layout(const Csr& g, float* xy, const LayoutParams& p) except +
    void projection_order(const float* xy, int64_t n, double theta, int threads, int32_t* order) except +
    vector[float] recursive_init(const Csr& g, const float* anchor, const vector[int64_t]& sample,
                                 const InitParams& p) except +
    Coarse coarsen(const Csr& G, const CsrD* L, int64_t parts, uint64_t seed, int threads) except +
    Coarse gpu_coarsen(const Csr& G, const CsrD* L, int64_t parts, uint64_t seed) except +
    void expand(const Csr& G, const int32_t* labels, const float* Y, double* out, int threads) except +
    void procrustes(const float* anchor, const float* xy, int64_t m, float* rot) except +
    void schedule_totals(const float* w, int64_t nnz, int n_epochs, int nsr, cbool counters, int32_t* fires,
                         int32_t* negatives) except +
    vector[double] alpha_schedule(int n_epochs, double alpha0, cbool good_init) except +
    const char* epoch_kernel_name() except +
    cbool gpu_available(string* info) except +
    int gpu_count() except +
    void gpu_umap_knn(int64_t n, int k, const void* knn_idx, cbool idx32, const float* knn_dist, cbool fix_self,
                      const float* anchor, const int64_t* sample, int64_t m, const UmapParams& p,
                      float* out) except +


cdef Csr to_csr(const int64_t[::1] ptr, const int32_t[::1] idx, const float[::1] w):
    cdef Csr g
    g.n = ptr.shape[0] - 1
    g.ptr.assign(&ptr[0], &ptr[0] + ptr.shape[0])
    if idx.shape[0]:
        g.idx.assign(&idx[0], &idx[0] + idx.shape[0])
        g.w.assign(&w[0], &w[0] + w.shape[0])
    return g


cdef object csr_arrays(Csr& g):
    ptr = np.empty(g.ptr.size(), dtype=np.int64)
    idx = np.empty(g.idx.size(), dtype=np.int32)
    w = np.empty(g.w.size(), dtype=np.float32)
    cdef int64_t[::1] p = ptr
    cdef int32_t[::1] i = idx
    cdef float[::1] v = w
    if g.ptr.size():
        memcpy(&p[0], g.ptr.data(), g.ptr.size() * 8)
    if g.idx.size():
        memcpy(&i[0], g.idx.data(), g.idx.size() * 4)
        memcpy(&v[0], g.w.data(), g.w.size() * 4)
    return ptr, idx, w


def kernel_name():
    return epoch_kernel_name().decode()


def gpu_info():
    cdef string info
    ok = gpu_available(&info)
    return bool(ok), info.decode()


def cuda_devices():
    return gpu_count()


def fuzzy_graph_csr(const index_t[:, ::1] knn_idx, const float[:, ::1] knn_dist, bint fix_self, int threads,
                    int device=0):
    cdef int64_t n = knn_idx.shape[0]
    cdef int k = knn_idx.shape[1]
    if knn_dist.shape[0] != n or knn_dist.shape[1] != k:
        raise ValueError("knn_idx and knn_dist differ in shape")
    cdef Csr g
    with nogil:
        if device == 1:
            g = gpu_fuzzy_graph(n, k, <const void*>&knn_idx[0, 0], index_t is int32_t, &knn_dist[0, 0], fix_self)
        elif index_t is int32_t:
            g = fuzzy_graph(n, k, <const int32_t*>&knn_idx[0, 0], &knn_dist[0, 0], fix_self, threads)
        else:
            g = fuzzy_graph(n, k, <const int64_t*>&knn_idx[0, 0], &knn_dist[0, 0], fix_self, threads)
    return csr_arrays(g)


def find_ab(double spread, double min_dist):
    cdef double a, b
    ab_params(spread, min_dist, &a, &b)
    return a, b


def sample_rows(int64_t n, uint64_t seed, int64_t m_max):
    """the rows of umap()'s anchor (sorted), or None for all n"""
    cdef vector[int64_t] s = anchor_sample(n, seed, m_max)
    if s.size() == 0:
        return None
    return np.asarray(<int64_t[:s.size()]>s.data()).copy()


def pca_anchor(const float[:, ::1] rows, int threads):
    cdef int64_t m = rows.shape[0]
    cdef int d = rows.shape[1]
    if m < 1 or d < 2:
        raise ValueError("the anchor needs at least one row of two columns")
    out = np.empty((m, 2), dtype=np.float32)
    cdef float[:, ::1] o = out
    with nogil:
        anchor_of(&rows[0, 0], m, d, threads, &o[0, 0])
    return out


def layout(const int64_t[::1] ptr, const int32_t[::1] idx, const float[::1] w, const float[:, ::1] anchor,
           sample, double a, double b, int n_epochs, double gamma, double alpha0, int nsr, int64_t nsel,
           uint64_t seed, int threads, int kernel, bint pin=True, double init_scale=0.15, int device=0,
           devices=None):
    cdef int64_t n = ptr.shape[0] - 1
    if n < 1 or idx.shape[0] != w.shape[0] or ptr[0] != 0 or ptr[n] != idx.shape[0]:
        raise ValueError("ptr, idx and w are not a CSR matrix of at least one row")
    if anchor.shape[1] != 2 or anchor.shape[0] != (n if sample is None else len(sample)):
        raise ValueError("anchor must have two columns and a row per node (or per sampled node)")
    cdef UmapParams p
    p.a = a; p.b = b; p.gamma = gamma; p.alpha0 = alpha0; p.n_epochs = n_epochs; p.nsr = nsr; p.nsel = nsel
    p.init_scale = init_scale
    p.seed = seed; p.threads = threads; p.kernel = kernel; p.pin = pin; p.device = device
    if threading.current_thread() is threading.main_thread():  # only there do Python's signal handlers run
        p.check = _signals
    cdef const int[::1] dv
    if devices is not None:
        dv = np.ascontiguousarray(devices, dtype=np.intc)
        p.devices = &dv[0]
        p.n_devices = dv.shape[0]
    out = np.empty((n, 2), dtype=np.float32)
    cdef float[:, ::1] o = out
    cdef const int64_t[::1] s
    cdef const int64_t* sp = NULL
    cdef int64_t m = 0
    if sample is not None:
        s = sample
        sp = &s[0]
        m = s.shape[0]
    cdef const int32_t* ip = &idx[0] if idx.shape[0] else NULL
    cdef const float* wp = &w[0] if w.shape[0] else NULL
    with nogil:
        umap(n, &ptr[0], ip, wp, &anchor[0, 0], sp, m, p, &o[0, 0])
    return out


def layout_knn(const index_t[:, ::1] knn_idx, const float[:, ::1] knn_dist, bint fix_self,
               const float[:, ::1] anchor, sample, double a, double b, int n_epochs, double gamma, double alpha0,
               int nsr, int64_t nsel, uint64_t seed, double init_scale, devices=None):
    """umap() on the CUDA device from a kNN table: the graph, its pruning and the layout stay on the device."""
    cdef int64_t n = knn_idx.shape[0]
    cdef int k = knn_idx.shape[1]
    if n < 1 or k < 1 or knn_dist.shape[0] != n or knn_dist.shape[1] != k:
        raise ValueError("knn_idx and knn_dist must be n x k tables of the same shape, n, k >= 1")
    if anchor.shape[1] != 2 or anchor.shape[0] != (n if sample is None else len(sample)):
        raise ValueError("anchor must have two columns and a row per node (or per sampled node)")
    cdef UmapParams p
    p.a = a; p.b = b; p.gamma = gamma; p.alpha0 = alpha0; p.n_epochs = n_epochs; p.nsr = nsr; p.nsel = nsel
    p.init_scale = init_scale
    p.seed = seed; p.threads = 1; p.kernel = 0; p.pin = False; p.device = 1
    if threading.current_thread() is threading.main_thread():
        p.check = _signals
    cdef const int[::1] dv
    if devices is not None:
        dv = np.ascontiguousarray(devices, dtype=np.intc)
        p.devices = &dv[0]
        p.n_devices = dv.shape[0]
    out = np.empty((n, 2), dtype=np.float32)
    cdef float[:, ::1] o = out
    cdef const int64_t[::1] s
    cdef const int64_t* sp = NULL
    cdef int64_t m = 0
    if sample is not None:
        s = sample
        sp = &s[0]
        m = s.shape[0]
    with nogil:
        gpu_umap_knn(n, k, <const void*>&knn_idx[0, 0], index_t is int32_t, &knn_dist[0, 0], fix_self, &anchor[0, 0],
                     sp, m, p, &o[0, 0])
    return out


def _projection_order(const float[:, ::1] xy, double theta, int threads):
    """The hard negatives' order of the nodes xy (n x 2) at projection angle theta (test hook)."""
    cdef int64_t n = xy.shape[0]
    order = np.empty(n, dtype=np.int32)
    cdef int32_t[::1] o = order
    if n:
        with nogil:
            projection_order(&xy[0, 0], n, theta, threads, &o[0])
    return order


def _optimize(const int64_t[::1] ptr, const int32_t[::1] idx, const float[::1] w, float[:, ::1] xy, double a,
              double b, int n_epochs, double gamma, double alpha0, int nsr, int64_t nsel, bint good_init,
              bint adapt, uint64_t seed, int threads, int kernel):
    """Adam layout of xy in place (test hook)."""
    cdef Csr g = to_csr(ptr, idx, w)
    cdef LayoutParams p
    p.a = a; p.b = b; p.gamma = gamma; p.alpha0 = alpha0; p.n_epochs = n_epochs; p.nsr = nsr; p.nsel = nsel
    p.good_init = good_init; p.adapt = adapt; p.seed = seed; p.threads = threads; p.kernel = kernel
    with nogil:
        optimize_layout(g, &xy[0, 0], p)


def _init(const int64_t[::1] ptr, const int32_t[::1] idx, const float[::1] w, const float[:, ::1] anchor, sample,
          double a, double b, uint64_t seed, int threads, int kernel):
    """Recursive initialization (test hook)."""
    cdef Csr g = to_csr(ptr, idx, w)
    cdef InitParams p
    p.a = a; p.b = b; p.seed = seed; p.threads = threads; p.kernel = kernel
    cdef vector[int64_t] s
    if sample is not None:
        for v in sample:
            s.push_back(v)
    cdef vector[float] r
    with nogil:
        r = recursive_init(g, &anchor[0, 0], s, p)
    out = np.empty((g.n, 2), dtype=np.float32)
    cdef float[:, ::1] o = out
    if g.n:
        memcpy(&o[0, 0], r.data(), r.size() * 4)
    return out


def _coarsen(const int64_t[::1] ptr, const int32_t[::1] idx, const float[::1] w, L, int64_t parts, uint64_t seed,
             int threads, int device=0):
    """One coarsening step (test hook). L = (ptr, idx, w float64) of the level above's sums, or None."""
    cdef Csr G = to_csr(ptr, idx, w)
    cdef CsrD Ld
    cdef const int64_t[::1] lp
    cdef const int32_t[::1] li
    cdef const double[::1] lw
    cdef CsrD* Lp = NULL
    if L is not None:
        lp, li, lw = L
        Ld.n = lp.shape[0] - 1
        Ld.ptr.assign(&lp[0], &lp[0] + lp.shape[0])
        Ld.idx.assign(&li[0], &li[0] + li.shape[0])
        Ld.w.assign(&lw[0], &lw[0] + lw.shape[0])
        Lp = &Ld
    cdef Coarse C
    with nogil:
        if device == 1:
            C = gpu_coarsen(G, Lp, parts, seed)
        else:
            C = coarsen(G, Lp, parts, seed, threads)
    labels = np.empty(C.labels.size(), dtype=np.int32)
    cdef int32_t[::1] lv = labels
    memcpy(&lv[0], C.labels.data(), C.labels.size() * 4)
    sp = np.empty(C.S.ptr.size(), dtype=np.int64)
    si = np.empty(C.S.idx.size(), dtype=np.int32)
    sw = np.empty(C.S.w.size(), dtype=np.float64)
    cdef int64_t[::1] spv = sp
    cdef int32_t[::1] siv = si
    cdef double[::1] swv = sw
    memcpy(&spv[0], C.S.ptr.data(), C.S.ptr.size() * 8)
    if C.S.idx.size():
        memcpy(&siv[0], C.S.idx.data(), C.S.idx.size() * 4)
        memcpy(&swv[0], C.S.w.data(), C.S.w.size() * 8)
    return dict(labels=labels, S=(sp, si, sw), T=csr_arrays(C.T), iterations=C.iterations,
                propagated=C.propagated, outliers=C.outliers, random=C.random)


def _expand(const int64_t[::1] ptr, const int32_t[::1] idx, const float[::1] w, const int32_t[::1] labels,
            const float[:, ::1] Y, int threads):
    cdef Csr G = to_csr(ptr, idx, w)
    out = np.empty((G.n, 2), dtype=np.float64)
    cdef double[:, ::1] o = out
    with nogil:
        expand(G, &labels[0], &Y[0, 0], &o[0, 0], threads)
    return out


def _procrustes(const float[:, ::1] anchor, const float[:, ::1] xy):
    rot = np.empty((2, 2), dtype=np.float32)
    cdef float[:, ::1] r = rot
    procrustes(&anchor[0, 0], &xy[0, 0], anchor.shape[0], &r[0, 0])
    return rot


def _schedule(const float[::1] w, int n_epochs, int nsr, bint counters):
    fires = np.empty(w.shape[0], dtype=np.int32)
    negs = np.empty(w.shape[0], dtype=np.int32)
    cdef int32_t[::1] f = fires
    cdef int32_t[::1] g = negs
    with nogil:
        schedule_totals(&w[0], w.shape[0], n_epochs, nsr, counters, &f[0], &g[0])
    return fires, negs


def _alpha_schedule(int n_epochs, double alpha0, bint good_init):
    return np.asarray(alpha_schedule(n_epochs, alpha0, good_init))
