// The fuzzy graph of a kNN table on the GPU (graph.cpp's fuzzy_graph): per-row bandwidths by bisection in float64
// and memberships, one thread per row; then the fuzzy union A + A^T - A*A^T by sorting the entries of A and A^T
// together by (row, column): a pair of equal keys is an edge present both ways. Same arithmetic as the CPU (exp in
// float64 rounded to float32 for the memberships, no fused multiply-adds in the union), so the same graph.
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>

#include <cfloat>
#include <climits>
#include <string>

#include "common.cuh"

namespace eu {
namespace {

// Directed memberships of row i, sorted by column, in a_idx/a_w[i * K ...]; a row naming a neighbour twice puts
// the smallest such row in *err (graph.cpp's rule). The checks the host makes before the CPU's graph (_knn_table)
// are made here, so the table is not scanned on the host: *bad gets bit 1 for an index outside [-1, n), 2 for a
// distance that is not finite, 4 for a negative one. ki: int32 or int64, as given.
template <class T>
__global__ void membership_kernel(i64 n, int k, bool fix_self, const T* __restrict__ ki,
                                  const float* __restrict__ kd, double target, i32* a_idx, float* a_w, int* a_len,
                                  int* err, int* bad) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int K = k + (fix_self ? 1 : 0);
    auto col = [&](int j) -> i64 { return fix_self ? (j == 0 ? i : (i64)ki[i * k + j - 1]) : (i64)ki[i * k + j]; };
    auto dist = [&](int j) -> float { return fix_self ? (j == 0 ? 0.0f : kd[i * k + j - 1]) : kd[i * k + j]; };
    {
        int b = 0;
        for (int j = 0; j < K; ++j) {
            const i64 c = col(j);
            const float d = dist(j);
            if (c < -1 || c >= n) b |= 1;
            if (!isfinite(d)) b |= 2;
            else if (d < 0.0f) b |= 4;
        }
        if (b) {
            atomicOr(bad, b);
            return;
        }
    }
    for (int j = 1; j < K; ++j) {
        const i64 c = col(j);
        if (c < 0 || c == i) continue;
        for (int t = 0; t < j; ++t)
            if (col(t) == c) { atomicMin(err, (int)i); return; }
    }
    float rho = 0.0f;
    for (int j = 0; j < K; ++j) {
        if (col(j) < 0) continue;
        const float d = dist(j);
        if (d > 0.0f) { rho = d; break; }
    }
    // Each step's sum in float32 first. Its distance from the float64 sum is below E: per term, the rounding of
    // mid and of the quotient (2^-23 of x, and x e^-x <= 1/e) and expf's 2 ulp, 2.9e-7; per addition 2^-24 of the
    // sum; E has four times that. A float32 sum further than 1e-5 + E from the target takes the float64 sum's branch,
    // so only the steps near the end, within that band, sum in float64: the same sigma, bit for bit, with float64
    // 1/32 (Turing) to 1/64 (Ada) the speed of float32 on consumer GPUs.
    double lo = 0.0, hi = FLT_MAX, mid = 1.0;
    for (int it = 0; it < 64; ++it) {
        const float mf = (float)mid;  // mid stays within [2^-64, 2^64]: normal in float32
        float s = 0.0f;
        int cnt = 0;
        for (int j = 1; j < K; ++j) {
            if (col(j) < 0) continue;
            const float d = __fsub_rn(dist(j), rho);
            s = __fadd_rn(s, d > 0 ? expf(-__fdiv_rn(d, mf)) : 1.0f);
            ++cnt;
        }
        const double gap = (double)s - target, E = (double)cnt * (1.2e-6 + 2.4e-7 * (double)s);
        bool above;
        if (gap > 1e-5 + E) {
            above = true;
        } else if (gap < -1e-5 - E) {
            above = false;
        } else {
            double psum = 0.0;
            for (int j = 1; j < K; ++j) {
                if (col(j) < 0) continue;
                const float d = __fsub_rn(dist(j), rho);
                if (d > 0) psum = __dadd_rn(psum, exp(-__ddiv_rn((double)d, mid)));
                else psum = __dadd_rn(psum, 1.0);
            }
            if (fabs(psum - target) < 1e-5) break;
            above = psum > target;
        }
        if (above) {
            hi = mid;
            mid = (lo + hi) / 2.0;
        } else {
            lo = mid;
            if (hi >= FLT_MAX) mid *= 2.0;
            else mid = (lo + hi) / 2.0;
        }
    }
    float sigma = (float)mid;
    if (rho > 0.0f) {  // (all distances zero: every membership is 1 whatever sigma)
        float s = 0.0f;
        int c = 0;
        for (int j = 0; j < K; ++j)
            if (col(j) >= 0) { s = __fadd_rn(s, dist(j)); ++c; }
        const double mean_row = (double)s / (double)c;
        if ((double)sigma < 1e-3 * mean_row) sigma = (float)(1e-3 * mean_row);
    }
    i32* ri = a_idx + i * K;
    float* rw = a_w + i * K;
    int len = 0;
    for (int j = 0; j < K; ++j) {
        const i64 c = col(j);
        if (c < 0 || c == i) continue;
        const float d = dist(j);
        const float x = __fsub_rn(d, rho);
        float v;
        if (x <= 0.0f || sigma == 0.0f) v = 1.0f;
        else v = (float)exp(-(double)__fdiv_rn(x, sigma));
        if (v == 0.0f) continue;
        int p = len;
        while (p > 0 && ri[p - 1] > c) --p;
        for (int q = len; q > p; --q) { ri[q] = ri[q - 1]; rw[q] = rw[q - 1]; }
        ri[p] = (i32)c;
        rw[p] = v;
        ++len;
    }
    a_len[i] = len;
}

// The entries of A as keys (row << 32 | col) and of A^T (col << 32 | row), A's at off[i], A^T's at m + off[i]; a
// warp per row, so a warp's stores are contiguous (a thread per row: 7.2 ms for kidney on a 2080 Ti)
__global__ void keys_kernel(i64 n, int K, const i32* a_idx, const float* a_w, const int* a_len, const i64* off, i64 m,
                            u64* key, float* val) {
    const i64 i = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= n) return;
    const i64 o = off[i];
    const int len = a_len[i];
    for (int t = threadIdx.x & 31; t < len; t += 32) {
        const u64 c = (u64)(u32)a_idx[i * K + t];
        key[o + t] = ((u64)i << 32) | c;
        key[m + o + t] = (c << 32) | (u64)i;
        val[o + t] = val[m + o + t] = a_w[i * K + t];
    }
}

// After the sort: the first entry of each key, with the union of the pair when the key is there twice
__global__ void union_kernel(i64 N, const u64* key, const float* val, char* first, float* wout, int* rowcnt) {
    const i64 p = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const bool f = p == 0 || key[p] != key[p - 1];
    first[p] = f;
    if (!f) return;
    float w = val[p];
    if (p + 1 < N && key[p + 1] == key[p]) {
        const float l = val[p], r = val[p + 1];
        w = __fsub_rn(__fadd_rn(l, r), __fmul_rn(l, r));
    }
    wout[p] = w;
    atomicAdd(rowcnt + (key[p] >> 32), 1);
}

__global__ void cols_kernel(i64 N, const u64* key, i32* idx) {
    const i64 p = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (p < N) idx[p] = (i32)(key[p] & 0xffffffffULL);
}

int bits_for(i64 n) {
    int b = 1;
    while (((i64)1 << b) < n) ++b;
    return b;
}

}  // namespace

// The graph of a kNN table already on the device (ki: n x k int32 or int64, kd: n x k float32).
template <class T>
DevCsr gpu_fuzzy_graph_dev(i64 n, int k, const T* ki, const float* kd, bool fix_self) {
    const int K = k + (fix_self ? 1 : 0);
    Dev<i32> a_idx((size_t)n * K);
    Dev<float> a_w((size_t)n * K);
    Dev<int> a_len(n), err(2);  // err[0]: the first row naming a neighbour twice, err[1]: membership_kernel's bad
    {
        const int none[2] = {INT_MAX, 0};
        CK(cudaMemcpy(err.p, none, sizeof(none), cudaMemcpyHostToDevice));
    }
    membership_kernel<<<blocks(n), TPB>>>(n, k, fix_self, ki, kd, std::log2((double)K), a_idx.p, a_w.p, a_len.p,
                                          err.p, err.p + 1);
    int ev[2];
    err.to_host(ev, 2);
    // in _knn_table's order, with its words
    if (ev[1] & 1) throw std::invalid_argument("knn_indices must lie in [-1, n)");
    if (ev[1] & 2) throw std::invalid_argument("knn_dists must be finite");
    if (ev[1] & 4) throw std::invalid_argument("knn_dists must be non-negative");
    const int e = ev[0];
    if (e != INT_MAX)
        throw std::invalid_argument("eca-umap: knn_indices row " + std::to_string(e) + " names the same neighbour twice");
    // offsets of each row's entries
    Dev<i64> off(n + 1);
    CK(cudaMemset(off.p, 0, sizeof(i64)));
    {
        size_t tb = 0;
        CK(cub::DeviceScan::InclusiveSum(nullptr, tb, a_len.p, off.p + 1, (int)n));
        Dev<char> tmp(tb);
        CK(cub::DeviceScan::InclusiveSum(tmp.p, tb, a_len.p, off.p + 1, (int)n));
    }
    i64 m = 0;
    CK(cudaMemcpy(&m, off.p + n, sizeof(i64), cudaMemcpyDeviceToHost));
    const i64 N = 2 * m;
    check_entries(N);  // before the union, both directions of every entry
    Dev<u64> key(N), key2(N);
    Dev<float> val(N), val2(N);
    keys_kernel<<<blocks(32 * n), TPB>>>(n, K, a_idx.p, a_w.p, a_len.p, off.p, m, key.p, val.p);
    {
        size_t tb = 0;
        const int end_bit = 32 + bits_for(n);
        CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, key.p, key2.p, val.p, val2.p, (int)N, 0, end_bit));
        Dev<char> tmp(tb);
        CK(cub::DeviceRadixSort::SortPairs(tmp.p, tb, key.p, key2.p, val.p, val2.p, (int)N, 0, end_bit));
    }
    Dev<char> first(N);
    Dev<int> rowcnt(n);
    CK(cudaMemset(rowcnt.p, 0, n * sizeof(int)));
    union_kernel<<<blocks(N), TPB>>>(N, key2.p, val2.p, first.p, val.p, rowcnt.p);
    DevCsr g;
    g.n = n;
    g.ptr = Dev<i64>(n + 1);
    CK(cudaMemset(g.ptr.p, 0, sizeof(i64)));
    Dev<int> nsel(1);
    {
        size_t tb = 0, tb2 = 0;
        CK(cub::DeviceScan::InclusiveSum(nullptr, tb, rowcnt.p, g.ptr.p + 1, (int)n));
        CK(cub::DeviceSelect::Flagged(nullptr, tb2, key2.p, first.p, key.p, nsel.p, (int)N));
        Dev<char> tmp(std::max(tb, tb2));
        CK(cub::DeviceScan::InclusiveSum(tmp.p, tb, rowcnt.p, g.ptr.p + 1, (int)n));
        CK(cub::DeviceSelect::Flagged(tmp.p, tb2, key2.p, first.p, key.p, nsel.p, (int)N));
        CK(cub::DeviceSelect::Flagged(tmp.p, tb2, val.p, first.p, val2.p, nsel.p, (int)N));
    }
    int nnz = 0;
    nsel.to_host(&nnz, 1);
    g.nnz = nnz;
    g.idx = Dev<i32>(nnz);
    g.w = Dev<float>(nnz);
    cols_kernel<<<blocks(nnz), TPB>>>(nnz, key.p, g.idx.p);
    CK(cudaMemcpy(g.w.p, val2.p, nnz * sizeof(float), cudaMemcpyDeviceToDevice));
    CK(cudaGetLastError());
    return g;
}

// The table goes up as given, int32 (idx32) or int64: the host neither widens nor scans it
DevCsr gpu_fuzzy_graph_up(i64 n, int k, const void* knn_idx, bool idx32, const float* knn_dist, bool fix_self) {
    Dev<float> kd(knn_dist, (size_t)n * k);
    if (idx32) {
        Dev<i32> ki((const i32*)knn_idx, (size_t)n * k);
        return gpu_fuzzy_graph_dev(n, k, ki.p, kd.p, fix_self);
    }
    Dev<i64> ki((const i64*)knn_idx, (size_t)n * k);
    return gpu_fuzzy_graph_dev(n, k, ki.p, kd.p, fix_self);
}

Csr gpu_fuzzy_graph(i64 n, int k, const void* knn_idx, bool idx32, const float* knn_dist, bool fix_self) {
    TrimPool trim;
    DevCsr d = gpu_fuzzy_graph_up(n, k, knn_idx, idx32, knn_dist, fix_self);
    Csr g;
    g.n = n;
    g.ptr.resize(n + 1);
    g.idx.resize(d.nnz);
    g.w.resize(d.nnz);
    d.ptr.to_host(g.ptr.data(), n + 1);
    d.idx.to_host(g.idx.data(), d.nnz);
    d.w.to_host(g.w.data(), d.nnz);
    return g;
}

}  // namespace eu
