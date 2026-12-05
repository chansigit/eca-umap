// The fuzzy graph of a kNN table on the GPU (graph.cpp's fuzzy_graph): per-row bandwidths by bisection in float64
// and memberships, one thread per row; then the fuzzy union A + A^T - A*A^T by sorting the entries of A and A^T
// together by (row, column): a pair of equal keys is an edge present both ways. Same arithmetic as the CPU (exp in
// float64 rounded to float32 for the memberships, no fused multiply-adds in the union), so the same graph.
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>

#include <cfloat>
#include <cstdlib>
#include <climits>
#include <string>

#include "common.cuh"

namespace eu {
namespace {

// Directed memberships of row i, sorted by column, in a_idx/a_w[i * K ...]; a row naming a neighbour twice puts
// the smallest such row in *err (graph.cpp's rule).
template <bool F32>
__global__ void membership_kernel(i64 n, int k, bool fix_self, const i64* __restrict__ ki,
                                  const float* __restrict__ kd, double target, i32* a_idx, float* a_w, int* a_len,
                                  int* err) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int K = k + (fix_self ? 1 : 0);
    auto col = [&](int j) -> i64 { return fix_self ? (j == 0 ? i : ki[i * k + j - 1]) : ki[i * k + j]; };
    auto dist = [&](int j) -> float { return fix_self ? (j == 0 ? 0.0f : kd[i * k + j - 1]) : kd[i * k + j]; };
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
    // F32 (experiment): the bisection's terms in float32 (expf), summed in float64. Consumer GPUs run float64 at 1/32
    // to 1/64 of float32. A term's error (about 1e-7) changes the bisection only where a step's sum lies near the
    // 1e-5 stopping band, but that is often enough: 9 % of kidney's rows end with another sigma (weights up to 5e-5
    // apart, A30 2026-12-04). Default: float64 as on the CPU.
    double lo = 0.0, hi = FLT_MAX, mid = 1.0;
    for (int it = 0; it < 64; ++it) {
        double psum = 0.0;
        const float inv = (float)(1.0 / mid);
        for (int j = 1; j < K; ++j) {
            if (col(j) < 0) continue;
            const float d = __fsub_rn(dist(j), rho);
            if (d > 0) psum = __dadd_rn(psum, F32 ? (double)expf(-d * inv) : exp(-__ddiv_rn((double)d, mid)));
            else psum = __dadd_rn(psum, 1.0);
        }
        if (fabs(psum - target) < 1e-5) break;
        if (psum > target) {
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

// The entries of A as keys (row << 32 | col) and of A^T (col << 32 | row), A's at off[i], A^T's at m + off[i]
__global__ void keys_kernel(i64 n, int K, const i32* a_idx, const float* a_w, const int* a_len, const i64* off, i64 m,
                            u64* key, float* val) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    i64 o = off[i];
    for (int t = 0; t < a_len[i]; ++t, ++o) {
        const u64 c = (u64)(u32)a_idx[i * K + t];
        key[o] = ((u64)i << 32) | c;
        key[m + o] = (c << 32) | (u64)i;
        val[o] = val[m + o] = a_w[i * K + t];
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

// The graph of a kNN table already on the device (ki: n x k int64, kd: n x k float32).
DevCsr gpu_fuzzy_graph_dev(i64 n, int k, const i64* ki, const float* kd, bool fix_self) {
    const int K = k + (fix_self ? 1 : 0);
    Dev<i32> a_idx((size_t)n * K);
    Dev<float> a_w((size_t)n * K);
    Dev<int> a_len(n), err(1);
    {
        const int none = INT_MAX;
        CK(cudaMemcpy(err.p, &none, sizeof(int), cudaMemcpyHostToDevice));
    }
    const char* f32 = std::getenv("ECA_UMAP_CUDA_GRAPH_F32");  // experiment, see membership_kernel
    if (f32 && f32[0] == '1')
        membership_kernel<true><<<blocks(n), TPB>>>(n, k, fix_self, ki, kd, std::log2((double)K), a_idx.p, a_w.p,
                                                    a_len.p, err.p);
    else
        membership_kernel<false><<<blocks(n), TPB>>>(n, k, fix_self, ki, kd, std::log2((double)K), a_idx.p, a_w.p,
                                                     a_len.p, err.p);
    int e = 0;
    err.to_host(&e, 1);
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
    Dev<u64> key(N), key2(N);
    Dev<float> val(N), val2(N);
    keys_kernel<<<blocks(n), TPB>>>(n, K, a_idx.p, a_w.p, a_len.p, off.p, m, key.p, val.p);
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

Csr gpu_fuzzy_graph(i64 n, int k, const i64* knn_idx, const float* knn_dist, bool fix_self) {
    Dev<i64> ki(knn_idx, (size_t)n * k);
    Dev<float> kd(knn_dist, (size_t)n * k);
    DevCsr d = gpu_fuzzy_graph_dev(n, k, ki.p, kd.p, fix_self);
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
