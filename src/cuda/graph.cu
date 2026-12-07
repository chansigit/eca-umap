// The fuzzy graph of a kNN table on the GPU (graph.cpp's fuzzy_graph): per-row bandwidths by bisection in float64
// and memberships, one thread per row, the table uploaded a block of rows at a time; then the fuzzy union
// A + A^T - A*A^T row by row: A^T's rows from a stable sort of A's entries by column, each row of A merged with the
// same row of A^T. Same arithmetic as the CPU (exp in float64 rounded to float32 for the memberships, no fused
// multiply-adds in the union), so the same graph.
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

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
// ki and kd hold rows r0 .. r0 + nb - 1 of the table.
template <class T>
__global__ void membership_kernel(i64 r0, i64 nb, i64 n, int k, bool fix_self, const T* __restrict__ ki,
                                  const float* __restrict__ kd, double target, i32* a_idx, float* a_w, int* a_len,
                                  int* err, int* bad) {
    const i64 l = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= nb) return;
    const i64 i = r0 + l;
    const int K = k + (fix_self ? 1 : 0);
    auto col = [&](int j) -> i64 { return fix_self ? (j == 0 ? i : (i64)ki[l * k + j - 1]) : (i64)ki[l * k + j]; };
    auto dist = [&](int j) -> float { return fix_self ? (j == 0 ? 0.0f : kd[l * k + j - 1]) : kd[l * k + j]; };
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

// A's entries in row order as (column, row): sorted stably by column they are the rows of A^T, each in row order
__global__ void colrow_kernel(i64 n, int K, const i32* a_idx, const int* a_len, const i64* off, u32* col, u32* row) {
    const i64 i = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;  // a warp per row: contiguous stores
    if (i >= n) return;
    const i64 o = off[i];
    const int len = a_len[i];
    for (int t = threadIdx.x & 31; t < len; t += 32) {
        col[o + t] = (u32)a_idx[i * K + t];
        row[o + t] = (u32)i;
    }
}

__global__ void colcount_kernel(i64 n, int K, const i32* a_idx, const int* a_len, int* cnt) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int t = 0; t < a_len[i]; ++t) atomicAdd(cnt + a_idx[i * K + t], 1);
}

// A[c][i]: c's row holds i (it is an entry of A^T's row i), sorted by column
__device__ __forceinline__ float a_at(int K, const i32* a_idx, const float* a_w, const int* a_len, i64 c, i32 i) {
    const i32* r = a_idx + c * K;
    int lo = 0, hi = a_len[c];
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (r[mid] < i) lo = mid + 1;
        else hi = mid;
    }
    return a_w[c * K + lo];
}

// Row i of the union: A's row i (a_idx, sorted) merged with A^T's (tr[tp[i] ..], sorted); an entry in both is
// l + r - l*r with l = A[i][c], r = A[c][i]. WRITE false: the row's length into cnt; true: the row into idx/w at ptr[i].
template <bool WRITE>
__global__ void union_kernel(i64 n, int K, const i32* a_idx, const float* a_w, const int* a_len, const i64* tp,
                             const u32* tr, int* cnt, const i64* ptr, i32* idx, float* w) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i32* ra = a_idx + i * K;
    const float* wa = a_w + i * K;
    const int la = a_len[i];
    const i64 t0 = tp[i], t1 = tp[i + 1];
    int x = 0;
    i64 y = t0, o = WRITE ? ptr[i] : 0;
    int c = 0;
    while (x < la || y < t1) {
        const i32 ca = x < la ? ra[x] : INT_MAX;
        const i32 ct = y < t1 ? (i32)tr[y] : INT_MAX;
        if (WRITE) {
            float v;
            i32 col;
            if (ca == ct) {
                const float l = wa[x], r = a_at(K, a_idx, a_w, a_len, ct, (i32)i);
                v = __fsub_rn(__fadd_rn(l, r), __fmul_rn(l, r));
                col = ca;
            } else if (ca < ct) {
                v = wa[x];
                col = ca;
            } else {
                v = a_at(K, a_idx, a_w, a_len, ct, (i32)i);
                col = ct;
            }
            idx[o] = col;
            w[o] = v;
            ++o;
        }
        ++c;
        if (ca <= ct) ++x;
        if (ct <= ca) ++y;
    }
    if (!WRITE) cnt[i] = c;
}

int bits_for(i64 n) {
    int b = 1;
    while (((i64)1 << b) < n) ++b;
    return b;
}

}  // namespace

// The graph of a kNN table on the host (int32 or int64 indices, float32 distances), uploaded TABLE_ROWS rows at a
// time: the whole table on the device took 180 bytes a node at 15 int64 neighbours (18 GB at 10^8 nodes).
constexpr i64 TABLE_ROWS = 1 << 20;
template <class T>
void memberships(i64 n, int k, const T* ki, const float* kd, bool fix_self, i32* a_idx, float* a_w, int* a_len) {
    const int K = k + (fix_self ? 1 : 0);
    Dev<int> err(2);  // err[0]: the first row naming a neighbour twice, err[1]: membership_kernel's bad
    {
        const int none[2] = {INT_MAX, 0};
        CK(cudaMemcpy(err.p, none, sizeof(none), cudaMemcpyHostToDevice));
    }
    const i64 rows = std::min(n, TABLE_ROWS);
    Dev<T> dki((size_t)rows * k);
    Dev<float> dkd((size_t)rows * k);
    for (i64 r0 = 0; r0 < n; r0 += rows) {
        const i64 nb = std::min(rows, n - r0);
        CK(cudaMemcpy(dki.p, ki + r0 * k, (size_t)nb * k * sizeof(T), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dkd.p, kd + r0 * k, (size_t)nb * k * sizeof(float), cudaMemcpyHostToDevice));
        membership_kernel<<<blocks(nb), TPB>>>(r0, nb, n, k, fix_self, dki.p, dkd.p, std::log2((double)K), a_idx, a_w,
                                               a_len, err.p, err.p + 1);
    }
    int ev[2];
    err.to_host(ev, 2);
    // in _knn_table's order, with its words
    if (ev[1] & 1) throw std::invalid_argument("knn_indices must lie in [-1, n)");
    if (ev[1] & 2) throw std::invalid_argument("knn_dists must be finite");
    if (ev[1] & 4) throw std::invalid_argument("knn_dists must be non-negative");
    const int e = ev[0];
    if (e != INT_MAX)
        throw std::invalid_argument("eca-umap: knn_indices row " + std::to_string(e) + " names the same neighbour twice");
}

DevCsr gpu_fuzzy_graph_up(i64 n, int k, const void* knn_idx, bool idx32, const float* knn_dist, bool fix_self) {
    const int K = k + (fix_self ? 1 : 0);
    Dev<i32> a_idx((size_t)n * K);
    Dev<float> a_w((size_t)n * K);
    Dev<int> a_len(n);
    if (idx32) memberships(n, k, (const i32*)knn_idx, knn_dist, fix_self, a_idx.p, a_w.p, a_len.p);
    else memberships(n, k, (const i64*)knn_idx, knn_dist, fix_self, a_idx.p, a_w.p, a_len.p);
    // A^T: A's entries (column, row) in row order, sorted stably by column
    Dev<i64> tp(n + 1);
    i64 m = 0;
    {
        Dev<int> cnt(n);
        CK(cudaMemset(cnt.p, 0, n * sizeof(int)));
        colcount_kernel<<<blocks(n), TPB>>>(n, K, a_idx.p, a_len.p, cnt.p);
        offsets64(cnt.p, tp.p, n);
        CK(cudaMemcpy(&m, tp.p + n, sizeof(i64), cudaMemcpyDeviceToHost));
    }
    Dev<u32> tr;
    {
        Dev<i64> off(n + 1);
        offsets64(a_len.p, off.p, n);
        Dev<u32> col(m), col2(m), row(m), row2(m);
        colrow_kernel<<<blocks(32 * n), TPB>>>(n, K, a_idx.p, a_len.p, off.p, col.p, row.p);
        off = Dev<i64>();
        cub::DoubleBuffer<u32> kb(col.p, col2.p), vb(row.p, row2.p);
        size_t tb = 0;
        CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, kb, vb, m, 0, bits_for(n)));
        {
            Dev<char> tmp(std::max<size_t>(tb, 1));
            CK(cub::DeviceRadixSort::SortPairs(tmp.p, tb, kb, vb, m, 0, bits_for(n)));
        }
        tr = std::move(vb.selector ? row2 : row);  // the sorted rows; the keys are tp's
    }
    DevCsr g;
    g.n = n;
    g.ptr = Dev<i64>(n + 1);
    {
        Dev<int> cnt(n);
        union_kernel<false><<<blocks(n), TPB>>>(n, K, a_idx.p, a_w.p, a_len.p, tp.p, tr.p, cnt.p, nullptr, nullptr,
                                                nullptr);
        offsets64(cnt.p, g.ptr.p, n);
    }
    CK(cudaMemcpy(&g.nnz, g.ptr.p + n, sizeof(i64), cudaMemcpyDeviceToHost));
    g.idx = Dev<i32>(g.nnz);
    g.w = Dev<float>(g.nnz);
    union_kernel<true><<<blocks(n), TPB>>>(n, K, a_idx.p, a_w.p, a_len.p, tp.p, tr.p, nullptr, g.ptr.p, g.idx.p,
                                           g.w.p);
    CK(cudaGetLastError());
    return g;
}

Csr gpu_fuzzy_graph(i64 n, int k, const void* knn_idx, bool idx32, const float* knn_dist, bool fix_self) {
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
