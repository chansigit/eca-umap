// The fuzzy graph of a kNN table, as umap-learn's fuzzy_simplicial_set: per-row bandwidths by bisection
// (smooth_knn_dist), membership strengths, then the fuzzy union A + A^T - A*A^T. The arithmetic is umap-learn
// 0.5.12's (scanpy's), float32 where it is float32 there, so the graph can be compared bit for bit.
// Missing neighbours (index -1) count nowhere: not in rho, the bandwidth or the row mean, and give no edge. A row
// naming the same neighbour twice is rejected (its two memberships would add up to more than 1).
#include "eca_umap.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

#include <omp.h>

namespace eu {

template <class I>
static Csr fuzzy_graph_t(i64 n, int k, const I* ki, const float* kd, bool fix_self, int threads) {
    if (k < 1) throw std::invalid_argument("eca-umap: the kNN table needs at least one column");
    if (threads < 1) throw std::invalid_argument("eca-umap: threads must be at least 1");
    const int K = k + (fix_self ? 1 : 0);  // columns, self first when fixed
    auto col = [&](i64 i, int j) -> i64 { return fix_self ? (j == 0 ? i : ki[i * k + j - 1]) : ki[i * k + j]; };
    auto dist = [&](i64 i, int j) -> float { return fix_self ? (j == 0 ? 0.0f : kd[i * k + j - 1]) : kd[i * k + j]; };
    const double target = std::log2((double)K);
    // umap-learn's np.mean of the whole table would set the bandwidth of rows whose distances are all zero; with
    // non-negative distances every membership of such a row is 1 whatever the bandwidth, so it is not computed.

    // directed memberships, one row of up to K entries per node
    std::vector<i32> a_idx((size_t)n * K);
    std::vector<float> a_w((size_t)n * K);
    std::vector<int> a_len(n);
    i64 repeat = -1;  // a row naming a neighbour twice (the smallest)
#pragma omp parallel for schedule(dynamic, 1024) num_threads(threads) if (threads > 1)
    for (i64 i = 0; i < n; ++i) {
        for (int j = 1; j < K; ++j) {  // per row O(K^2), K = a few dozen
            const i64 c = col(i, j);
            if (c < 0 || c == i) continue;
            bool dup = false;
            for (int t = 0; t < j && !dup; ++t) dup = col(i, t) == c;
            if (dup) {
#pragma omp critical(eu_fuzzy_repeat)
                if (repeat < 0 || i < repeat) repeat = i;
                break;
            }
        }
        float rho = 0.0f;
        for (int j = 0; j < K; ++j) {
            if (col(i, j) < 0) continue;
            float d = dist(i, j);
            if (d > 0.0f) { rho = d; break; }
        }
        // numba ignores the float32 `locals` inside umap-learn's prange loop: the bisection runs in float64
        double lo = 0.0, hi = FLT_MAX, mid = 1.0;
        for (int it = 0; it < 64; ++it) {
            double psum = 0.0;
            for (int j = 1; j < K; ++j) {
                if (col(i, j) < 0) continue;
                const float d = dist(i, j) - rho;
                if (d > 0) psum += std::exp(-((double)d / mid));
                else psum += 1.0;
            }
            if (std::fabs(psum - target) < 1e-5) break;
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
        if (rho > 0.0f) {
            float s = 0.0f;
            int kv = 0;
            for (int j = 0; j < K; ++j)
                if (col(i, j) >= 0) { s += dist(i, j); ++kv; }
            double mean_row = (double)s / (double)kv;
            if ((double)sigma < 1e-3 * mean_row) sigma = (float)(1e-3 * mean_row);
        }
        // memberships; self and missing (-1) entries give no edge
        i32* ri = &a_idx[(size_t)i * K];
        float* rw = &a_w[(size_t)i * K];
        int len = 0;
        for (int j = 0; j < K; ++j) {
            i64 c = col(i, j);
            if (c < 0 || c == i) continue;
            float d = dist(i, j);
            float v;
            if (d - rho <= 0.0f || sigma == 0.0f) v = 1.0f;
            else v = std::exp(-((d - rho) / sigma));
            if (v == 0.0f) continue;
            // insertion into the sorted row (a repeated neighbour was rejected above)
            int p = len;
            while (p > 0 && ri[p - 1] > c) --p;
            if (p > 0 && ri[p - 1] == c) { rw[p - 1] += v; continue; }
            for (int q = len; q > p; --q) { ri[q] = ri[q - 1]; rw[q] = rw[q - 1]; }
            ri[p] = (i32)c; rw[p] = v; ++len;
        }
        a_len[i] = len;
    }
    if (repeat >= 0)
        throw std::invalid_argument("eca-umap: knn_indices row " + std::to_string(repeat) +
                                    " names the same neighbour twice");

    // transpose: each thread owns a range of columns and reads every row in order, keeping that range's entries,
    // so each column is filled in row order (sorted) as by one thread, whatever the threads. Every thread reads the
    // whole table, sequentially: cheap next to the random writes it splits (PanSci kidney, 16 threads: 0.127 -> 0.051 s)
    const int Tt = (int)std::max<i64>(1, std::min<i64>(threads, n / 4096));
    std::vector<i64> t_ptr(n + 1, 0);
#pragma omp parallel num_threads(Tt) if (Tt > 1)
    {
        const i64 me = omp_get_thread_num(), nt = omp_get_num_threads();
        const i64 c0 = n * me / nt, c1 = n * (me + 1) / nt;
        for (i64 i = 0; i < n; ++i)
            for (int t = 0; t < a_len[i]; ++t) {
                const i64 c = a_idx[(size_t)i * K + t];
                if (c >= c0 && c < c1) ++t_ptr[c + 1];
            }
    }
    for (i64 i = 0; i < n; ++i) t_ptr[i + 1] += t_ptr[i];
    std::vector<i32> t_idx(t_ptr[n]);
    std::vector<float> t_w(t_ptr[n]);
    {
        std::vector<i64> pos(t_ptr.begin(), t_ptr.end() - 1);
#pragma omp parallel num_threads(Tt) if (Tt > 1)
        {
            const i64 me = omp_get_thread_num(), nt = omp_get_num_threads();
            const i64 c0 = n * me / nt, c1 = n * (me + 1) / nt;
            for (i64 i = 0; i < n; ++i)
                for (int t = 0; t < a_len[i]; ++t) {
                    const i64 c = a_idx[(size_t)i * K + t];
                    if (c >= c0 && c < c1) {
                        t_idx[pos[c]] = (i32)i;
                        t_w[pos[c]++] = a_w[(size_t)i * K + t];
                    }
                }
        }
    }

    // fuzzy union, row by row: both present -> (l + r) - l*r in float32, else the one value
    Csr g;
    g.n = n;
    g.ptr.assign(n + 1, 0);
#pragma omp parallel for schedule(dynamic, 1024) num_threads(threads) if (threads > 1)
    for (i64 i = 0; i < n; ++i) {
        const i32* ai = &a_idx[(size_t)i * K];
        int x = 0, y = 0, c = 0, la = a_len[i];
        i64 y0 = t_ptr[i], ly = t_ptr[i + 1] - y0;
        while (x < la || y < ly) {
            if (y >= ly || (x < la && ai[x] < t_idx[y0 + y])) ++x;
            else if (x >= la || t_idx[y0 + y] < ai[x]) ++y;
            else { ++x; ++y; }
            ++c;
        }
        g.ptr[i + 1] = c;
    }
    for (i64 i = 0; i < n; ++i) g.ptr[i + 1] += g.ptr[i];
    g.idx.resize(g.ptr[n]);
    g.w.resize(g.ptr[n]);
#pragma omp parallel for schedule(dynamic, 1024) num_threads(threads) if (threads > 1)
    for (i64 i = 0; i < n; ++i) {
        const i32* ai = &a_idx[(size_t)i * K];
        const float* aw = &a_w[(size_t)i * K];
        int x = 0, la = a_len[i];
        i64 y = t_ptr[i], ly = t_ptr[i + 1], o = g.ptr[i];
        while (x < la || y < ly) {
            if (y >= ly || (x < la && ai[x] < t_idx[y])) { g.idx[o] = ai[x]; g.w[o++] = aw[x++]; }
            else if (x >= la || t_idx[y] < ai[x]) { g.idx[o] = t_idx[y]; g.w[o++] = t_w[y++]; }
            else {
                float l = aw[x], r = t_w[y];
                float s = l + r;
                float p = l * r;
                g.idx[o] = ai[x];
                g.w[o++] = s - p;
                ++x; ++y;
            }
        }
    }
    return g;
}

Csr fuzzy_graph(i64 n, int k, const i64* ki, const float* kd, bool fix_self, int threads) {
    return fuzzy_graph_t(n, k, ki, kd, fix_self, threads);
}
Csr fuzzy_graph(i64 n, int k, const i32* ki, const float* kd, bool fix_self, int threads) {
    return fuzzy_graph_t(n, k, ki, kd, fix_self, threads);
}

}  // namespace eu
