// One coarsening step of the recursive initialization on the GPU (init.cpp's coarsen), with the same result as the
// CPU: the same hubs, the same label propagation (votes summed in float32 in row order, ties to the label seen
// last), the same leftovers walk, the same summed weights (exact float64 sums, so in any order) and transition
// weights (float64 without fused multiply-adds).
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>

#include <algorithm>
#include <vector>

#include "common.cuh"

namespace eu {
namespace {

constexpr int N_ITER_GPU = 100;      // init.cpp N_ITER
constexpr double SHARE_GPU = 0.1;    // init.cpp SHARE

// float32 row sums in row order (scipy's csr sum)
__global__ void degree_kernel(i64 n, const i64* ptr, const float* w, u32* key, i32* iota) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (i64 e = ptr[i]; e < ptr[i + 1]; ++e) s = __fadd_rn(s, w[e]);
    key[i] = __float_as_uint(s);  // non-negative floats sort as their bits
    iota[i] = (i32)i;
}

__global__ void hub_kernel(i64 n, i64 parts, const i32* ord, i32* lab) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < parts) lab[ord[n - parts + t]] = (i32)t;
}

__global__ void unlabelled_kernel(i64 n, const i32* lab, char* flag, i32* iota) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    flag[i] = lab[i] < 0;
    iota[i] = (i32)i;
}

// The threshold of a coarse level's vote: a share of the node's total weight (summed in row order in float64); it
// does not change between iterations, so it is computed once.
__global__ void threshold_kernel(i64 n, const i64* ptr, const float* w, double* thr) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double total = 0.0;
    for (i64 e = ptr[i]; e < ptr[i + 1]; ++e) total = __dadd_rn(total, (double)w[e]);
    thr[i] = __dmul_rn(SHARE_GPU, total);
}

// The vote of candidate c, one warp: among its labelled neighbours, the label with the most weight (summed in row
// order in float32) if that reaches the threshold (1 at the top level, thr[i] below); on ties the label whose first
// neighbour comes last (the CPU's scan keeps the last of equal sums). Lane l takes the labels first met at row
// positions l, l + 32, ...: their sums, then the warp's maximum of (sum, first position), which is unique, so the
// result does not depend on which lane found what. A row of up to VCAP entries is read once into shared memory.
constexpr int VCAP = 256;
__global__ void vote_kernel(i64 nc, const i32* cand, const i64* ptr, const i32* idx, const float* w, const i32* lab,
                            const double* thr, i32* res, int* newly) {
    __shared__ i32 sl[TPB / 32][VCAP];
    __shared__ float sw[TPB / 32][VCAP];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const i64 c = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (c >= nc) return;  // the whole warp
    const i32 i = cand[c];
    const i64 e0 = ptr[i], d = ptr[i + 1] - e0;
    const bool sh = d <= VCAP;
    if (sh) {
        for (i64 k = lane; k < d; k += 32) {
            sl[wid][k] = lab[idx[e0 + k]];
            sw[wid][k] = w[e0 + k];
        }
        __syncwarp();
    }
    auto L = [&](i64 k) { return sh ? sl[wid][k] : lab[idx[e0 + k]]; };
    auto W = [&](i64 k) { return sh ? sw[wid][k] : w[e0 + k]; };
    const double floor = thr ? thr[i] : 1.0;
    float bv = 0.0f;
    long long bk = -1;
    i32 bl = -1;
    for (i64 k = lane; k < d; k += 32) {
        const i32 l = L(k);
        if (l < 0) continue;
        bool seen = false;
        for (i64 f = 0; f < k && !seen; ++f) seen = L(f) == l;
        if (seen) continue;
        float v = 0.0f;
        for (i64 f = k; f < d; ++f)
            if (L(f) == l) v = __fadd_rn(v, W(f));
        if ((double)v >= floor && (bk < 0 || v > bv || (v == bv && k > bk))) { bv = v; bk = k; bl = l; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const long long ok = __shfl_xor_sync(0xffffffffu, bk, o);
        const i32 ol = __shfl_xor_sync(0xffffffffu, bl, o);
        if (ok >= 0 && (bk < 0 || ov > bv || (ov == bv && ok > bk))) { bv = ov; bk = ok; bl = ol; }
    }
    if (lane == 0) {
        res[c] = bl;
        if (bl >= 0) atomicAdd(newly, 1);
    }
}

__global__ void apply_kernel(i64 nc, const i32* cand, const i32* res, i32* lab) {
    const i64 c = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nc && res[c] >= 0) lab[cand[c]] = res[c];
}

__global__ void mark_kernel(i64 nc, const i32* cand, const i32* res, const i64* ptr, const i32* idx, const i32* lab,
                            char* mark) {
    const i64 c = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc || res[c] < 0) return;
    const i32 i = cand[c];
    for (i64 e = ptr[i]; e < ptr[i + 1]; ++e) {
        const i32 j = idx[e];
        if (lab[j] < 0) mark[j] = 1;  // idempotent
    }
}

__global__ void clear_kernel(i64 m, const i32* list, char* mark) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < m) mark[list[t]] = 0;
}

// The leftovers. On the CPU they are taken one after the other in node order, each from the first labelled node a
// bounded depth-first walk meets (else a random part), and a leftover sees the labels the earlier ones got: when
// leftover i is taken, the labelled nodes are the non-leftovers and the leftovers before i. The same result in
// parallel: (1) each leftover scans its own row (the walk's first step) for the first node labelled at its time: a
// non-leftover gives its label, an earlier leftover j gives "j's label" (fin = -2 - j); a row with neither needs the
// walk ("deep", fin = -1). (2) The deep ones walk in node order, one thread, as on the CPU. (3) The others follow
// their chain of earlier leftovers (it ends at a label or at a deep one).
__device__ __forceinline__ i32 leftover_label(i32 j, const char* left, const i32* lab, const i32* fin) {
    if (!left[j]) return lab[j];
    i32 v = fin[j];
    while (v <= -2) {
        j = -2 - v;
        v = fin[j];
    }
    return v >= 0 ? v : lab[j];  // a deep one: walked already
}

__global__ void leftover_scan_kernel(i64 m, const i32* list, const i64* ptr, const i32* idx, const i32* lab,
                                     const char* left, i32* fin, int* ndeep) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m) return;
    const i32 i = list[t];
    i32 f = -1;
    for (i64 e = ptr[i]; e < ptr[i + 1]; ++e) {
        const i32 j = idx[e];
        if (!left[j]) { f = lab[j]; break; }
        if (j < i) { f = -2 - j; break; }
    }
    fin[i] = f;
    if (f == -1) atomicAdd(ndeep, 1);
}

__global__ void leftover_walk_kernel(i64 m, const i32* list, const i64* ptr, const i32* idx, i32* lab,
                                     const char* left, const i32* fin, i32* stack, u64 seed, u32 num_labels,
                                     i64* rnd) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    i64 r = 0;
    for (i64 t = 0; t < m; ++t) {
        const i32 i = list[t];
        if (fin[i] != -1) continue;
        i64 sp = 0;
        stack[sp++] = i;
        bool found = false;
        for (int k = 0; k < 100 && !found && sp > 0; ++k) {
            const i32 cur = stack[--sp];
            for (i64 e = ptr[cur]; e < ptr[cur + 1]; ++e) {
                const i32 j = idx[e];
                if (!left[j] || j < i) { lab[i] = leftover_label(j, left, lab, fin); found = true; break; }
                stack[sp++] = j;
            }
        }
        if (!found) { lab[i] = (i32)below((u32)mix64(seed ^ (u64)i), num_labels); ++r; }
    }
    *rnd = r;
}

__global__ void leftover_resolve_kernel(i64 m, const i32* list, i32* lab, const char* left, const i32* fin) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m) return;
    const i32 i = list[t];
    if (fin[i] != -1) lab[i] = leftover_label(i, left, lab, fin);
}

// summed weights: one (part P, part Q) key per edge, sorted (stably: equal keys keep node order, then row order,
// the CPU's order), then the sums of equal keys
// the row holding entry e (rows of skewed lengths make per-row threads wait on the longest)
__device__ __forceinline__ i64 row_of(const i64* ptr, i64 n, i64 e) {
    i64 lo = 0, hi = n;  // ptr[lo] <= e < ptr[hi]
    while (hi - lo > 1) {
        const i64 mid = (lo + hi) >> 1;
        if (ptr[mid] <= e) lo = mid;
        else hi = mid;
    }
    return lo;
}

template <class W>
__global__ void pair_kernel(i64 m, i64 n, const i64* ptr, const i32* idx, const W* w, const i32* lab, int qbits,
                            u64* key, double* val) {
    const i64 e = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= m) return;
    key[e] = ((u64)lab[row_of(ptr, n, e)] << qbits) | (u64)lab[idx[e]];
    val[e] = (double)w[e];
}

// one run of equal keys summed in order from 0, as the CPU's acc[Q] += w: below the top level the weights are
// float64 sums themselves and their sum depends on the order. Kidney's levels 2 and 3 have runs of 265,611 and
// 229,349 entries, each a chain of dependent additions in one thread (13.6 and 11.8 ms on a 2080 Ti, a load's wait
// in every link): the values come 16 at a time, the next 16 loaded while these are added. Same order, same bits.
// Runs of LONG_RUN entries or more are summed on the host (below), in the same order: an addition costs about 1 ns
// there against 22 ns on GPUs with slow float64 (the L40S). The host sums before run_sum_kernel starts: the copies
// would wait for it on the same stream.
constexpr int LONG_RUN = 4096;
__global__ void run_sum_kernel(i64 runs, const int* off, const int* len, const double* val, double* out) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= runs || len[t] >= LONG_RUN) return;
    constexpr int C = 16;
    double s = 0.0;
    int k = off[t];
    const int e = k + len[t];
    if (e - k >= 2 * C) {
        double v[C];
#pragma unroll
        for (int u = 0; u < C; ++u) v[u] = __ldg(val + k + u);
        for (k += C; k + C <= e; k += C) {
            double w[C];
#pragma unroll
            for (int u = 0; u < C; ++u) w[u] = __ldg(val + k + u);
#pragma unroll
            for (int u = 0; u < C; ++u) s = __dadd_rn(s, v[u]);
#pragma unroll
            for (int u = 0; u < C; ++u) v[u] = w[u];
        }
#pragma unroll
        for (int u = 0; u < C; ++u) s = __dadd_rn(s, v[u]);
    }
    for (; k < e; ++k) s = __dadd_rn(s, val[k]);
    out[t] = s;
}

struct IsLongRun {
    const int* len;
    __device__ bool operator()(int t) const { return len[t] >= LONG_RUN; }
};
__global__ void gather_runs_kernel(int m, const int* id, const int* off, const int* len, int* o, int* l) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m) {
        o[j] = off[id[j]];
        l[j] = len[id[j]];
    }
}
__global__ void put_runs_kernel(int m, const int* id, const double* sum, double* out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m) out[id[j]] = sum[j];
}

__global__ void split_kernel(i64 m, const u64* key, int qbits, i32* col, int* rowcnt) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m) return;
    col[t] = (i32)(key[t] & (((u64)1 << qbits) - 1));
    atomicAdd(rowcnt + (key[t] >> qbits), 1);
}

// transition weights of a part row (init.cpp transition): count, then fill
__global__ void trans_count_kernel(i64 n, const i64* ptr, const i32* idx, const double* w, double* inv, int* cnt) {
    const i64 P = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= n) return;
    double out = 0.0;
    int c = 0;
    for (i64 e = ptr[P]; e < ptr[P + 1]; ++e)
        if (idx[e] != P) { out = __dadd_rn(out, w[e]); ++c; }
    inv[P] = __ddiv_rn(1.0, out > 0.0 ? out : 1.0);
    cnt[P] = c;
}

__device__ __forceinline__ i64 find_in_row(const i64* ptr, const i32* idx, i64 r, i32 c) {  // -1: absent
    i64 lo = ptr[r], hi = ptr[r + 1];
    while (lo < hi) {
        const i64 mid = (lo + hi) >> 1;
        if (idx[mid] < c) lo = mid + 1;
        else hi = mid;
    }
    return lo < ptr[r + 1] && idx[lo] == c ? lo : -1;
}

// a warp per row P (an entry's row was a binary search over all rows, and the diagonal's another per entry: 8.8 ms
// for kidney's level 1 on a 2080 Ti)
__global__ void trans_fill_kernel(i64 n, const i64* ptr, const i32* idx, const double* w, const double* inv,
                                  const i64* tptr, i32* tidx, float* tw) {
    const i64 P = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (P >= n) return;  // the whole warp
    const i64 b = ptr[P], e1 = ptr[P + 1];
    // its place in row P of T: the diagonal, if there, is left out (rows are sorted)
    const bool diag = find_in_row(ptr, idx, P, (i32)P) >= 0;
    const double iP = inv[P];
    for (i64 e = b + (threadIdx.x & 31); e < e1; e += 32) {
        const i32 Q = idx[e];
        if (Q == (i32)P) continue;
        const i64 o = tptr[P] + (e - b) - (Q > (i32)P && diag ? 1 : 0);
        const i64 f = find_in_row(ptr, idx, Q, (i32)P);
        const double sqp = f >= 0 ? w[f] : 0.0;
        const double d1 = __dmul_rn(iP, w[e]);
        const double d2 = __dmul_rn(inv[Q], sqp);
        double v = __dsub_rn(__dadd_rn(d1, d2), __dmul_rn(d1, d2));
        v = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
        tidx[o] = Q;
        tw[o] = (float)v;
    }
}

int nbits(i64 n) {
    int b = 1;
    while (((i64)1 << b) < n) ++b;
    return b;
}

template <class F>
void cub_call(F f) {  // query the temporary size, allocate, run
    size_t tb = 0;
    CK(f(nullptr, tb));
    Dev<char> tmp(std::max<size_t>(tb, 1));
    CK(f(tmp.p, tb));
}

}  // namespace

// CSR with float64 weights on the device
struct DevCsrD {
    i64 n = 0, nnz = 0;
    Dev<i64> ptr;
    Dev<i32> idx;
    Dev<double> w;
};

struct DevCoarse {
    Dev<i32> labels;
    i64 parts = 0;
    DevCsrD S;
    DevCsr T;
    int iterations = 0;
    i64 propagated = 0, outliers = 0, random = 0;
};

// G: the level's layout graph; L: the summed weights of the level above (null at the top level).
DevCoarse gpu_coarsen_dev(const DevCsr& G, const DevCsrD* L, i64 parts, u64 seed) {
    const i64 n = G.n;
    DevCoarse C;
    C.parts = parts;
    // hubs: the `parts` highest degrees, labelled in ascending (degree, node) order (a stable sort keeps node order)
    Dev<i32> lab(n), iota(n), ord(n);
    {
        Dev<u32> deg(n), deg2(n);
        degree_kernel<<<blocks(n), TPB>>>(n, G.ptr.p, G.w.p, deg.p, iota.p);
        cub_call([&](void* t, size_t& b) {
            return cub::DeviceRadixSort::SortPairs(t, b, deg.p, deg2.p, iota.p, ord.p, (int)n);
        });
    }
    CK(cudaMemset(lab.p, 0xff, n * sizeof(i32)));
    hub_kernel<<<blocks(parts), TPB>>>(n, parts, ord.p, lab.p);

    // label propagation
    const bool top = L == nullptr;
    Dev<char> flag(n), mark(n);
    CK(cudaMemset(mark.p, 0, n));
    Dev<i32> cand(n), res(n);
    Dev<double> thr(top ? 0 : n);
    if (!top) threshold_kernel<<<blocks(n), TPB>>>(n, G.ptr.p, G.w.p, thr.p);
    Dev<int> cnt(1), newly(1);
    unlabelled_kernel<<<blocks(n), TPB>>>(n, lab.p, flag.p, iota.p);
    cub_call([&](void* t, size_t& b) {
        return cub::DeviceSelect::Flagged(t, b, iota.p, flag.p, cand.p, cnt.p, (int)n);
    });
    int nc = 0;
    cnt.to_host(&nc, 1);
    const i64 unlabelled0 = nc;
    i64 unlabelled = nc;
    for (int it = 0; it < N_ITER_GPU && nc > 0; ++it) {
        ++C.iterations;
        CK(cudaMemset(newly.p, 0, sizeof(int)));
        vote_kernel<<<blocks(32 * (i64)nc), TPB>>>(nc, cand.p, G.ptr.p, G.idx.p, G.w.p, lab.p, top ? nullptr : thr.p,
                                                   res.p, newly.p);
        apply_kernel<<<blocks(nc), TPB>>>(nc, cand.p, res.p, lab.p);
        mark_kernel<<<blocks(nc), TPB>>>(nc, cand.p, res.p, G.ptr.p, G.idx.p, lab.p, mark.p);
        int nw = 0;
        newly.to_host(&nw, 1);
        if (nw == 0) break;
        unlabelled -= nw;
        cub_call([&](void* t, size_t& b) {
            return cub::DeviceSelect::Flagged(t, b, iota.p, mark.p, cand.p, cnt.p, (int)n);
        });
        cnt.to_host(&nc, 1);
        clear_kernel<<<blocks(nc), TPB>>>(nc, cand.p, mark.p);
    }
    C.propagated = unlabelled0 - unlabelled;

    // leftovers
    {
        unlabelled_kernel<<<blocks(n), TPB>>>(n, lab.p, flag.p, iota.p);
        cub_call([&](void* t, size_t& b) {
            return cub::DeviceSelect::Flagged(t, b, iota.p, flag.p, cand.p, cnt.p, (int)n);
        });
        int m = 0;
        cnt.to_host(&m, 1);
        if (m) {  // flag: the leftovers
            Dev<i32> fin(n);
            CK(cudaMemset(newly.p, 0, sizeof(int)));
            leftover_scan_kernel<<<blocks(m), TPB>>>(m, cand.p, G.ptr.p, G.idx.p, lab.p, flag.p, fin.p, newly.p);
            int ndeep = 0;
            newly.to_host(&ndeep, 1);
            if (ndeep) {
                i64 maxdeg = 0;
                {
                    std::vector<i64> hp(n + 1);
                    G.ptr.to_host(hp.data(), n + 1);
                    for (i64 i = 0; i < n; ++i) maxdeg = std::max(maxdeg, hp[i + 1] - hp[i]);
                }
                Dev<i32> stack((size_t)(101 * maxdeg + 1));
                Dev<i64> rnd(1);
                leftover_walk_kernel<<<1, 1>>>(m, cand.p, G.ptr.p, G.idx.p, lab.p, flag.p, fin.p, stack.p, seed,
                                               (u32)std::max<i64>(parts, 1), rnd.p);
                rnd.to_host(&C.random, 1);
            }
            leftover_resolve_kernel<<<blocks(m), TPB>>>(m, cand.p, lab.p, flag.p, fin.p);
            C.outliers = m - C.random;
        }
    }

    // summed weights S = R^T W R
    const int qbits = nbits(parts);
    {
        const i64 m = top ? G.nnz : L->nnz;
        Dev<u64> key(m), key2(m);
        Dev<double> val(m), val2(m);
        if (top) pair_kernel<<<blocks(m), TPB>>>(m, n, G.ptr.p, G.idx.p, G.w.p, lab.p, qbits, key.p, val.p);
        else pair_kernel<<<blocks(m), TPB>>>(m, n, L->ptr.p, L->idx.p, L->w.p, lab.p, qbits, key.p, val.p);
        cub_call([&](void* t, size_t& b) {
            return cub::DeviceRadixSort::SortPairs(t, b, key.p, key2.p, val.p, val2.p, (int)m, 0, 2 * qbits);
        });
        Dev<int> nrun(1), rlen(m), roff(m);
        cub_call([&](void* t, size_t& b) {
            return cub::DeviceRunLengthEncode::Encode(t, b, key2.p, key.p, rlen.p, nrun.p, (int)m);
        });
        int ns = 0;
        nrun.to_host(&ns, 1);
        cub_call([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSum(t, b, rlen.p, roff.p, ns); });
        // the long runs are summed on the host first, their values brought over a chunk at a time into one small
        // buffer (a buffer for all of them, 6 MB on kidney's level 1, cost 2 ms of page faults); then the device
        // sums the others
        Dev<int> lid(ns), nl(1);
        cub_call([&](void* t, size_t& b) {
            return cub::DeviceSelect::If(t, b, cub::CountingInputIterator<int>(0), lid.p, nl.p, ns,
                                         IsLongRun{rlen.p});
        });
        int nlong = 0;
        nl.to_host(&nlong, 1);
        std::vector<double> ls(nlong);
        if (nlong) {
            std::vector<int> lo(nlong), ll(nlong);
            Dev<int> loff(nlong), llen(nlong);
            gather_runs_kernel<<<blocks(nlong), TPB>>>(nlong, lid.p, roff.p, rlen.p, loff.p, llen.p);
            loff.to_host(lo.data(), nlong);
            llen.to_host(ll.data(), nlong);
            constexpr int CH = 32768;
            std::vector<double> buf(CH);
            for (int j = 0; j < nlong; ++j) {
                double s = 0.0;
                for (int k0 = 0; k0 < ll[j]; k0 += CH) {
                    const int c = std::min(CH, ll[j] - k0);
                    CK(cudaMemcpy(buf.data(), val2.p + lo[j] + k0, c * sizeof(double), cudaMemcpyDeviceToHost));
                    for (int k = 0; k < c; ++k) s += buf[k];
                }
                ls[j] = s;
            }
        }
        run_sum_kernel<<<blocks(ns), TPB>>>(ns, roff.p, rlen.p, val2.p, val.p);
        if (nlong) {
            Dev<double> dls(ls.data(), nlong);
            put_runs_kernel<<<blocks(nlong), TPB>>>(nlong, lid.p, dls.p, val.p);
        }
        C.S.n = parts;
        C.S.nnz = ns;
        C.S.ptr = Dev<i64>(parts + 1);
        C.S.idx = Dev<i32>(ns);
        C.S.w = Dev<double>(ns);
        CK(cudaMemcpy(C.S.w.p, val.p, ns * sizeof(double), cudaMemcpyDeviceToDevice));
        Dev<int> rowcnt(parts);
        CK(cudaMemset(rowcnt.p, 0, parts * sizeof(int)));
        split_kernel<<<blocks(ns), TPB>>>(ns, key.p, qbits, C.S.idx.p, rowcnt.p);
        CK(cudaMemset(C.S.ptr.p, 0, sizeof(i64)));
        cub_call([&](void* t, size_t& b) {
            return cub::DeviceScan::InclusiveSum(t, b, rowcnt.p, C.S.ptr.p + 1, (int)parts);
        });
    }
    // transition graph
    {
        Dev<double> inv(parts);
        Dev<int> tc(parts);
        trans_count_kernel<<<blocks(parts), TPB>>>(parts, C.S.ptr.p, C.S.idx.p, C.S.w.p, inv.p, tc.p);
        C.T.n = parts;
        C.T.ptr = Dev<i64>(parts + 1);
        CK(cudaMemset(C.T.ptr.p, 0, sizeof(i64)));
        cub_call([&](void* t, size_t& b) {
            return cub::DeviceScan::InclusiveSum(t, b, tc.p, C.T.ptr.p + 1, (int)parts);
        });
        CK(cudaMemcpy(&C.T.nnz, C.T.ptr.p + parts, sizeof(i64), cudaMemcpyDeviceToHost));
        C.T.idx = Dev<i32>(C.T.nnz);
        C.T.w = Dev<float>(C.T.nnz);
        trans_fill_kernel<<<blocks(32 * parts), TPB>>>(parts, C.S.ptr.p, C.S.idx.p, C.S.w.p, inv.p, C.T.ptr.p,
                                                       C.T.idx.p, C.T.w.p);
    }
    CK(cudaGetLastError());
    C.labels = std::move(lab);
    return C;
}

// The same from host graphs, the result copied back (init.cpp's level() with device 1).
Coarse gpu_coarsen(const Csr& G, const CsrD* L, i64 parts, u64 seed) {
    TrimPool trim;
    DevCsr g;
    g.n = G.n;
    g.nnz = G.nnz();
    g.ptr = Dev<i64>(G.ptr.data(), G.ptr.size());
    g.idx = Dev<i32>(G.idx.data(), G.idx.size());
    g.w = Dev<float>(G.w.data(), G.w.size());
    DevCsrD l;
    if (L) {
        l.n = L->n;
        l.nnz = (i64)L->idx.size();
        l.ptr = Dev<i64>(L->ptr.data(), L->ptr.size());
        l.idx = Dev<i32>(L->idx.data(), L->idx.size());
        l.w = Dev<double>(L->w.data(), L->w.size());
    }
    DevCoarse D = gpu_coarsen_dev(g, L ? &l : nullptr, parts, seed);
    Coarse C;
    C.parts = parts;
    C.iterations = D.iterations;
    C.propagated = D.propagated;
    C.outliers = D.outliers;
    C.random = D.random;
    C.labels.resize(G.n);
    D.labels.to_host(C.labels.data(), G.n);
    C.S.n = parts;
    C.S.ptr.resize(parts + 1);
    C.S.idx.resize(D.S.nnz);
    C.S.w.resize(D.S.nnz);
    D.S.ptr.to_host(C.S.ptr.data(), parts + 1);
    D.S.idx.to_host(C.S.idx.data(), D.S.nnz);
    D.S.w.to_host(C.S.w.data(), D.S.nnz);
    C.T.n = parts;
    C.T.ptr.resize(parts + 1);
    C.T.idx.resize(D.T.nnz);
    C.T.w.resize(D.T.nnz);
    D.T.ptr.to_host(C.T.ptr.data(), parts + 1);
    D.T.idx.to_host(C.T.idx.data(), D.T.nnz);
    D.T.w.to_host(C.T.w.data(), D.T.nnz);
    return C;
}

}  // namespace eu
