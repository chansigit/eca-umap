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
#include <cstdlib>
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
// walk ("deep", fin = -1). (2) The deep ones walk, a warp each, all at once: where a walk stops depends only on the
// graph and on which nodes are leftovers, not on labels, so it stores the same kind of answer (a label, an earlier
// leftover, or its random part). (3) Every leftover follows its chain of earlier leftovers to a label.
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

// One walk a warp, `ssize` stack entries each (101 * the largest degree + 1, the CPU's bound), warps taking walks
// t, t + W, ...: each pop's row is read 32 entries at a time, the first hit in row order found by a ballot, the
// others pushed in row order (the CPU's stack, so the same walk).
__global__ void leftover_walk_kernel(i64 nd, const i32* deep, const i64* ptr, const i32* idx, const i32* lab,
                                     const char* left, i32* fin, i32* stacks, i64 ssize, u64 seed, u32 num_labels,
                                     unsigned long long* rnd) {
    const i64 w = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5, W = ((i64)gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    i32* stack = stacks + w * ssize;
    for (i64 t = w; t < nd; t += W) {
        const i32 i = deep[t];
        if (lane == 0) stack[0] = i;
        i64 sp = 1;
        bool found = false;
        i32 res = -1;
        for (int k = 0; k < 100 && !found && sp > 0; ++k) {
            __syncwarp();
            const i32 cur = stack[--sp];
            const i64 e1 = ptr[cur + 1];
            for (i64 eb = ptr[cur]; eb < e1 && !found; eb += 32) {
                const i64 e = eb + lane;
                const bool in = e < e1;
                i32 j = 0;
                bool hit = false;
                if (in) {
                    j = idx[e];
                    hit = !left[j] || j < i;
                }
                const u32 h = __ballot_sync(0xffffffffu, hit), v = __ballot_sync(0xffffffffu, in);
                if (h) {
                    const i32 jf = __shfl_sync(0xffffffffu, j, __ffs(h) - 1);
                    res = left[jf] ? -2 - jf : lab[jf];
                    found = true;
                } else {
                    if (in) stack[sp + lane] = j;
                    sp += __popc(v);
                }
            }
        }
        if (lane == 0) {
            if (!found) {
                res = (i32)below((u32)mix64(seed ^ (u64)i), num_labels);
                atomicAdd(rnd, 1ULL);
            }
            fin[i] = res;
        }
        __syncwarp();
    }
}

struct IsDeep {
    const i32* fin;
    __device__ bool operator()(i32 i) const { return fin[i] == -1; }
};

__global__ void maxdeg_kernel(i64 n, const i64* ptr, unsigned long long* out) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long d = i < n ? (unsigned long long)(ptr[i + 1] - ptr[i]) : 0ULL;
#pragma unroll
    for (int o = 16; o; o >>= 1) d = max(d, __shfl_xor_sync(0xffffffffu, d, o));
    if ((threadIdx.x & 31) == 0 && d) atomicMax(out, d);
}

__global__ void leftover_resolve_kernel(i64 m, const i32* list, i32* lab, const char* left, const i32* fin) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m) return;
    lab[list[t]] = leftover_label(list[t], left, lab, fin);  // every fin is a label or an earlier leftover now
}

// summed weights: one (part P, part Q) key per edge, sorted stably (equal keys keep node order, then row order: the
// CPU's order), then the sums of equal keys. A chunk is a range of parts [P0, P1): its nodes in part order (byp, a
// stable sort of the labels: a part's nodes in node order) and their rows, eoff[j] the place of node byp[j]'s row.
// Within one (P, Q) run that is node order and row order, as in one sort of every edge: the same sums, chunks or not.
__global__ void byp_len_kernel(i64 n, const i32* byp, const i64* ptr, i64* len) {
    const i64 j = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) len[j] = ptr[byp[j] + 1] - ptr[byp[j]];
}
__global__ void label_count_kernel(i64 n, const i32* lab, int* cnt) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(cnt + lab[i], 1);
}
__global__ void part_entries_kernel(i64 parts, const i64* pstart, const i64* eoff, i64* pent) {
    const i64 P = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (P <= parts) pent[P] = eoff[pstart[P]];
}
template <class W>
__global__ void pair_kernel(i64 j0, i64 j1, i64 e0, const i32* byp, const i64* eoff, const i64* ptr, const i32* idx,
                            const W* w, const i32* lab, int qbits, u64* key, double* val) {
    const i64 j = j0 + (((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5);  // a warp per node: contiguous stores
    if (j >= j1) return;
    const i32 i = byp[j];
    const u64 P = (u64)lab[i] << qbits;
    const i64 r = ptr[i], len = ptr[i + 1] - r, o = eoff[j] - e0;
    for (i64 t = threadIdx.x & 31; t < len; t += 32) {
        key[o + t] = P | (u64)lab[idx[r + t]];
        val[o + t] = (double)w[r + t];
    }
}

// Entries per chunk of the summed weights: about a quarter of the free device memory, at most 4 GB (40 bytes an
// entry: keys and values twice for the sort, run lengths and offsets) and at most 2^31 - 1 (cub's run-length
// encoding counts in int). ECA_UMAP_CUDA_CHUNK (entries) sets it (tests: chunked against whole).
inline i64 chunk_cap() {
    if (const char* e = std::getenv("ECA_UMAP_CUDA_CHUNK")) return std::max<long long>(1, std::atoll(e));
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    unsigned long long res = 0, used = 0;
    CK(cudaMemPoolGetAttribute(pool(), cudaMemPoolAttrReservedMemCurrent, &res));
    CK(cudaMemPoolGetAttribute(pool(), cudaMemPoolAttrUsedMemCurrent, &used));
    const size_t budget = std::min<size_t>((fr + (size_t)(res - used)) / 4, (size_t)4 << 30);
    return std::max<i64>((i64)1 << 20, std::min<i64>(INT_MAX, (i64)(budget / 40)));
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

// G: the level's layout graph; L: the summed weights of the level above (null at the top level), freed once used.
// park: G is moved to the host (and emptied) as soon as the coarsening no longer reads it (0.1.4 step 5): below the
// top before the summed weights (they read the level above's sums), at the top after them (they read G's weights)
DevCoarse gpu_coarsen_dev(DevCsr& G, DevCsrD* L, i64 parts, u64 seed, Csr* park) {
    const i64 n = G.n;
    DevCoarse C;
    C.parts = parts;
    // hubs: the `parts` highest degrees, labelled in ascending (degree, node) order (a stable sort keeps node order)
    Dev<i32> lab(n), iota(n), ord(n);
    {
        Dev<u32> deg(n), deg2(n);
        degree_kernel<<<blocks(n), TPB>>>(n, G.ptr.p, G.w.p, deg.p, iota.p);
        cub_call([&](void* t, size_t& b) {
            return cub::DeviceRadixSort::SortPairs(t, b, deg.p, deg2.p, iota.p, ord.p, n);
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
                unsigned long long md = 0;
                {
                    Dev<unsigned long long> d(1);
                    CK(cudaMemset(d.p, 0, sizeof(md)));
                    maxdeg_kernel<<<blocks(n), TPB>>>(n, G.ptr.p, d.p);
                    d.to_host(&md, 1);
                }
                Dev<i32> deep(ndeep);
                cub_call([&](void* t, size_t& b) {
                    return cub::DeviceSelect::If(t, b, cand.p, deep.p, cnt.p, m, IsDeep{fin.p});
                });
                // as many walks at once as stacks fit in 1 GB (ECA_UMAP_CUDA_WALKS sets it: tests)
                const i64 ssize = 101 * (i64)md + 1;
                i64 W = std::max<i64>(1, ((i64)1 << 30) / (ssize * 4));
                if (const char* e = std::getenv("ECA_UMAP_CUDA_WALKS")) W = std::max<long long>(1, std::atoll(e));
                W = std::min<i64>(W, ndeep);
                const unsigned grid = blocks(32 * W);
                Dev<i32> stacks((size_t)grid * (TPB / 32) * ssize);  // a stack for every warp of the grid
                Dev<unsigned long long> rnd(1);
                CK(cudaMemset(rnd.p, 0, sizeof(unsigned long long)));
                leftover_walk_kernel<<<grid, TPB>>>(ndeep, deep.p, G.ptr.p, G.idx.p, lab.p, flag.p, fin.p,
                                                              stacks.p, ssize, seed, (u32)std::max<i64>(parts, 1),
                                                              rnd.p);
                unsigned long long r = 0;
                rnd.to_host(&r, 1);
                C.random = (i64)r;
            }
            leftover_resolve_kernel<<<blocks(m), TPB>>>(m, cand.p, lab.p, flag.p, fin.p);
            C.outliers = m - C.random;
        }
    }

    if (park && !top) {
        *park = download(G);
        G = DevCsr();
    }
    // summed weights S = R^T W R, a chunk of parts at a time
    const int qbits = nbits(parts);
    {
        // the rows summed: G's (top) or the level above's sums
        const i64* sptr = top ? G.ptr.p : L->ptr.p;
        const i32* sidx = top ? G.idx.p : L->idx.p;
        const i64 m = top ? G.nnz : L->nnz;
        Dev<i32> byp(n);
        {
            Dev<i32> lab2(n);  // iota holds 0 .. n - 1 (unlabelled_kernel)
            cub_call([&](void* t, size_t& b) {
                return cub::DeviceRadixSort::SortPairs(t, b, (const u32*)lab.p, (u32*)lab2.p, iota.p, byp.p, n, 0,
                                                       qbits);
            });
        }
        Dev<i64> eoff(n + 1), pstart(parts + 1);
        {
            Dev<i64> len(n);
            byp_len_kernel<<<blocks(n), TPB>>>(n, byp.p, sptr, len.p);
            offsets64(len.p, eoff.p, n);
            Dev<int> pc(parts);
            CK(cudaMemset(pc.p, 0, parts * sizeof(int)));
            label_count_kernel<<<blocks(n), TPB>>>(n, lab.p, pc.p);
            offsets64(pc.p, pstart.p, parts);
        }
        // the chunks: ranges of parts of at most cap entries (one part more if a part alone is above it)
        const i64 cap = chunk_cap();
        std::vector<i64> pb{0};  // chunk boundaries, in parts
        if (m <= cap) {
            pb.push_back(parts);
        } else {
            std::vector<i64> pent(parts + 1);
            {
                Dev<i64> d(parts + 1);
                part_entries_kernel<<<blocks(parts + 1), TPB>>>(parts, pstart.p, eoff.p, d.p);
                d.to_host(pent.data(), parts + 1);
            }
            for (i64 P0 = 0; P0 < parts;) {
                i64 P1 = (i64)(std::upper_bound(pent.begin() + P0 + 1, pent.end(), pent[P0] + cap) - pent.begin()) - 1;
                if (P1 <= P0) P1 = P0 + 1;
                if (pent[P1] - pent[P0] > INT_MAX)
                    throw std::overflow_error("eca-umap CUDA: a part of " + std::to_string(pent[P1] - pent[P0]) +
                                              " entries, above 2^31 - 1");
                pb.push_back(P1);
                P0 = P1;
            }
        }
        auto at = [](const Dev<i64>& d, i64 k) {
            i64 v = 0;
            CK(cudaMemcpy(&v, d.p + k, sizeof(i64), cudaMemcpyDeviceToHost));
            return v;
        };
        i64 mc_max = 0;
        std::vector<i64> jb(pb.size()), eb(pb.size());  // node and entry boundaries of the chunks
        for (size_t c = 0; c < pb.size(); ++c) {
            jb[c] = c + 1 == pb.size() ? n : at(pstart, pb[c]);
            eb[c] = c + 1 == pb.size() ? m : at(eoff, jb[c]);
            if (c) mc_max = std::max(mc_max, eb[c] - eb[c - 1]);
        }
        pstart = Dev<i64>();
        Dev<u64> key(mc_max), key2(mc_max);
        Dev<double> val(mc_max), val2(mc_max);
        Dev<int> nrun(1), rlen(mc_max), roff(mc_max), nl(1);
        Dev<int> rowcnt(parts);
        CK(cudaMemset(rowcnt.p, 0, parts * sizeof(int)));
        const bool one = pb.size() == 2;
        std::vector<Dev<i32>> cidx;
        std::vector<Dev<double>> cw;
        i64 ns_all = 0;
        for (size_t c = 0; c + 1 < pb.size(); ++c) {
            const i64 j0 = jb[c], j1 = jb[c + 1], e0 = eb[c], mc = eb[c + 1] - e0;
            if (top) pair_kernel<<<blocks(32 * (j1 - j0)), TPB>>>(j0, j1, e0, byp.p, eoff.p, sptr, sidx, G.w.p, lab.p,
                                                                 qbits, key.p, val.p);
            else pair_kernel<<<blocks(32 * (j1 - j0)), TPB>>>(j0, j1, e0, byp.p, eoff.p, sptr, sidx, L->w.p, lab.p,
                                                             qbits, key.p, val.p);
            cub::DoubleBuffer<u64> kb(key.p, key2.p);
            cub::DoubleBuffer<double> vb(val.p, val2.p);
            cub_call([&](void* t, size_t& b) {
                return cub::DeviceRadixSort::SortPairs(t, b, kb, vb, mc, 0, 2 * qbits);
            });
            const u64* sk = kb.Current();
            u64* uk = kb.Alternate();
            const double* sv = vb.Current();
            double* sums = vb.Alternate();
            cub_call([&](void* t, size_t& b) {
                return cub::DeviceRunLengthEncode::Encode(t, b, sk, uk, rlen.p, nrun.p, (int)mc);
            });
            int ns = 0;
            nrun.to_host(&ns, 1);
            cub_call([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSum(t, b, rlen.p, roff.p, ns); });
            // the long runs are summed on the host first, their values brought over a chunk at a time into one small
            // buffer (a buffer for all of them, 6 MB on kidney's level 1, cost 2 ms of page faults); then the device
            // sums the others
            Dev<int> lid(ns);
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
                        const int cc = std::min(CH, ll[j] - k0);
                        CK(cudaMemcpy(buf.data(), sv + lo[j] + k0, cc * sizeof(double), cudaMemcpyDeviceToHost));
                        for (int k = 0; k < cc; ++k) s += buf[k];
                    }
                    ls[j] = s;
                }
            }
            run_sum_kernel<<<blocks(ns), TPB>>>(ns, roff.p, rlen.p, sv, sums);
            if (nlong) {
                Dev<double> dls(ls.data(), nlong);
                put_runs_kernel<<<blocks(nlong), TPB>>>(nlong, lid.p, dls.p, sums);
            }
            Dev<i32> ci(ns);
            Dev<double> cv(ns);
            CK(cudaMemcpy(cv.p, sums, ns * sizeof(double), cudaMemcpyDeviceToDevice));
            split_kernel<<<blocks(ns), TPB>>>(ns, uk, qbits, ci.p, rowcnt.p);
            cidx.push_back(std::move(ci));
            cw.push_back(std::move(cv));
            ns_all += ns;
        }
        key = Dev<u64>(); key2 = Dev<u64>(); val = Dev<double>(); val2 = Dev<double>();
        rlen = Dev<int>(); roff = Dev<int>(); byp = Dev<i32>(); eoff = Dev<i64>();
        if (!top) *L = DevCsrD();  // the level above's sums are not needed any more
        if (park && top) {
            *park = download(G);
            G = DevCsr();
        }
        C.S.n = parts;
        C.S.nnz = ns_all;
        C.S.ptr = Dev<i64>(parts + 1);
        offsets64(rowcnt.p, C.S.ptr.p, parts);
        if (one) {
            C.S.idx = std::move(cidx[0]);
            C.S.w = std::move(cw[0]);
        } else {
            C.S.idx = Dev<i32>(ns_all);
            C.S.w = Dev<double>(ns_all);
            i64 o = 0;
            for (size_t c = 0; c < cidx.size(); ++c) {
                const i64 k = (i64)cidx[c].n;
                CK(cudaMemcpy(C.S.idx.p + o, cidx[c].p, k * sizeof(i32), cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(C.S.w.p + o, cw[c].p, k * sizeof(double), cudaMemcpyDeviceToDevice));
                cidx[c] = Dev<i32>();
                cw[c] = Dev<double>();
                o += k;
            }
        }
    }
    // transition graph
    {
        Dev<double> inv(parts);
        Dev<int> tc(parts);
        trans_count_kernel<<<blocks(parts), TPB>>>(parts, C.S.ptr.p, C.S.idx.p, C.S.w.p, inv.p, tc.p);
        C.T.n = parts;
        C.T.ptr = Dev<i64>(parts + 1);
        offsets64(tc.p, C.T.ptr.p, parts);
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
    DevCoarse D = gpu_coarsen_dev(g, L ? &l : nullptr, parts, seed, nullptr);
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
