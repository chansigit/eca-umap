// One coarsening step of the recursive initialization on the GPU (init.cpp's coarsen), with the same result as the
// CPU: the same hubs, the same label propagation (votes summed in float32 in row order, ties to the label seen
// last), the same leftovers walk, the same summed weights (exact float64 sums, so in any order) and transition
// weights (float64 without fused multiply-adds).
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>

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

// The vote of candidate c: among its labelled neighbours, the label with the most weight (summed in row order, in
// float32) if that reaches the threshold; on ties the label whose first neighbour comes last. A label's first
// occurrence in the row sums the whole row for it (rows are short; hubs are labelled already).
__global__ void vote_kernel(i64 nc, const i32* cand, const i64* ptr, const i32* idx, const float* w, const i32* lab,
                            bool top, i32* res, int* newly) {
    const i64 c = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    const i32 i = cand[c];
    const i64 e0 = ptr[i], e1 = ptr[i + 1];
    double total = 0.0;
    for (i64 e = e0; e < e1; ++e) total = __dadd_rn(total, (double)w[e]);
    double best = top ? 1.0 : __dmul_rn(SHARE_GPU, total);
    i32 pick = -1;
    for (i64 e = e0; e < e1; ++e) {
        const i32 l = lab[idx[e]];
        if (l < 0) continue;
        bool seen = false;
        for (i64 f = e0; f < e; ++f)
            if (lab[idx[f]] == l) { seen = true; break; }
        if (seen) continue;
        float v = 0.0f;
        for (i64 f = e; f < e1; ++f)
            if (lab[idx[f]] == l) v = __fadd_rn(v, w[f]);
        const double vd = (double)v;
        if (vd > best) { best = vd; pick = l; }
        else if (vd == best) pick = l;
    }
    res[c] = pick;
    if (pick >= 0) atomicAdd(newly, 1);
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

// The leftovers, one after the other in node order as on the CPU (a later one can take the label an earlier one got):
// the first labelled neighbour found by a bounded depth-first walk, else a random part.
__global__ void leftovers_kernel(i64 m, const i32* list, const i64* ptr, const i32* idx, i32* lab, i32* stack,
                                 u64 seed, u32 num_labels, i64* counts) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    i64 outl = 0, rnd = 0;
    for (i64 t = 0; t < m; ++t) {
        const i32 i = list[t];
        if (lab[i] >= 0) continue;
        i64 sp = 0;
        stack[sp++] = i;
        bool found = false;
        for (int k = 0; k < 100 && !found && sp > 0; ++k) {
            const i32 cur = stack[--sp];
            for (i64 e = ptr[cur]; e < ptr[cur + 1]; ++e) {
                const i32 j = idx[e];
                if (lab[j] >= 0) { lab[i] = lab[j]; found = true; break; }
                stack[sp++] = j;
            }
        }
        if (found) ++outl;
        else { lab[i] = (i32)below((u32)mix64(seed ^ (u64)i), num_labels); ++rnd; }
    }
    counts[0] = outl;
    counts[1] = rnd;
}

// summed weights: one (part P, part Q) key per edge, sorted (stably: equal keys keep node order, then row order,
// the CPU's order), then the sums of equal keys
template <class W>
__global__ void pair_kernel(i64 n, const i64* ptr, const i32* idx, const W* w, const i32* lab, int qbits, u64* key,
                            double* val) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64 P = (u64)lab[i];
    for (i64 e = ptr[i]; e < ptr[i + 1]; ++e) {
        key[e] = (P << qbits) | (u64)lab[idx[e]];
        val[e] = (double)w[e];
    }
}

// one run of equal keys summed in order from 0, as the CPU's acc[Q] += w: below the top level the weights are
// float64 sums themselves and their sum depends on the order
__global__ void run_sum_kernel(i64 runs, const int* off, const int* len, const double* val, double* out) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= runs) return;
    double s = 0.0;
    for (int k = off[t], e = off[t] + len[t]; k < e; ++k) s = __dadd_rn(s, val[k]);
    out[t] = s;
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

__global__ void trans_fill_kernel(i64 n, const i64* ptr, const i32* idx, const double* w, const double* inv,
                                  const i64* tptr, i32* tidx, float* tw) {
    const i64 P = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (P >= n) return;
    i64 o = tptr[P];
    for (i64 e = ptr[P]; e < ptr[P + 1]; ++e) {
        const i32 Q = idx[e];
        if (Q == P) continue;
        i64 lo = ptr[Q], hi = ptr[Q + 1];  // lower_bound of P in row Q
        while (lo < hi) {
            const i64 mid = (lo + hi) >> 1;
            if (idx[mid] < (i32)P) lo = mid + 1;
            else hi = mid;
        }
        const double sqp = (lo < ptr[Q + 1] && idx[lo] == (i32)P) ? w[lo] : 0.0;
        const double d1 = __dmul_rn(inv[P], w[e]);
        const double d2 = __dmul_rn(inv[Q], sqp);
        double v = __dsub_rn(__dadd_rn(d1, d2), __dmul_rn(d1, d2));
        v = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
        tidx[o] = Q;
        tw[o++] = (float)v;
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
        vote_kernel<<<blocks(nc), TPB>>>(nc, cand.p, G.ptr.p, G.idx.p, G.w.p, lab.p, top, res.p, newly.p);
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
        if (m) {
            i64 maxdeg = 0;
            {
                std::vector<i64> hp(n + 1);
                G.ptr.to_host(hp.data(), n + 1);
                for (i64 i = 0; i < n; ++i) maxdeg = std::max(maxdeg, hp[i + 1] - hp[i]);
            }
            Dev<i32> stack((size_t)(101 * maxdeg + 1));
            Dev<i64> counts(2);
            leftovers_kernel<<<1, 1>>>(m, cand.p, G.ptr.p, G.idx.p, lab.p, stack.p, seed,
                                       (u32)std::max<i64>(parts, 1), counts.p);
            i64 hc[2];
            counts.to_host(hc, 2);
            C.outliers = hc[0];
            C.random = hc[1];
        }
    }

    // summed weights S = R^T W R
    const int qbits = nbits(parts);
    {
        const i64 m = top ? G.nnz : L->nnz;
        Dev<u64> key(m), key2(m);
        Dev<double> val(m), val2(m);
        if (top) pair_kernel<<<blocks(n), TPB>>>(n, G.ptr.p, G.idx.p, G.w.p, lab.p, qbits, key.p, val.p);
        else pair_kernel<<<blocks(n), TPB>>>(n, L->ptr.p, L->idx.p, L->w.p, lab.p, qbits, key.p, val.p);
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
        run_sum_kernel<<<blocks(ns), TPB>>>(ns, roff.p, rlen.p, val2.p, val.p);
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
        trans_fill_kernel<<<blocks(parts), TPB>>>(parts, C.S.ptr.p, C.S.idx.p, C.S.w.p, inv.p, C.T.ptr.p, C.T.idx.p,
                                                  C.T.w.p);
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
