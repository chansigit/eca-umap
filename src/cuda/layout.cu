// The Adam layout (layout.cpp's optimize_layout) on a CUDA GPU. Everything stays on the device for the whole
// optimization: the pruned graph, the coordinates (two buffers: an epoch reads one and writes the other), the Adam
// moments, the per-epoch scalars, and for hard negatives the projection order and the adaptive scale. The epochs are
// queued without a single synchronization with the host.
//
// G lanes per node (16 by default), against the coordinates of the epoch's start, as on the CPU: the result does not
// depend on the order in which the nodes run. A node's forces are summed in one fixed order set by its data, G and
// U (below): the same bits from run to run, and on every GPU tried (2080 Ti, V100, L40S, same build).
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.cuh"

namespace eu {

void gpu_layout_dev(const DevCsr& g, float* xy, const LayoutParams& p);

namespace {

// tanh(u) / u as a function of u^2 (kernel.cpp)
constexpr float TANH_C2 = 4.97f * 4.97f;
__device__ __forceinline__ float tanh_over_u(float u2) {
    const float v2 = u2 * u2;
    const float p = (9.999499321e-01f + 1.025096998e-01f * u2) + 6.734043127e-04f * v2;
    const float q = (1.0f + 4.355342686e-01f * u2) + 1.284803357e-02f * v2;
    return __fdividef(p, q);
}

struct Step {          // per epoch, computed on the host once
    float alpha, ibc1, ibc2;
    u32 salt;
    float pc, ps;      // projection direction (hard negatives)
    u64 fr_salt;       // force-ratio sample (hard negatives)
};

struct Args {
    i64 n;                     // all nodes
    i64 r0, rn;                // this GPU's rows r0 .. r0 + rn (all of them on one GPU)
    const i64* ptr;            // their row offsets: ptr[i - r0] .. ptr[i - r0 + 1], minus ebase
    i64 ebase;
    const float2* er;          // per entry: (neighbour's index as bits, w / w_max), one 8-byte load for both
    Step cur;                  // this epoch's, set by the host before each launch: a kernel parameter, not a load
    const double* scale;       // adaptive negative scale (device), null: 1
    float c_neg, a, b, att_k, k0, ig, igg, gi, gcap, b1, b2;
    u32 neg_range;
    i64 heavy_cut;             // rows with more entries go to epoch_heavy_kernel
    int* q;                    // per row: its negatives this epoch, written for the next by the epoch before
};

// G lanes per node (G = 8, 16 or 32: a group within a warp). The lanes first read the row's firing ratios G at a
// time (coalesced) and count the node's negatives; then in round c lane l computes the attraction of the row's edge
// cG + l (if it fires) and the repulsion of the node's negative cG + l (the CPU's numbering), the two positions
// fetched together. Each lane sums its own terms in order; the group's first lane then takes the sum by a fixed
// butterfly.
__device__ __forceinline__ void attraction(float2 p, float2 q, float a, float b, float att_k, float& fx, float& fy) {
    const float dx = p.x - q.x, dy = p.y - q.y;
    const float s = dx * dx + dy * dy;
    const float ss = fmaxf(s, 1e-30f);
    const float sb = __powf(ss, b);
    float g = __fdividef(att_k * sb, ss * (a * sb + 1.0f));
    g = s > 0.0f ? g : 0.0f;
    fx += g * dx;
    fy += g * dy;
}

__device__ __forceinline__ void repulsion(float2 p, float2 o, float a, float b, float K, const Args& A, float& fx,
                                          float& fy) {
    const float dx = p.x - o.x, dy = p.y - o.y;
    const float s = dx * dx + dy * dy;
    const float ss = fmaxf(s, 1e-30f);
    const float sb = __powf(ss, b);
    const float g = __fdividef(K, (ss + 0.001f) * (a * sb + 1.0f));
    const float u2 = g * (g * (ss * A.igg));
    float f = u2 <= TANH_C2 ? A.gi * g * tanh_over_u(u2) : A.gcap * rsqrtf(ss);
    f = s > 0.0f ? f : 0.0f;
    fx += f * dx;
    fy += f * dy;
}

// the Adam step of node i (row li of this GPU) from its summed force
__device__ __forceinline__ void adam_store(const Args& A, const Step& S, i64 li, i64 i, float2 p, float4 m, float fx,
                                           float fy, float4* mv, float2* out) {
    float nx = p.x, ny = p.y;
    if (fx != 0.0f) {
        m.x = A.b1 * m.x + (1.0f - A.b1) * fx;
        m.z = A.b2 * m.z + (1.0f - A.b2) * (fx * fx);
        nx = p.x + S.alpha * (m.x * S.ibc1) / (sqrtf(m.z * S.ibc2) + 1e-4f);
    }
    if (fy != 0.0f) {
        m.y = A.b1 * m.y + (1.0f - A.b1) * fy;
        m.w = A.b2 * m.w + (1.0f - A.b2) * (fy * fy);
        ny = p.y + S.alpha * (m.y * S.ibc1) / (sqrtf(m.w * S.ibc2) + 1e-4f);
    }
    mv[li] = m;
    out[i] = make_float2(nx, ny);
}

//
// U rounds per step: every position the step needs is fetched before the first term is computed, so a lane has up
// to 2U gathers in flight (ncu, V100: half the cycles wait on them). The terms are added round by round; U changes
// how the compiler fuses multiplies and adds, so each U has its own bits (the same on every GPU tried).
#ifndef EU_MINB
#define EU_MINB 1  // blocks per SM the epoch kernel must allow (experiments: -DEU_MINB=6)
#endif
// The epoch kernel's threads per block: the smallest of 64 and 128 with which the SM's block limit still lets every
// thread slot fill (epoch_block, at run time): 64 on most GPUs, 128 where an SM holds at most 16 blocks of 1,536
// threads (sm_86). A block's place on the SM is freed only when its slowest node is done, so smaller blocks keep
// more warps busy: kidney -11 % on the H100 and on an A30, -5 % on a 2080 Ti, -6 % on a 3090 with 128 (64 there:
// +1 %), the same on the L40S (docs/experiments.md, v20). Same bits: a node's sums do not depend on its block.
constexpr int EU_ETPB = 128;  // the most epoch_block chooses (the kernels' launch bound)
inline int epoch_block() {
    int dev = 0, tpsm = 0, bpsm = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&tpsm, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
    CK(cudaDeviceGetAttribute(&bpsm, cudaDevAttrMaxBlocksPerMultiprocessor, dev));
    int b = 64;
    while (b < EU_ETPB && b * bpsm < tpsm) b *= 2;
    return b;
}
template <int G, int U>
__global__ void __launch_bounds__(EU_ETPB, EU_MINB) epoch_warp_kernel(Args A, int ep, const float2* __restrict__ xy,
                                                               float2* __restrict__ out, float4* __restrict__ mv,
                                                               const float2* __restrict__ neg_xy,
                                                               const i32* __restrict__ rank) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & (G - 1);
    // no early return: every lane of the warp takes part in the shuffles below; a group past the end has no edges
    const bool valid = t / G < A.rn;
    const i64 li = valid ? t / G : A.rn - 1, i = A.r0 + li;
    // loads that depend on nothing: issued first, so their latencies overlap (the kernel waits on memory, not on
    // arithmetic: a node's work is a chain of dependent loads)
    const i64 e0 = A.ptr[li] - A.ebase, e1r = valid ? A.ptr[li + 1] - A.ebase : e0;
    const bool mine = e1r - e0 <= A.heavy_cut;  // longer rows: epoch_heavy_kernel
    const i64 e1 = mine ? e1r : e0;
    const float2 p = xy[i];
    const float4 m0 = lane == 0 ? mv[li] : make_float4(0, 0, 0, 0);
    const i32 rk = rank && lane == 0 ? rank[i] : 0;
    const Step S = A.cur;
    const float K = A.scale ? (float)(*A.scale) * A.k0 : A.k0;
    const float nf = (float)ep, nf1 = (float)(ep - 1), rcn = A.c_neg;
    const float a = A.a, b = A.b;
    // 1. the node's negatives this epoch: counted by the epoch before (A.q), in epoch 1 from the firing ratios
    // (one coalesced read of the row). The count needs nothing but the row, so the epoch before takes it on its
    // pass over the row, and the node's first load is no longer a round trip that everything else waits on.
    int Q;
    if (ep > 1) {
        Q = valid && mine ? A.q[li] : 0;
    } else {
        Q = 0;
        for (i64 e = e0 + lane; e < e1; e += G) {
            const float r = __ldg(A.er + e).y;
            const int k = (int)(nf * r);
            if (k > (int)(nf1 * r)) Q += negatives_closed(r, r * rcn, ep, k);
        }
#pragma unroll
        for (int o = G / 2; o; o >>= 1) Q += __shfl_xor_sync(0xffffffffu, Q, o, G);
    }
    const float nf2 = (float)(ep + 1);
    int Qn = 0;  // the next epoch's
    const u32 rs = row_salt(S.salt, i);
    const u32 range = A.neg_range;
    u32 base = 0;
    if (rank) {
        i64 st = (i64)__shfl_sync(0xffffffffu, rk, 0, G) - (i64)(range / 2);
        st = st < 0 ? 0 : (st > A.n - (i64)range ? A.n - (i64)range : st);
        base = (u32)st;
    }
    // 2. round c: lane l takes the row's edge c*G + l (if it fires) and the node's negative c*G + l, both positions
    // read before either is used, so the two gathers are in flight together
    float fx = 0.0f, fy = 0.0f;
    for (int c0 = lane; e0 + c0 < e1 || c0 < Q; c0 += G * U) {
        float2 q[U], o[U];
        bool fire[U], neg[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int c = c0 + u * G;
            const i64 e = e0 + c;
            fire[u] = false;
            q[u] = p;
            if (e < e1) {
                const float2 x = __ldg(A.er + e);
                const int k = (int)(nf * x.y), k2 = (int)(nf2 * x.y);
                fire[u] = k > (int)(nf1 * x.y);
                if (fire[u]) q[u] = xy[__float_as_int(x.x)];
                if (k2 > k) Qn += negatives_closed(x.y, x.y * rcn, ep + 1, k2);
            }
            neg[u] = c < Q;
            o[u] = p;
            if (neg[u]) o[u] = neg_xy[(i32)(base + below(neg_hash(rs, (u32)c), range))];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
        if (fire[u]) attraction(p, q[u], a, b, A.att_k, fx, fy);
        if (neg[u]) repulsion(p, o[u], a, b, K, A, fx, fy);
        }
    }
#pragma unroll
    for (int o = G / 2; o; o >>= 1) {
        fx += __shfl_xor_sync(0xffffffffu, fx, o, G);
        fy += __shfl_xor_sync(0xffffffffu, fy, o, G);
        Qn += __shfl_xor_sync(0xffffffffu, Qn, o, G);
    }
    if (lane || !valid || !mine) return;
    A.q[li] = Qn;
    adam_store(A, S, li, i, p, m0, fx, fy, mv, out);
}

// Rows longer than A.heavy_cut: one block of TPB threads per node (epoch_warp_kernel skips them). Coarse levels of
// the initialization have a few parts with thousands of entries (kidney level 2: up to 11,686); with 16 lanes the
// warp holding one ran hundreds of rounds after the rest of the grid had finished (level 2 took 0.9 ms an epoch for
// 27k parts, level 1 0.34 ms for 110k). Thread t takes entry t, t + TPB, ... and negative t, t + TPB, ...; the
// block sums by a fixed tree in shared memory.
__global__ void __launch_bounds__(TPB) epoch_heavy_kernel(Args A, int ep, const i32* __restrict__ heavy,
                                                          const float2* __restrict__ xy, float2* __restrict__ out,
                                                          float4* __restrict__ mv, const float2* __restrict__ neg_xy,
                                                          const i32* __restrict__ rank) {
    __shared__ float sx[TPB], sy[TPB];
    __shared__ int sq[TPB];
    const int t = threadIdx.x;
    const i64 li = heavy[blockIdx.x], i = A.r0 + li;
    const i64 e0 = A.ptr[li] - A.ebase, e1 = A.ptr[li + 1] - A.ebase;
    const float2 p = xy[i];
    const Step S = A.cur;
    const float K = A.scale ? (float)(*A.scale) * A.k0 : A.k0;
    const float nf = (float)ep, nf1 = (float)(ep - 1), rcn = A.c_neg;
    const float a = A.a, b = A.b;
    int Q;
    if (ep > 1) {
        Q = A.q[li];
    } else {
        int q = 0;
        for (i64 e = e0 + t; e < e1; e += TPB) {
            const float r = __ldg(A.er + e).y;
            const int k = (int)(nf * r);
            if (k > (int)(nf1 * r)) q += negatives_closed(r, r * rcn, ep, k);
        }
        sq[t] = q;
        __syncthreads();
        for (int o = TPB / 2; o; o >>= 1) {
            if (t < o) sq[t] += sq[t + o];
            __syncthreads();
        }
        Q = sq[0];
        __syncthreads();
    }
    const float nf2 = (float)(ep + 1);
    int qn = 0;
    const u32 rs = row_salt(S.salt, i);
    const u32 range = A.neg_range;
    u32 base = 0;
    if (rank) {
        i64 st = (i64)rank[i] - (i64)(range / 2);
        st = st < 0 ? 0 : (st > A.n - (i64)range ? A.n - (i64)range : st);
        base = (u32)st;
    }
    float fx = 0.0f, fy = 0.0f;
    for (i64 c = t; e0 + c < e1 || c < Q; c += TPB) {
        const i64 e = e0 + c;
        float2 qp = p, o = p;
        bool fire = false;
        if (e < e1) {
            const float2 x = __ldg(A.er + e);
            const int k = (int)(nf * x.y), k2 = (int)(nf2 * x.y);
            fire = k > (int)(nf1 * x.y);
            if (fire) qp = xy[__float_as_int(x.x)];
            if (k2 > k) qn += negatives_closed(x.y, x.y * rcn, ep + 1, k2);
        }
        const bool neg = c < Q;
        if (neg) o = neg_xy[(i32)(base + below(neg_hash(rs, (u32)c), range))];
        if (fire) attraction(p, qp, a, b, A.att_k, fx, fy);
        if (neg) repulsion(p, o, a, b, K, A, fx, fy);
    }
    sx[t] = fx;
    sy[t] = fy;
    sq[t] = qn;
    __syncthreads();
    for (int o = TPB / 2; o; o >>= 1) {
        if (t < o) {
            sx[t] += sx[t + o];
            sy[t] += sy[t + o];
            sq[t] += sq[t + o];
        }
        __syncthreads();
    }
    if (t == 0) {
        A.q[li] = sq[0];
        adam_store(A, S, li, i, p, mv[li], sx[0], sy[0], mv, out);
    }
}

__global__ void heavy_flag_kernel(i64 n, const i64* ptr, i64 cut, int* flag) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) flag[i] = ptr[i + 1] - ptr[i] > cut;
}
__global__ void heavy_list_kernel(i64 n, const int* flag, const int* pos, i32* heavy) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && flag[i]) heavy[pos[i]] = (i32)i;
}

// ---------------------------------------------------------------- hard negatives: the projection order
// The keys' minimum and maximum come out of key_kernel: a float as an unsigned int that sorts like it, mm[0] =
// ~min and mm[1] = max (both maxima, so both start at 0), one atomicMax a block. min and max do not depend on the
// order the blocks arrive in: the same bits as the two cub reductions they replace, with four launches fewer an epoch.
__device__ __forceinline__ u32 ord_of(float f) {
    const u32 u = __float_as_uint(f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}
__device__ __forceinline__ float of_ord(u32 u) { return __uint_as_float(u & 0x80000000u ? u & 0x7fffffffu : ~u); }
__global__ void __launch_bounds__(TPB) key_kernel(i64 n, const float2* xy, const Step* steps, int ep, float* key,
                                                  u32* mm) {
    __shared__ u32 slo[TPB / 32], shi[TPB / 32];
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    u32 lo = 0, hi = 0;
    if (i < n) {
        const Step S = steps[ep];
        const float k = xy[i].x * S.pc + xy[i].y * S.ps;
        key[i] = k;
        hi = ord_of(k);
        lo = ~hi;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        lo = max(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    if ((threadIdx.x & 31) == 0) {
        slo[threadIdx.x >> 5] = lo;
        shi[threadIdx.x >> 5] = hi;
    }
    __syncthreads();
    if (threadIdx.x) return;
    for (int w = 1; w < TPB / 32; ++w) {
        lo = max(lo, slo[w]);
        hi = max(hi, shi[w]);
    }
    atomicMax(mm, lo);
    atomicMax(mm + 1, hi);
}
__device__ __forceinline__ u32 bucket_of(float k, float lo, float scale, i64 B) {
    i64 b = (i64)((k - lo) * scale);
    return (u32)(b < 0 ? 0 : (b >= B ? B - 1 : b));
}
__device__ __forceinline__ float bucket_scale(float lo, float hi, i64 B) {
    return hi > lo ? (float)B / (hi - lo) : 0.0f;
}

// The order: by bucket, ties by node index (a stable sort of the buckets), as two passes of 7 bits each (B <= 2^14),
// low digit first. whist_kernel counts both digits over all nodes; each pass then ranks its tile's nodes by the
// digit, in node order within the tile, and finds the earlier tiles' counts by a decoupled look-back: integer
// counts, so the order is the same whatever order the tiles run in. The second pass writes the sorted coordinates
// and every node's rank itself (no scatter kernel; the order array only on the epochs that sample the force ratio).
// Look-back words carry the epoch and the pass in their upper half: within one layout they are never cleared.
using u16 = std::uint16_t;
constexpr int WIPT = 16, WTILE = TPB * WIPT, WD = 128;
__global__ void __launch_bounds__(TPB) whist_kernel(i64 n, i64 B, const float* key, const u32* mm, u32* hist,
                                                    int par, unsigned long long* ctr) {
    __shared__ u32 h[2 * WD];
    for (int t = threadIdx.x; t < 2 * WD; t += TPB) h[t] = 0;
    if (blockIdx.x == 0) {  // the other epoch's counts start from 0; this epoch's passes take tiles from 0
        for (int t = threadIdx.x; t < 2 * WD; t += TPB) hist[(par ^ 1) * 2 * WD + t] = 0;
        if (threadIdx.x == 0) ctr[0] = ctr[1] = 0;
    }
    __syncthreads();
    const float lo = of_ord(~mm[0]), hi = of_ord(mm[1]), scale = bucket_scale(lo, hi, B);
    for (i64 i = (i64)blockIdx.x * TPB + threadIdx.x; i < n; i += (i64)gridDim.x * TPB) {
        const u32 b = bucket_of(key[i], lo, scale, B);
        atomicAdd(&h[b & (WD - 1)], 1u);
        atomicAdd(&h[WD + (b >> 7)], 1u);
    }
    __syncthreads();
    for (int t = threadIdx.x; t < 2 * WD; t += TPB)
        if (h[t]) atomicAdd(&hist[par * 2 * WD + t], h[t]);
}
// exclusive scan of one value per thread over threads 0..127 (all TPB threads call it)
__device__ __forceinline__ u32 scan128(u32 v, u32* tmp4) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    u32 x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const u32 y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (w < 4 && lane == 31) tmp4[w] = x;
    __syncthreads();
    u32 off = 0;
    for (int q = 0; q < w && q < 4; ++q) off += tmp4[q];
    __syncthreads();
    return off + x - v;
}
template <bool LAST>
__global__ void __launch_bounds__(TPB) wpass_kernel(i64 n, i64 B, int ep, const float* key, const u32* mm,
                                                    const u16* in_b, const i32* in_v, const u32* hist, int par,
                                                    unsigned long long* ctr, u64* status, i64 tiles, u16* out_b,
                                                    i32* out_v, const float2* xy, i32* rank, float2* sorted,
                                                    i32* order, u32* mm_reset) {
    constexpr int NW = TPB / 32;
    constexpr int shift = LAST ? 7 : 0;
    __shared__ u32 wcnt[NW][WD];
    __shared__ u32 s_adj[WD], s_toff[WD], tmp4[4];
    __shared__ u16 sb[WTILE];
    __shared__ i32 sv[WTILE];
    __shared__ i64 s_tile;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) s_tile = (i64)atomicAdd(ctr + (LAST ? 1 : 0), 1ULL);
    for (int t = tid; t < NW * WD; t += TPB) (&wcnt[0][0])[t] = 0;
    __syncthreads();
    const i64 tile = s_tile, base = tile * WTILE;
    if (LAST && tile == 0 && tid == 0) mm_reset[0] = mm_reset[1] = 0;  // read by the first pass; key_kernel's next
    float lo = 0.0f, scale = 0.0f;
    if (!LAST) {
        lo = of_ord(~mm[0]);
        scale = bucket_scale(lo, of_ord(mm[1]), B);
    }
    // each warp ranks its 32 * WIPT consecutive nodes, 32 at a time, by digit; peers found by 7 ballots
    const i64 cb = base + (i64)w * 32 * WIPT;
    const u32 lt = (1u << lane) - 1u;
    u32 dg[WIPT], rk[WIPT];
    u16 bk[WIPT];
    i32 vv[WIPT];
#pragma unroll
    for (int j = 0; j < WIPT; ++j) {
        const i64 i = cb + j * 32 + lane;
        const bool ok = i < n;
        u32 b = 0;
        i32 v = 0;
        if (ok) {
            if (LAST) {
                b = in_b[i];
                v = in_v[i];
            } else {
                b = bucket_of(key[i], lo, scale, B);
                v = (i32)i;
            }
        }
        const u32 d = (b >> shift) & (WD - 1);
        u32 peers = __ballot_sync(0xffffffffu, ok);
#pragma unroll
        for (int bit = 0; bit < 7; ++bit) {
            const u32 m = __ballot_sync(0xffffffffu, (d >> bit) & 1u);
            peers &= (d >> bit) & 1u ? m : ~m;
        }
        const u32 r = ok ? wcnt[w][d] : 0u;
        __syncwarp();
        if (ok && !(peers & lt)) wcnt[w][d] = r + __popc(peers);
        __syncwarp();
        dg[j] = d;
        rk[j] = r + __popc(peers & lt);
        bk[j] = (u16)b;
        vv[j] = v;
    }
    __syncthreads();
    u32 tot = 0;
    if (tid < WD)
        for (int q = 0; q < NW; ++q) {
            const u32 c = wcnt[q][tid];
            wcnt[q][tid] = tot;
            tot += c;
        }
    const u32 toff = scan128(tid < WD ? tot : 0u, tmp4);
    const u32 gstart = scan128(tid < WD ? hist[par * 2 * WD + (LAST ? WD : 0) + tid] : 0u, tmp4);
    if (tid < WD) {
        // look-back: tag = epoch, pass, flag (1: this tile's count, 2: count of this tile and all before it)
        const u32 tag = (u32)ep * 8u + (LAST ? 4u : 0u);
        // a word holds its flag and its count together, so relaxed device-scope atomics suffice (volatile worked the
        // same in practice, but is not an atomic in CUDA's memory model: Codex review 2026-12-05)
        using Word = cuda::atomic_ref<u64, cuda::thread_scope_device>;
        u64* row = status + (LAST ? tiles : 0) * WD + tid;
        Word st(row[tile * WD]);
        u32 excl = 0;
        if (tile) {
            st.store(((u64)(tag + 1) << 32) | tot, cuda::memory_order_relaxed);
            for (i64 t = tile - 1;; --t) {
                Word q(row[t * WD]);
                u64 s;
                do s = q.load(cuda::memory_order_relaxed);
                while ((u32)(s >> 32) != tag + 1 && (u32)(s >> 32) != tag + 2);
                excl += (u32)s;
                if ((u32)(s >> 32) == tag + 2) break;
            }
        }
        st.store(((u64)(tag + 2) << 32) | (excl + tot), cuda::memory_order_relaxed);
        s_toff[tid] = toff;
        s_adj[tid] = gstart + excl - toff;  // modulo 2^32: plus a tile position it is the node's position (< n)
    }
    __syncthreads();
    // through shared memory in the tile's sorted order, so that a digit's nodes go out to consecutive addresses
#pragma unroll
    for (int j = 0; j < WIPT; ++j)
        if (cb + j * 32 + lane < n) {
            const u32 lp = s_toff[dg[j]] + wcnt[w][dg[j]] + rk[j];
            sb[lp] = bk[j];
            sv[lp] = vv[j];
        }
    __syncthreads();
    const int tn = (int)min((i64)WTILE, n - base);
    for (int s = tid; s < tn; s += TPB) {
        const u32 b = sb[s];
        const i32 v = sv[s];
        const i64 pos = (i64)(s_adj[(b >> shift) & (WD - 1)] + (u32)s);
        if (LAST) {
            rank[v] = (i32)pos;
            sorted[pos] = xy[v];
            if (order) order[pos] = v;
        } else {
            out_b[pos] = (u16)b;
            out_v[pos] = v;
        }
    }
}

// umap-learn's _sample_negative_force_ratio (layout.cpp's force_ratio): 128 sources, then the scale's update.
// state[0]: scale, state[1]: ratio anchor (-1 until the first sample), state[2]: prior.
__device__ void fr_force(const float2* xy, i32 src, i32 cand, double a, double b, double gamma, double f[2]) {
    const double d0 = (double)(xy[src].x - xy[cand].x), d1 = (double)(xy[src].y - xy[cand].y);
    const double d2 = (double)((float)d0 * (float)d0 + (float)d1 * (float)d1);
    const double coef = 2.0 * gamma * b / ((0.001 + d2) * (a * pow(d2, b) + 1.0));
    const double gn = coef * sqrt(d2);
    const double clip = gn > 0.0 ? gamma * tanh(gn / gamma) / gn : 1.0;
    f[0] += coef * d0 * clip;
    f[1] += coef * d1 * clip;
}
__device__ i64 fr_pick(u64 h, i64 range) { return (i64)__umul64hi(h, (u64)range); }

// The 128 sources each in a block of one thread (fr_sample_kernel; their float64 powers ran 0.33 ms an epoch on one
// 2080 Ti SM as one block), then the quantiles and the update in one block (fr_update_kernel). Each source's sums
// are the code they were, so the scale is the same to the bit.
__global__ void fr_sample_kernel(i64 n, i64 R, const float2* xy, const i32* order, const Step* steps, int ep,
                                 double a, double b, double gamma, double* lr, int* ok) {
    const int s = blockIdx.x;
    const i64 S = n < 128 ? n : 128;
    ok[s] = 0;
    if (s >= S) return;
    const u64 salt = steps[ep].fr_salt;
    const u64 h = mix64(salt + 0x9e3779b97f4a7c15ULL * (u64)(s + 1));
    const i64 sr = fr_pick(h, n);
    const i32 src = order[sr];
    i64 start = sr - R / 2;
    start = start < 0 ? 0 : (start > n - R ? n - R : start);
    double g[2] = {0, 0}, l[2] = {0, 0};
    for (int t = 0; t < 5; ++t) {
        fr_force(xy, src, order[fr_pick(mix64(h ^ (0x51ed27ULL * (u64)(t + 1))), n)], a, b, gamma, g);
        fr_force(xy, src, order[start + fr_pick(mix64(h ^ (0xa24baedULL * (u64)(t + 1))), R)], a, b, gamma, l);
    }
    const double gn = hypot(g[0], g[1]), ln = hypot(l[0], l[1]);
    if (gn > 0.0 && ln > 0.0) {
        lr[s] = log(gn) - log(ln);
        ok[s] = 1;
    }
}

__global__ void fr_update_kernel(const double* lr, const int* ok, double* state) {
    __shared__ double v[128];
    __shared__ int okk[128];
    __shared__ int m;
    const int s = threadIdx.x;
    okk[s] = ok[s];
    __syncthreads();
    // the sample's values in increasing order, ties by source (the insertion sort's order)
    if (okk[s]) {
        const double y = lr[s];
        int r = 0;
        for (int t = 0; t < 128; ++t)
            if (okk[t] && t != s) {
                const double z = lr[t];
                r += z < y || (z == y && t < s);
            }
        v[r] = y;
    }
    if (s == 0) {
        int c = 0;
        for (int t = 0; t < 128; ++t) c += okk[t];
        m = c;
    }
    __syncthreads();
    if (s != 0) return;
    double fr = 1.0;
    if (m) {
        auto quantile = [&](double q) {
            const double pos = q * (double)(m - 1);
            const int lo = (int)floor(pos);
            const double x0 = v[lo], x1 = lo + 1 < m ? v[lo + 1] : x0;
            const double t = pos - (double)lo, d = x1 - x0;
            return t >= 0.5 ? x1 - d * (1.0 - t) : x0 + d * t;
        };
        const double lo = quantile(0.1), hi = quantile(0.9);
        double mean = 0.0;
        for (int t = 0; t < m; ++t) mean += fmin(fmax(v[t], lo), hi);
        fr = exp(mean / (double)m);
    }
    double& scale = state[0];
    double& anchor = state[1];
    const double prior = state[2];
    if (anchor < 0.0) {
        anchor = scale / fr;
    } else {
        const double raw = fmin(fmax(anchor * fr, 0.5 * prior), 2.0 * prior);
        const double lc = fmin(fmax(log(raw / scale), log(0.9)), log(1.1));
        scale *= exp(0.1 * lc);
    }
}

// the row boundaries of D GPUs: rb[d] the first row whose offset reaches d / D of the entries, eb[d] its offset
__global__ void split_kernel(i64 n, const i64* ptr, int D, i64* rb, i64* eb) {
    const int d = threadIdx.x;
    if (d > D) return;
    const i64 target = ptr[n] / D * d + ptr[n] % D * d / D;  // floor(nnz d / D) without overflow
    i64 lo = 0, hi = n;
    while (lo < hi) {
        const i64 mid = (lo + hi) / 2;
        if (ptr[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    rb[d] = d == D ? n : lo;
    eb[d] = ptr[rb[d]];
}

// layouts of at least this many nodes are split over the call's GPUs (ECA_UMAP_CUDA_MULTI_MIN: tests)
inline i64 multi_min() {
    const char* e = std::getenv("ECA_UMAP_CUDA_MULTI_MIN");
    return e ? std::atoll(e) : (i64)1 << 20;
}

// Some pair of the call's GPUs without peer access (GeForce cards, PCIe across CPU sockets: 4 x L40S on sh04-01n12):
// each GPU's new rows go to pinned host memory and the others copy them from there, instead of cudaMemcpyPeerAsync,
// which the driver stages slowly (2 L40S slower than 1, 2026-12-07). ECA_UMAP_CUDA_STAGE=1 / 0 forces it / peer copies.
inline bool stage_rows(const std::vector<int>& devs) {
    if (const char* e = std::getenv("ECA_UMAP_CUDA_STAGE")) return std::atoi(e) != 0;
    for (int a : devs)
        for (int b : devs) {
            int ok = 0;
            if (a != b && (cudaDeviceCanAccessPeer(&ok, a, b) != cudaSuccess || !ok)) {
                cudaGetLastError();
                return true;
            }
        }
    return false;
}

// ECA_UMAP_CUDA_PHASES=1 (experiments): every tenth epoch timed by events on each GPU, the mean pull, window sort,
// move and send printed at the end
inline bool time_phases() {
    const char* e = std::getenv("ECA_UMAP_CUDA_PHASES");
    return e && std::atoi(e) != 0;
}

struct PinnedRows {  // two n-row buffers (by epoch parity) in pinned host memory, every GPU's
    float2* p = nullptr;
    ~PinnedRows() {
        if (p) cudaFreeHost(p);
    }
};

// one GPU's share of a layout (gpu_layout_dev)
struct Part {
    int dev = 0;
    i64 r0 = 0, rn = 0, ebase = 0;
    const i64* ptr = nullptr;
    const float2* er = nullptr;
    Dev<i64> own_ptr;
    Dev<float2> own_er;
    Dev<Step> steps;
    Dev<float2> xy, out;
    float2 *cur = nullptr, *nxt = nullptr;
    Dev<float4> mv;
    Dev<int> q;
    Dev<double> state;
    Dev<float> key;
    Dev<u32> mm, hist;
    Dev<unsigned long long> ctr;
    Dev<u64> status;
    Dev<u16> b1;
    Dev<i32> v1, porder, rank;
    Dev<float2> sorted;
    Dev<double> lr;
    Dev<int> ok;
    Dev<i32> heavy;
    int n_heavy = 0, etpb = 64;
    cudaStream_t s = nullptr;                   // several GPUs: the epochs' stream (non-blocking), else stream 0
    cudaEvent_t done[2] = {nullptr, nullptr};  // this GPU's rows sent, by epoch parity
    std::vector<cudaEvent_t> tev;               // ECA_UMAP_CUDA_PHASES: five per timed epoch
    Part() = default;
    Part(const Part&) = delete;
    ~Part() {
        for (cudaEvent_t e : done)
            if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : tev) cudaEventDestroy(e);
        if (s) cudaStreamDestroy(s);
    }
};
// every GPU of a layout idle before its buffers are freed (copies into one GPU's buffers run on another's stream)
struct SyncAll {
    const std::vector<int>* devs;
    ~SyncAll() {
        if (devs->size() < 2) return;
        for (int d : *devs) {
            cudaSetDevice(d);
            cudaDeviceSynchronize();
        }
        cudaSetDevice((*devs)[0]);
    }
};

constexpr i64 SMALL = 1024;

}  // namespace

int gpu_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return count;
}

bool gpu_available(std::string* info) {
    int count = 0;
    const cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count == 0) {
        if (info) *info = e != cudaSuccess ? cudaGetErrorString(e) : "no CUDA device";
        cudaGetLastError();
        return false;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    const std::string name = std::string(prop.name) + " (sm_" + std::to_string(prop.major) + std::to_string(prop.minor) + ")";
    const cudaError_t k = kernels_here();
    if (info) *info = k == cudaSuccess ? name : name + ": " + cudaGetErrorString(k);
    return k == cudaSuccess;
}

__global__ void ratio_kernel(i64 m, const i32* idx, const float* w, const float* wmax, float2* er) {
    const i64 e = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < m) er[e] = make_float2(__int_as_float(idx[e]), __fdiv_rn(w[e], *wmax));  // as the CPU's w / w_max
}

void gpu_optimize_layout(const Csr& g, float* xy, const LayoutParams& p) {
    if (g.n == 0 || g.nnz() == 0 || p.n_epochs < 2) return;
    gpu_layout_dev(upload(g), xy, p);
}

// The optimization of xy (host, n x 2, in place) on graph g already on the device.
//
// On several GPUs (call_devices, layouts of at least MULTI_MIN nodes): each GPU takes a range of rows with about
// the same number of entries (their entries, Adam moments and negative counts go to it) and holds all the
// coordinates. An epoch: every GPU sorts the hard negatives' order and samples the force ratio for itself (the same
// inputs, the same integer counts and the same code: the same order and scale on each), computes its rows, and
// sends their new coordinates to every other GPU (cudaMemcpyPeerAsync); the next epoch on a GPU waits for the
// others' copies (an event each). A node's sums never cross GPUs, so the result is the one GPU's to the bit.
void gpu_layout_dev(const DevCsr& g, float* xy, const LayoutParams& p) {
    const i64 n = g.n, nnz = g.nnz;
    const int E = p.n_epochs;
    if (n == 0 || nnz == 0 || E < 2) return;  // epoch 0 never fires an edge
    const bool vb = verbose();
    Clock t0 = clock_now();
    int dev0 = 0;
    CK(cudaGetDevice(&dev0));
    std::vector<int> devs{dev0};  // the current one first
    if (call_devices.size() > 1 && n >= multi_min())
        for (int d : call_devices)
            if (d != dev0) devs.push_back(d);
    const int D = (int)devs.size();
    Dev<float2> d_er(nnz);
    Dev<float> d_wmax(1);
    {
        size_t tb = 0;
        CK(cub::DeviceReduce::Max(nullptr, tb, g.w.p, d_wmax.p, nnz));
        Dev<char> tmp(tb);
        CK(cub::DeviceReduce::Max(tmp.p, tb, g.w.p, d_wmax.p, nnz));
    }
    ratio_kernel<<<blocks(nnz), TPB>>>(nnz, g.idx.p, g.w.p, d_wmax.p, d_er.p);
    // ECA_UMAP_CUDA_LANES = 8, 16 or 32 lanes per node, ECA_UMAP_CUDA_UNROLL = 1 or 2 rounds per step (experiments;
    // 16 and 2 were the fastest or within 3 % of it on a 2080 Ti, a V100 and an L40S, 2026-12-04)
    const char* lv = std::getenv("ECA_UMAP_CUDA_LANES");
    const int G = lv ? std::atoi(lv) : 16;
    const char* uv = std::getenv("ECA_UMAP_CUDA_UNROLL");
    const int U = uv ? std::atoi(uv) : 2;
    const bool small = n <= SMALL;
    const i64 R = p.nsel;
    const bool window = !small && R < n;
    const i64 Reff = std::min<i64>(n, std::max<i64>(200, R));
    const double scale0 = std::pow((double)std::min(R, n) / (double)n, 0.75);
    const auto alpha = alpha_schedule(E, p.alpha0, p.good_init);
    const float b1 = 0.9f, b2 = 0.99f;
    std::vector<Step> steps(E);
    for (int ep = 1; ep < E; ++ep) {
        const u64 es = mix64(p.seed + 0x9e3779b97f4a7c15ULL * (u64)ep);
        const double theta = 2.0 * M_PI * unit01(es);
        Step& S = steps[ep];
        S.alpha = (float)alpha[ep];
        S.ibc1 = (float)(1.0 / (1.0 - std::pow((double)b1, ep + 1)));
        S.ibc2 = (float)(1.0 / (1.0 - std::pow((double)b2, ep + 1)));
        S.salt = (u32)(es >> 32);
        S.pc = (float)std::cos(theta);
        S.ps = (float)std::sin(theta);
        S.fr_salt = mix64(es ^ 0xada9ULL);
    }
    // the rows of each GPU: boundaries at equal shares of the entries
    std::vector<i64> rb(D + 1), eb(D + 1);
    bool staged = false;
    if (D == 1) {
        rb = {0, n};
        eb = {0, nnz};
    } else {
        enable_peers(devs);
        staged = stage_rows(devs);
        Dev<i64> d_rb(D + 1), d_eb(D + 1);
        split_kernel<<<1, 64>>>(n, g.ptr.p, D, d_rb.p, d_eb.p);
        d_rb.to_host(rb.data(), D + 1);
        d_eb.to_host(eb.data(), D + 1);
    }
    const i64 B = std::min<i64>(16384, std::max<i64>(16, n / 8));
    static_assert(WD * WD >= 16384, "two 7-bit digits hold every bucket");
    const i64 tiles = window ? (n + WTILE - 1) / WTILE : 0;
    const unsigned hist_blocks = std::min(blocks(n), 256u);
    // rows above HEAVY entries get a block each (none in a kNN graph's top level, a few in coarse levels)
    constexpr i64 HEAVY = 256;
    std::vector<Part> parts(D);
    PinnedRows host;
    if (staged) CK(cudaHostAlloc((void**)&host.p, 2 * n * sizeof(float2), cudaHostAllocPortable));
    float2* hrows[2] = {host.p, host.p ? host.p + n : nullptr};
    const bool phases = time_phases();
    SyncAll sync_all{&devs};  // destroyed first: no peer copy still in flight when the buffers go
    for (int d = 0; d < D; ++d) {
        Part& P = parts[d];
        P.dev = devs[d];
        CK(cudaSetDevice(P.dev));
        P.r0 = rb[d];
        P.rn = rb[d + 1] - rb[d];
        P.ebase = d ? eb[d] : 0;
        if (d == 0) {  // rows from 0: the graph's own offsets and the whole entry array
            P.ptr = g.ptr.p;
            P.er = d_er.p;
        } else {
            P.own_ptr = Dev<i64>(P.rn + 1);
            P.own_er = Dev<float2>(std::max<i64>(eb[d + 1] - eb[d], 1));
            CK(cudaMemcpyPeer(P.own_ptr.p, P.dev, g.ptr.p + P.r0, dev0, (P.rn + 1) * sizeof(i64)));
            if (eb[d + 1] > eb[d])
                CK(cudaMemcpyPeer(P.own_er.p, P.dev, d_er.p + eb[d], dev0, (eb[d + 1] - eb[d]) * sizeof(float2)));
            P.ptr = P.own_ptr.p;
            P.er = P.own_er.p;
        }
        P.steps = Dev<Step>(steps.data(), E);
        P.xy = Dev<float2>((const float2*)xy, n);
        P.out = Dev<float2>(n);
        P.mv = Dev<float4>(std::max<i64>(P.rn, 1));
        P.q = Dev<int>(std::max<i64>(P.rn, 1));
        CK(cudaMemset(P.mv.p, 0, P.mv.n * sizeof(float4)));
        const double st[3] = {scale0, -1.0, scale0};
        P.state = Dev<double>(st, 3);
        P.key = Dev<float>(window ? n : 0);
        P.mm = Dev<u32>(window ? 2 : 0);
        P.hist = Dev<u32>(window ? 4 * WD : 0);
        P.ctr = Dev<unsigned long long>(window ? 2 : 0);
        P.status = Dev<u64>(2 * tiles * WD);
        P.b1 = Dev<u16>(window ? n : 0);
        P.v1 = Dev<i32>(window ? n : 0);
        P.porder = Dev<i32>(window ? n : 0);
        P.rank = Dev<i32>(window ? n : 0);
        P.sorted = Dev<float2>(window ? n : 0);
        P.lr = Dev<double>(window ? 128 : 0);
        P.ok = Dev<int>(window ? 128 : 0);
        if (window) {  // pool memory comes back as it was left: look-back words of an earlier level could match a tag
            CK(cudaMemsetAsync(P.mm.p, 0, 2 * sizeof(u32)));
            CK(cudaMemsetAsync(P.hist.p, 0, 4 * WD * sizeof(u32)));
            CK(cudaMemsetAsync(P.ctr.p, 0, 2 * sizeof(unsigned long long)));
            CK(cudaMemsetAsync(P.status.p, 0, 2 * tiles * WD * sizeof(u64)));
        }
        if (P.rn) {
            Dev<int> flag(P.rn), pos(P.rn);
            heavy_flag_kernel<<<blocks(P.rn), TPB>>>(P.rn, P.ptr, HEAVY, flag.p);
            size_t tb = 0;
            CK(cub::DeviceScan::ExclusiveSum(nullptr, tb, flag.p, pos.p, P.rn));
            Dev<char> tmp(std::max<size_t>(tb, 1));
            CK(cub::DeviceScan::ExclusiveSum(tmp.p, tb, flag.p, pos.p, P.rn));
            int last[2];
            CK(cudaMemcpy(&last[0], pos.p + P.rn - 1, sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&last[1], flag.p + P.rn - 1, sizeof(int), cudaMemcpyDeviceToHost));
            P.n_heavy = last[0] + last[1];
            P.heavy = Dev<i32>(P.n_heavy);
            if (P.n_heavy) heavy_list_kernel<<<blocks(P.rn), TPB>>>(P.rn, flag.p, pos.p, P.heavy.p);
        }
        P.etpb = epoch_block();
        if (D > 1) {
            for (cudaEvent_t& e : P.done) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            // not the legacy stream: a copy there between two GPUs waits for all earlier work on both and holds up
            // all later work on both, so the GPUs ran one after another (4 x L40S, 2026-12-07); a non-blocking
            // stream does not wait for stream 0, hence the synchronize after the set-up above
            CK(cudaStreamCreateWithFlags(&P.s, cudaStreamNonBlocking));
            CK(cudaDeviceSynchronize());
        }
        if (phases) {
            P.tev.resize(5 * ((E - 1) / 10 + 1));
            for (cudaEvent_t& e : P.tev) CK(cudaEventCreate(&e));
        }
        P.cur = P.xy.p;
        P.nxt = P.out.p;
    }
    CK(cudaSetDevice(dev0));
    cudaEvent_t mark = nullptr;  // Ctrl-C: the host stays at most 100 epochs ahead of the device
    CK(cudaEventCreateWithFlags(&mark, cudaEventDisableTiming));
    struct EventGuard {
        cudaEvent_t e;
        ~EventGuard() { cudaEventDestroy(e); }
    } mark_guard{mark};
    if (vb) report("cuda upload", t0);
    Clock t1 = clock_now();

    Args A;
    A.n = n;
    A.c_neg = (float)(p.nsr / 1.5);
    A.a = (float)p.a;
    A.b = (float)p.b;
    A.att_k = -2.0f * A.a * A.b * (small ? 0.5f : 1.0f);
    A.k0 = (float)(2.0 * p.gamma * p.b);
    A.ig = (float)(1.0 / p.gamma);
    A.igg = A.ig * A.ig;
    A.gcap = (float)std::min(p.gamma, 16.0);
    A.gi = A.gcap * A.ig;
    A.b1 = b1;
    A.b2 = b2;
    A.neg_range = (u32)(window ? Reff : n);
    A.heavy_cut = HEAVY;
    int n_heavy = 0;
    for (const Part& P : parts) n_heavy += P.n_heavy;

    for (int ep = 1; ep < E; ++ep) {
        const bool fr = window && p.adapt && ep >= 10 && ep <= E / 2 && ep % 10 == 0;
        const int par = ep & 1;
        for (int d = 0; d < D; ++d) {
            Part& P = parts[d];
            cudaStream_t s = P.s;
            cudaEvent_t* T = phases && ep % 10 == 5 ? &P.tev[5 * (ep / 10)] : nullptr;
            if (D > 1) {
                CK(cudaSetDevice(P.dev));
                // the other GPUs' rows of the last epoch have arrived (and their last epoch no longer reads the
                // buffer this one's rows go to): the last epoch's events, not this one's, which the GPUs before d
                // have recorded already (waiting on those ran the GPUs one after another)
                if (ep > 1)
                    for (int e = 0; e < D; ++e)
                        if (e != d) CK(cudaStreamWaitEvent(s, parts[e].done[par ^ 1], 0));
            }
            if (T) CK(cudaEventRecord(T[0], s));
            if (staged && ep > 1)  // the other GPUs' rows of the last epoch, from the host
                for (int e = 0; e < D; ++e)
                    if (e != d && parts[e].rn)
                        CK(cudaMemcpyAsync(P.cur + parts[e].r0, hrows[par ^ 1] + parts[e].r0,
                                           parts[e].rn * sizeof(float2), cudaMemcpyHostToDevice, s));
            if (T) CK(cudaEventRecord(T[1], s));
            float2 *cur = P.cur, *nxt = P.nxt;
            if (window) {
                key_kernel<<<blocks(n), TPB, 0, s>>>(n, cur, P.steps.p, ep, P.key.p, P.mm.p);
                whist_kernel<<<hist_blocks, TPB, 0, s>>>(n, B, P.key.p, P.mm.p, P.hist.p, par, P.ctr.p);
                wpass_kernel<false><<<(unsigned)tiles, TPB, 0, s>>>(n, B, ep, P.key.p, P.mm.p, nullptr, nullptr, P.hist.p, par,
                                                              P.ctr.p, P.status.p, tiles, P.b1.p, P.v1.p, nullptr,
                                                              nullptr, nullptr, nullptr, nullptr);
                wpass_kernel<true><<<(unsigned)tiles, TPB, 0, s>>>(n, B, ep, nullptr, nullptr, P.b1.p, P.v1.p, P.hist.p, par,
                                                             P.ctr.p, P.status.p, tiles, nullptr, nullptr, cur, P.rank.p,
                                                             P.sorted.p, fr ? P.porder.p : nullptr, P.mm.p);
                if (fr) {
                    fr_sample_kernel<<<128, 1, 0, s>>>(n, Reff, cur, P.porder.p, P.steps.p, ep, p.a, p.b, p.gamma, P.lr.p,
                                                 P.ok.p);
                    fr_update_kernel<<<1, 128, 0, s>>>(P.lr.p, P.ok.p, P.state.p);
                }
            }
            if (T) CK(cudaEventRecord(T[2], s));
            A.r0 = P.r0;
            A.rn = P.rn;
            A.ptr = P.ptr;
            A.ebase = P.ebase;
            A.er = P.er;
            A.q = P.q.p;
            A.scale = small ? nullptr : P.state.p;
            A.cur = steps[ep];
            const float2* neg = window ? P.sorted.p : cur;
            const i32* rank = window ? P.rank.p : nullptr;
            if (P.rn) {
                const unsigned nb = (unsigned)(((i64)G * P.rn + P.etpb - 1) / P.etpb);
#define EU_K(g, u) if (G == g && U == u) epoch_warp_kernel<g, u><<<nb, P.etpb, 0, s>>>(A, ep, cur, nxt, P.mv.p, neg, rank); else
                EU_K(16, 2) EU_K(16, 1) EU_K(32, 2) EU_K(32, 1) EU_K(8, 2) EU_K(8, 1)
                throw std::invalid_argument("ECA_UMAP_CUDA_LANES / ECA_UMAP_CUDA_UNROLL: no such kernel");
#undef EU_K
                if (P.n_heavy)
                    epoch_heavy_kernel<<<P.n_heavy, TPB, 0, s>>>(A, ep, P.heavy.p, cur, nxt, P.mv.p, neg, rank);
            }
            if (T) CK(cudaEventRecord(T[3], s));
            if (D > 1) {  // this GPU's new rows to every other GPU, or to the host for them
                if (staged) {
                    if (P.rn)
                        CK(cudaMemcpyAsync(hrows[par] + P.r0, nxt + P.r0, P.rn * sizeof(float2),
                                           cudaMemcpyDeviceToHost, s));
                } else {
                    for (int e = 0; e < D; ++e)
                        if (e != d && P.rn)
                            CK(cudaMemcpyPeerAsync(parts[e].nxt + P.r0, parts[e].dev, nxt + P.r0, P.dev,
                                                   P.rn * sizeof(float2), s));
                }
                CK(cudaEventRecord(P.done[par], s));
            }
            if (T) CK(cudaEventRecord(T[4], s));
        }
        for (Part& P : parts) std::swap(P.cur, P.nxt);
        if (ep % 50 == 0) {
            if (D > 1) CK(cudaSetDevice(dev0));
            CK(cudaEventSynchronize(mark));
            CK(cudaEventRecord(mark, parts[0].s));
            poll_interrupt();
        }
    }
    if (D > 1) {
        CK(cudaSetDevice(dev0));
        for (int e = 1; e < D; ++e) {
            CK(cudaStreamWaitEvent(parts[0].s, parts[e].done[(E - 1) & 1], 0));
            if (staged && parts[e].rn)
                CK(cudaMemcpyAsync(parts[0].cur + parts[e].r0, hrows[(E - 1) & 1] + parts[e].r0,
                                   parts[e].rn * sizeof(float2), cudaMemcpyHostToDevice, parts[0].s));
        }
        CK(cudaStreamSynchronize(parts[0].s));
    }
    CK(cudaGetLastError());
    CK(cudaMemcpy(xy, parts[0].cur, n * sizeof(float2), cudaMemcpyDeviceToHost));
    if (vb) {
        std::string what = "cuda epochs (" + std::to_string(G) + " lanes per node, " + std::to_string(U) +
                           " rounds per step, " + std::to_string(n_heavy) + " heavy rows";
        if (D > 1) what += ", " + std::to_string(D) + " GPUs" + (staged ? " through the host" : "");
        report((what + ")").c_str(), t1);
    }
    if (phases) {
        for (const Part& P : parts) {
            CK(cudaSetDevice(P.dev));
            CK(cudaDeviceSynchronize());
            double ms[4] = {0, 0, 0, 0};
            int k = 0;
            for (size_t i = 0; i + 5 <= P.tev.size(); i += 5) {
                if ((i / 5) * 10 + 5 >= (size_t)E) break;  // epoch (i / 5) * 10 + 5 not run
                for (int j = 0; j < 4; ++j) {
                    float t = 0;
                    CK(cudaEventElapsedTime(&t, P.tev[i + j], P.tev[i + j + 1]));
                    ms[j] += t;
                }
                ++k;
            }
            if (k)
                std::fprintf(stderr, "eca-umap: GPU %d: per epoch pull %.3f, window sort %.3f, move %.3f, send %.3f ms"
                             " (%d epochs timed; epochs overall %.3f ms)\n", P.dev, ms[0] / k, ms[1] / k, ms[2] / k,
                             ms[3] / k, k, 1e3 * (clock_now().wall - t1.wall) / (E - 1));
        }
        CK(cudaSetDevice(dev0));
    }
}

}  // namespace eu
