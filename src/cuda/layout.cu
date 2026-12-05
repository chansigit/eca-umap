// The Adam layout (layout.cpp's optimize_layout) on a CUDA GPU. Everything stays on the device for the whole
// optimization: the pruned graph, the coordinates (two buffers: an epoch reads one and writes the other), the Adam
// moments, the per-epoch scalars, and for hard negatives the projection order and the adaptive scale. The epochs are
// queued without a single synchronization with the host.
//
// One thread per node, against the coordinates of the epoch's start, as on the CPU: the result does not depend on
// the launch configuration or on the order in which the nodes run. A node's forces are summed in one fixed order
// (its firing edges in row order, then its negatives), so every GPU with the same build gives the same layout.
// Nodes run in decreasing order of degree, so the threads of a warp have about the same amount of work.
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <numeric>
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
    i64 n;
    const i64* ptr;
    const i32* idx;
    const float* r;
    const i32* order;          // nodes by decreasing degree
    const Step* steps;
    const double* scale;       // adaptive negative scale (device), null: 1
    float c_neg, a, b, att_k, k0, ig, igg, gi, gcap, b1, b2;
    u32 neg_range;
};

__global__ void epoch_kernel(Args A, int ep, const float2* __restrict__ xy, float2* __restrict__ out,
                             float4* __restrict__ mv, const float2* __restrict__ neg_xy, const i32* __restrict__ rank) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= A.n) return;
    const i32 i = A.order[t];
    const Step S = A.steps[ep];
    const float K = A.scale ? (float)(*A.scale) * A.k0 : A.k0;
    const float nf = (float)ep, nf1 = (float)(ep - 1), rcn = A.c_neg;
    const float a = A.a, b = A.b;
    const float2 p = xy[i];
    float fx = 0.0f, fy = 0.0f;
    int Q = 0;
    for (i64 e = A.ptr[i], end = A.ptr[i + 1]; e < end; ++e) {
        const float r = __ldg(A.r + e);
        const int k = (int)(nf * r);
        if (k <= (int)(nf1 * r)) continue;
        Q += negatives_closed(r, r * rcn, ep, k);
        const float2 q = xy[__ldg(A.idx + e)];
        const float dx = p.x - q.x, dy = p.y - q.y;
        const float s = dx * dx + dy * dy;
        const float ss = fmaxf(s, 1e-30f);
        const float sb = __powf(ss, b);
        float g = __fdividef(A.att_k * sb, ss * (a * sb + 1.0f));
        g = s > 0.0f ? g : 0.0f;
        fx += g * dx;
        fy += g * dy;
    }
    if (Q) {
        const u32 rs = row_salt(S.salt, i);
        const u32 range = A.neg_range;
        u32 base = 0;
        if (rank) {
            i64 st = (i64)rank[i] - (i64)(range / 2);
            st = st < 0 ? 0 : (st > A.n - (i64)range ? A.n - (i64)range : st);
            base = (u32)st;
        }
        for (int q = 0; q < Q; ++q) {
            const i32 k = (i32)(base + below(neg_hash(rs, (u32)q), range));
            const float2 o = neg_xy[k];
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
    }
    float4 m = mv[i];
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
    mv[i] = m;
    out[i] = make_float2(nx, ny);
}

// G lanes per node (G = 4, 8, 16 or 32: a group within a warp). The lanes first read the row's firing ratios G at a
// time (coalesced) and count the node's negatives; then in round c lane l computes the attraction of the row's edge
// cG + l (if it fires) and the repulsion of the node's negative cG + l (the CPU's numbering), the two positions
// fetched together. Each lane sums its own terms in order; the group's first lane then takes the sum by a fixed
// butterfly. The order of every addition is fixed by the node's data and G alone, the same on every NVIDIA GPU.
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

template <int G>
__global__ void epoch_warp_kernel(Args A, int ep, const float2* __restrict__ xy, float2* __restrict__ out,
                                  float4* __restrict__ mv, const float2* __restrict__ neg_xy,
                                  const i32* __restrict__ rank) {
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & (G - 1);
    // no early return: every lane of the warp takes part in the shuffles below; a group past the end has no edges
    const bool valid = t / G < A.n;
    const i64 i = valid ? t / G : A.n - 1;
    // loads that depend on nothing: issued first, so their latencies overlap (the kernel waits on memory, not on
    // arithmetic: a node's work is a chain of dependent loads)
    const i64 e0 = A.ptr[i], e1 = valid ? A.ptr[i + 1] : e0;
    const float2 p = xy[i];
    const float4 m0 = lane == 0 ? mv[i] : make_float4(0, 0, 0, 0);
    const i32 rk = rank && lane == 0 ? rank[i] : 0;
    const Step S = A.steps[ep];
    const float K = A.scale ? (float)(*A.scale) * A.k0 : A.k0;
    const float nf = (float)ep, nf1 = (float)(ep - 1), rcn = A.c_neg;
    const float a = A.a, b = A.b;
    // 1. the node's negatives this epoch: from the firing ratios alone (one coalesced read of the row)
    int Q = 0;
    for (i64 e = e0 + lane; e < e1; e += G) {
        const float r = __ldg(A.r + e);
        const int k = (int)(nf * r);
        if (k > (int)(nf1 * r)) Q += negatives_closed(r, r * rcn, ep, k);
    }
#pragma unroll
    for (int o = G / 2; o; o >>= 1) Q += __shfl_xor_sync(0xffffffffu, Q, o, G);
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
    for (int c = lane; e0 + c < e1 || c < Q; c += G) {
        const i64 e = e0 + c;
        bool fire = false;
        float2 q = p;
        if (e < e1) {
            const float r = __ldg(A.r + e);
            fire = (int)(nf * r) > (int)(nf1 * r);
            if (fire) q = xy[__ldg(A.idx + e)];
        }
        const bool neg = c < Q;
        float2 o = p;
        if (neg) o = neg_xy[(i32)(base + below(neg_hash(rs, (u32)c), range))];
        if (fire) attraction(p, q, a, b, A.att_k, fx, fy);
        if (neg) {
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
    }
#pragma unroll
    for (int o = G / 2; o; o >>= 1) {
        fx += __shfl_xor_sync(0xffffffffu, fx, o, G);
        fy += __shfl_xor_sync(0xffffffffu, fy, o, G);
    }
    if (lane || !valid) return;
    float4 m = m0;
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
    mv[i] = m;
    out[i] = make_float2(nx, ny);
}

// G lanes per node, its terms packed into the lanes (ncu on a V100, 2026-12-04: epoch_warp_kernel issues each
// round's attraction and repulsion one after the other, each on only the lanes that have one, 15 of 32 lanes active
// on average). One loop over the row, G entries per round: the round's firing edges go to its first lanes (row
// order, through a slot in shared memory), the next negatives to the lanes left; the negatives of the row's rounds
// so far are counted as they come, and those still due after the row are taken G at a time. Every lane computes one
// term per round with the same instructions for both kinds (one power, one division; the repulsion's clip by
// selection), so a round costs one term's instructions, not two. Each term is computed as in epoch_warp_kernel;
// the sums run in a fixed order set by the node's data and G.
template <int G>
__global__ void __launch_bounds__(TPB) epoch_pack_kernel(Args A, int ep, const float2* __restrict__ xy,
                                                         float2* __restrict__ out, float4* __restrict__ mv,
                                                         const float2* __restrict__ neg_xy,
                                                         const i32* __restrict__ rank) {
    __shared__ i32 slot[TPB];
    const i64 t = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & (G - 1);
    const int gb = threadIdx.x - lane;                            // the group's first thread in the block
    const int wb = (threadIdx.x & 31) - lane;                     // its first lane in the warp
    const unsigned gmask = G == 32 ? 0xffffffffu : ((1u << G) - 1u) << wb;
    const bool valid = t / G < A.n;
    const i64 i = valid ? t / G : A.n - 1;
    const i64 e0 = A.ptr[i], e1 = valid ? A.ptr[i + 1] : e0;
    const float2 p = xy[i];
    const float4 m0 = lane == 0 ? mv[i] : make_float4(0, 0, 0, 0);
    const i32 rk = rank && lane == 0 ? rank[i] : 0;
    const Step S = A.steps[ep];
    const float K = A.scale ? (float)(*A.scale) * A.k0 : A.k0;
    const float nf = (float)ep, nf1 = (float)(ep - 1), rcn = A.c_neg;
    const float a = A.a, b = A.b;
    const u32 rs = row_salt(S.salt, i);
    const u32 range = A.neg_range;
    u32 base = 0;
    if (rank) {
        i64 st = (i64)__shfl_sync(0xffffffffu, rk, 0, G) - (i64)(range / 2);
        st = st < 0 ? 0 : (st > A.n - (i64)range ? A.n - (i64)range : st);
        base = (u32)st;
    }
    float fx = 0.0f, fy = 0.0f;
    // one term: the attraction of q, or (neg) the repulsion of q; q == p (an idle lane) adds nothing
    auto term = [&](float2 q, bool neg) {
        const float dx = p.x - q.x, dy = p.y - q.y;
        const float s = dx * dx + dy * dy;
        const float ss = fmaxf(s, 1e-30f);
        const float sb = __powf(ss, b);
        const float den = a * sb + 1.0f;
        const float g = __fdividef(neg ? K : A.att_k * sb, (neg ? ss + 0.001f : ss) * den);
        const float u2 = g * (g * (ss * A.igg));
        const float rep = u2 <= TANH_C2 ? A.gi * g * tanh_over_u(u2) : A.gcap * rsqrtf(ss);
        float f = neg ? rep : g;
        f = s > 0.0f ? f : 0.0f;
        fx += f * dx;
        fy += f * dy;
    };
    u32 Q = 0, qn = 0;  // negatives due so far, negatives handed out so far (the same on the group's lanes)
    for (i64 c0 = e0; c0 < e1; c0 += G) {
        const i64 e = c0 + lane;
        bool fire = false;
        int nq = 0;
        if (e < e1) {
            const float r = __ldg(A.r + e);
            const int k = (int)(nf * r);
            fire = k > (int)(nf1 * r);
            if (fire) nq = negatives_closed(r, r * rcn, ep, k);
        }
        const unsigned m = (__ballot_sync(gmask, fire) >> wb) & (G == 32 ? 0xffffffffu : (1u << G) - 1u);
        if (fire) slot[gb + __popc(m & ((1u << lane) - 1u))] = __ldg(A.idx + e);
#pragma unroll
        for (int o = G / 2; o; o >>= 1) nq += __shfl_xor_sync(gmask, nq, o, G);
        Q += (u32)nq;
        __syncwarp(gmask);
        const int f = __popc(m);
        const u32 qi = qn + (u32)(lane - f);
        float2 q = p;
        bool neg = false;
        if (lane < f) q = xy[slot[gb + lane]];
        else if (qi < Q) { q = neg_xy[(i32)(base + below(neg_hash(rs, qi), range))]; neg = true; }
        __syncwarp(gmask);
        term(q, neg);
        const u32 left = Q - qn, room = (u32)(G - f);
        qn += left < room ? left : room;
    }
    for (; qn < Q; qn += G) {
        const u32 qi = qn + (u32)lane;
        float2 q = p;
        if (qi < Q) q = neg_xy[(i32)(base + below(neg_hash(rs, qi), range))];
        term(q, true);
    }
#pragma unroll
    for (int o = G / 2; o; o >>= 1) {
        fx += __shfl_xor_sync(0xffffffffu, fx, o, G);
        fy += __shfl_xor_sync(0xffffffffu, fy, o, G);
    }
    if (lane || !valid) return;
    float4 m = m0;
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
    mv[i] = m;
    out[i] = make_float2(nx, ny);
}

// ---------------------------------------------------------------- hard negatives: the projection order
__global__ void key_kernel(i64 n, const float2* xy, const Step* steps, int ep, float* key, i32* iota) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Step S = steps[ep];
    key[i] = xy[i].x * S.pc + xy[i].y * S.ps;
    iota[i] = (i32)i;
}
__global__ void bucket_kernel(i64 n, i64 B, const float* key, const float* kmin, const float* kmax, u32* bucket) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float lo = *kmin, hi = *kmax;
    const float scale = hi > lo ? (float)B / (hi - lo) : 0.0f;
    i64 b = (i64)((key[i] - lo) * scale);
    b = b < 0 ? 0 : (b >= B ? B - 1 : b);
    bucket[i] = (u32)b;
}
__global__ void scatter_kernel(i64 n, const i32* order, const float2* xy, i32* rank, float2* sorted) {
    const i64 r = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const i32 i = order[r];
    rank[i] = (i32)r;
    sorted[r] = xy[i];
}

// umap-learn's _sample_negative_force_ratio (layout.cpp's force_ratio), 128 sources in one block, then the scale's
// update on thread 0. state[0]: scale, state[1]: ratio anchor (-1 until the first sample), state[2]: prior.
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

__global__ void force_ratio_kernel(i64 n, i64 R, const float2* xy, const i32* order, const Step* steps, int ep,
                                   double a, double b, double gamma, double* state) {
    __shared__ double lr[128];
    __shared__ int ok[128];
    const int s = threadIdx.x;
    const i64 S = n < 128 ? n : 128;
    ok[s] = 0;
    if (s < S) {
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
    __syncthreads();
    if (s != 0) return;
    double v[128];
    int m = 0;
    for (int t = 0; t < S; ++t)
        if (ok[t]) v[m++] = lr[t];
    double fr = 1.0;
    if (m) {
        for (int x = 1; x < m; ++x) {  // insertion sort of at most 128 values
            const double y = v[x];
            int z = x - 1;
            while (z >= 0 && v[z] > y) { v[z + 1] = v[z]; --z; }
            v[z + 1] = y;
        }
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

constexpr i64 SMALL = 1024;

}  // namespace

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
    if (info) *info = std::string(prop.name) + " (sm_" + std::to_string(prop.major) + std::to_string(prop.minor) + ")";
    return true;
}

__global__ void ratio_kernel(i64 m, const float* w, const float* wmax, float* r) {
    const i64 e = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < m) r[e] = __fdiv_rn(w[e], *wmax);  // as the CPU's w / w_max
}

void gpu_optimize_layout(const Csr& g, float* xy, const LayoutParams& p) {
    if (g.n == 0 || g.nnz() == 0 || p.n_epochs < 2) return;
    gpu_layout_dev(upload(g), xy, p);
}

// The optimization of xy (host, n x 2, in place) on graph g already on the device
void gpu_layout_dev(const DevCsr& g, float* xy, const LayoutParams& p) {
    const i64 n = g.n, nnz = g.nnz;
    const int E = p.n_epochs;
    if (n == 0 || nnz == 0 || E < 2) return;  // epoch 0 never fires an edge
    const bool vb = verbose();
    Clock t0 = clock_now();
    Dev<float> d_r(nnz), d_wmax(1);
    {
        size_t tb = 0;
        CK(cub::DeviceReduce::Max(nullptr, tb, g.w.p, d_wmax.p, (int)nnz));
        Dev<char> tmp(tb);
        CK(cub::DeviceReduce::Max(tmp.p, tb, g.w.p, d_wmax.p, (int)nnz));
    }
    ratio_kernel<<<blocks(nnz), TPB>>>(nnz, g.w.p, d_wmax.p, d_r.p);
    // ECA_UMAP_CUDA_KERNEL=thread: one thread per node (the first version, for comparison); else G lanes per node,
    // ECA_UMAP_CUDA_LANES = 4, 8, 16 or 32 (default 32) (experiments, 2026-12-04)
    // ECA_UMAP_CUDA_KERNEL=pack: epoch_pack_kernel (G lanes per node, terms packed into the lanes)
    const char* kv = std::getenv("ECA_UMAP_CUDA_KERNEL");
    const bool warp = !(kv && std::string(kv) == "thread");
    const bool pack = kv && std::string(kv) == "pack";
    const char* lv = std::getenv("ECA_UMAP_CUDA_LANES");
    const int G = lv ? std::atoi(lv) : 32;
    if (G != 4 && G != 8 && G != 16 && G != 32) throw std::invalid_argument("ECA_UMAP_CUDA_LANES must be 4, 8, 16 or 32");
    std::vector<i32> order;  // the thread kernel's nodes by decreasing degree (its warps get alike work)
    if (!warp) {
        std::vector<i64> hp(n + 1);
        g.ptr.to_host(hp.data(), n + 1);
        order.resize(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](i32 x, i32 y) { return hp[x + 1] - hp[x] > hp[y + 1] - hp[y]; });
    }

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

    Dev<i32> d_order(order.data(), order.size());
    Dev<Step> d_steps(steps.data(), E);
    Dev<float2> d_xy((const float2*)xy, n), d_out(n);
    Dev<float4> d_mv(n);
    CK(cudaMemset(d_mv.p, 0, n * sizeof(float4)));
    const double st[3] = {scale0, -1.0, scale0};
    Dev<double> d_state(st, 3);
    // hard negatives
    const i64 B = std::min<i64>(16384, std::max<i64>(16, n / 8));
    int bits = 1;
    while (((i64)1 << bits) < B) ++bits;
    Dev<float> d_key(window ? n : 0), d_kmin(window ? 1 : 0), d_kmax(window ? 1 : 0);
    Dev<u32> d_bucket(window ? n : 0), d_bucket2(window ? n : 0);
    Dev<i32> d_iota(window ? n : 0), d_porder(window ? n : 0), d_rank(window ? n : 0);
    Dev<float2> d_sorted(window ? n : 0);
    size_t tmp_sort = 0, tmp_min = 0, tmp_max = 0;
    if (window) {
        CK(cub::DeviceRadixSort::SortPairs(nullptr, tmp_sort, d_bucket.p, d_bucket2.p, d_iota.p, d_porder.p, (int)n,
                                           0, bits));
        CK(cub::DeviceReduce::Min(nullptr, tmp_min, d_key.p, d_kmin.p, (int)n));
        CK(cub::DeviceReduce::Max(nullptr, tmp_max, d_key.p, d_kmax.p, (int)n));
    }
    Dev<char> d_tmp(std::max({tmp_sort, tmp_min, tmp_max, (size_t)1}));
    if (vb) report("cuda upload", t0);
    Clock t1 = clock_now();

    Args A;
    A.n = n;
    A.ptr = g.ptr.p;
    A.idx = g.idx.p;
    A.r = d_r.p;
    A.order = d_order.p;
    A.steps = d_steps.p;
    A.scale = small ? nullptr : d_state.p;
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

    int ep_now = 0;
    auto launch = [&](auto kern, int lanes, const float2* c, float2* x) {
        kern<<<blocks((i64)lanes * n), TPB>>>(A, ep_now, c, x, d_mv.p, window ? d_sorted.p : c,
                                              window ? d_rank.p : nullptr);
    };
    float2 *cur = d_xy.p, *nxt = d_out.p;
    for (int ep = 1; ep < E; ++ep) {
        if (window) {
            key_kernel<<<blocks(n), TPB>>>(n, cur, d_steps.p, ep, d_key.p, d_iota.p);
            size_t t = tmp_min;
            CK(cub::DeviceReduce::Min(d_tmp.p, t, d_key.p, d_kmin.p, (int)n));
            t = tmp_max;
            CK(cub::DeviceReduce::Max(d_tmp.p, t, d_key.p, d_kmax.p, (int)n));
            bucket_kernel<<<blocks(n), TPB>>>(n, B, d_key.p, d_kmin.p, d_kmax.p, d_bucket.p);
            t = tmp_sort;
            CK(cub::DeviceRadixSort::SortPairs(d_tmp.p, t, d_bucket.p, d_bucket2.p, d_iota.p, d_porder.p, (int)n, 0,
                                               bits));
            scatter_kernel<<<blocks(n), TPB>>>(n, d_porder.p, cur, d_rank.p, d_sorted.p);
            if (p.adapt && ep >= 10 && ep <= E / 2 && ep % 10 == 0)
                force_ratio_kernel<<<1, 128>>>(n, Reff, cur, d_porder.p, d_steps.p, ep, p.a, p.b, p.gamma, d_state.p);
        }
        ep_now = ep;
        if (pack) {
            if (G == 32) launch(epoch_pack_kernel<32>, 32, cur, nxt);
            else if (G == 16) launch(epoch_pack_kernel<16>, 16, cur, nxt);
            else if (G == 8) launch(epoch_pack_kernel<8>, 8, cur, nxt);
            else launch(epoch_pack_kernel<4>, 4, cur, nxt);
        } else if (warp) {
            if (G == 32) launch(epoch_warp_kernel<32>, 32, cur, nxt);
            else if (G == 16) launch(epoch_warp_kernel<16>, 16, cur, nxt);
            else if (G == 8) launch(epoch_warp_kernel<8>, 8, cur, nxt);
            else launch(epoch_warp_kernel<4>, 4, cur, nxt);
        } else
            epoch_kernel<<<blocks(n), TPB>>>(A, ep, cur, nxt, d_mv.p, window ? d_sorted.p : cur,
                                             window ? d_rank.p : nullptr);
        std::swap(cur, nxt);
    }
    CK(cudaGetLastError());
    CK(cudaMemcpy(xy, cur, n * sizeof(float2), cudaMemcpyDeviceToHost));
    if (vb) report(warp ? ("cuda epochs (" + std::to_string(G) + (pack ? " packed" : "") + " lanes per node)").c_str() : "cuda epochs (thread per node)", t1);
}

}  // namespace eu
