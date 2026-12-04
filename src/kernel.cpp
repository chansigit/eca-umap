// The optimized epoch kernel. Compiled once per CPU family (setup.py defines EU_NS and -march); dispatch.cpp
// picks one at run time.
//
// Per node, against the coordinates of the epoch's start (so the order of nodes and the number of threads do not
// change the result): find the edges firing this epoch from the closed-form schedule, gather the partners and the
// row's negatives into short buffers, compute the forces in vector loops (float32, polynomial log/exp, rational
// tanh), then apply the lazy Adam step and write the node's new coordinates to the other buffer.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "eca_umap.hpp"

#ifndef EU_NS
#define EU_NS k_native
#endif

namespace eu {
namespace EU_NS {

namespace {

inline float as_f(i32 x) {
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}
inline i32 as_i(float f) {
    i32 x;
    std::memcpy(&x, &f, 4);
    return x;
}

// natural logarithm of a positive normal float (Cephes logf, about 1 ulp)
inline float ln_(float x) {
    const i32 bits = as_i(x);
    i32 e = ((bits >> 23) & 0xff) - 126;
    const float m = as_f((bits & 0x007fffff) | 0x3f000000);  // [0.5, 1)
    const bool lo = m < 0.70710678118654752f;
    e = lo ? e - 1 : e;
    const float t = lo ? (m + m) - 1.0f : m - 1.0f;
    const float z = t * t;
    float y = 7.0376836292E-2f;
    y = y * t - 1.1514610310E-1f;
    y = y * t + 1.1676998740E-1f;
    y = y * t - 1.2420140846E-1f;
    y = y * t + 1.4249322787E-1f;
    y = y * t - 1.6668057665E-1f;
    y = y * t + 2.0000714765E-1f;
    y = y * t - 2.4999993993E-1f;
    y = y * t + 3.3333331174E-1f;
    y = y * t * z;
    const float fe = (float)e;
    y += -2.12194440e-4f * fe;
    y += -0.5f * z;
    return t + y + 0.693359375f * fe;
}

// exp (Cephes expf, about 1 ulp), argument clamped to [-87, 88]
inline float exp_(float x) {
    x = std::min(std::max(x, -87.0f), 88.0f);
    const float fx = x * 1.44269504088896341f;
    const i32 ni = (i32)(fx + (fx >= 0.0f ? 0.5f : -0.5f));
    const float n = (float)ni;
    x = x - n * 0.693359375f;
    x = x - n * -2.12194440e-4f;
    const float z = x * x;
    float y = 1.9875691500E-4f;
    y = y * x + 1.3981999507E-3f;
    y = y * x + 8.3334519073E-3f;
    y = y * x + 4.1665795894E-2f;
    y = y * x + 1.6666665459E-1f;
    y = y * x + 5.0000001201E-1f;
    y = y * z + x + 1.0f;
    return y * as_f((ni + 127) << 23);
}

// tanh(u) / u as a function of u^2 for u <= TANH_C (Eigen's rational float tanh, a few ulp)
constexpr float TANH_C2 = 7.90531110763549805f * 7.90531110763549805f;
inline float tanh_over_u(float u2) {
    float p = -2.76076847742355e-16f;
    p = p * u2 + 2.00018790482477e-13f;
    p = p * u2 - 8.60467152213735e-11f;
    p = p * u2 + 5.12229709037114e-08f;
    p = p * u2 + 1.48572235717979e-05f;
    p = p * u2 + 6.37261928875436e-04f;
    p = p * u2 + 4.89352455891786e-03f;
    float q = 1.19825839466702e-06f;
    q = q * u2 + 1.18534705686654e-04f;
    q = q * u2 + 2.26843463243900e-03f;
    q = q * u2 + 4.89352518554385e-03f;
    return p / q;
}

}  // namespace

// Lanes of this build's float vectors. The vector loops below run over whole blocks of VW lanes (a block's lanes
// beyond the data are masked or padded with zeros, which add nothing): with a trip count unknown at compile time and
// rows of only a few dozen interactions, the compiler's own vector loops would spend most of their time in scalar
// prologues and epilogues.
#if defined(__AVX__)
constexpr int VW = 8;
#else
constexpr int VW = 4;
#endif

// Per-thread buffers, 64-byte aligned.
struct Buffers {
    float *rb, *bx, *by;
    i32 *jb, *kb, *nb;
    void* mem;
    Buffers(size_t deg, size_t neg) {
        const size_t d = (deg + VW + 15) & ~(size_t)15, q = (neg + VW + 15) & ~(size_t)15, c = d + q;
        mem = std::aligned_alloc(64, 4 * (d * 3 + q + 2 * c));
        float* f = (float*)mem;
        rb = f;
        bx = f + d;
        by = bx + c;
        jb = (i32*)(by + c);
        kb = jb + d;
        nb = kb + d;
    }
    ~Buffers() { std::free(mem); }
};

void epoch(const EpochArgs& A) {
    const i64 n = A.n;
    const int nf = A.epoch;
    const float rcn = A.c_neg;
    const float a = A.a, b = A.b, att_k = -2.0f * A.a * A.b * A.attr_scale;
    const float K = A.rep_k, ig = A.inv_gamma, gcap = A.gcap, gi = A.gcap * A.inv_gamma;
    const float b1 = A.b1, b2 = A.b2, alpha = A.alpha, ibc1 = A.inv_bc1, ibc2 = A.inv_bc2;
    const int max_neg = A.max_degree * ((int)std::ceil(2.0f * rcn) + 2) + 16;
    const float* xy = A.xy;
    const int T = (int)std::min<i64>(A.threads, std::max<i64>(1, n / 1024));
#pragma omp parallel num_threads(T) if (T > 1)
    {
        Buffers B(A.max_degree, max_neg);
        float* __restrict rb = (float*)__builtin_assume_aligned(B.rb, 64);
        float* __restrict bx = (float*)__builtin_assume_aligned(B.bx, 64);
        float* __restrict by = (float*)__builtin_assume_aligned(B.by, 64);
        i32* __restrict jb = (i32*)__builtin_assume_aligned(B.jb, 64);
        i32* __restrict kb = (i32*)__builtin_assume_aligned(B.kb, 64);
        i32* __restrict nb = (i32*)__builtin_assume_aligned(B.nb, 64);
#pragma omp for schedule(dynamic, 256)
        for (i64 i = 0; i < n; ++i) {
            const float xi = xy[2 * i], yi = xy[2 * i + 1];
            // the edges firing this epoch, without branches
            int na = 0;
            for (i64 e = A.ptr[i]; e < A.ptr[i + 1]; ++e) {
                const float r = A.r[e];
                const int k = fire_count(r, nf);
                jb[na] = A.idx[e];
                rb[na] = r;
                kb[na] = k;
                na += k > fire_count(r, nf - 1);
            }
            int Q = 0;
            {
                for (int t = na; t < (na + VW - 1) / VW * VW; ++t) {  // harmless values in the block's spare lanes
                    rb[t] = 1.0f;
                    kb[t] = 1;
                }
                alignas(64) int qv[VW] = {};
                for (int t0 = 0; t0 < na; t0 += VW) {
#pragma omp simd
                    for (int l = 0; l < VW; ++l) {
                        const int t = t0 + l;
                        const float r = rb[t];
                        qv[l] += (t < na) * negatives_closed(r, r * rcn, nf, kb[t]);  // a product: see the header
                    }
                }
                for (int l = 0; l < VW; ++l) Q += qv[l];
            }
            if (Q > max_neg) Q = max_neg;  // cannot happen with the schedule's bound; guards the buffers
            for (int t = 0; t < na; ++t) {
                const i32 j = jb[t];
                bx[t] = xi - xy[2 * j];
                by[t] = yi - xy[2 * j + 1];
            }
            if (Q) {
                const u32 rs = row_salt(A.salt, i);
                const u32 range = A.neg_range;
                u32 base = 0;
                if (A.rank) {
                    i64 st = (i64)A.rank[i] - (i64)(range / 2);
                    st = st < 0 ? 0 : (st > n - (i64)range ? n - (i64)range : st);
                    base = (u32)st;
                }
                for (int q0 = 0; q0 < Q; q0 += VW) {
#pragma omp simd
                    for (int l = 0; l < VW; ++l)
                        nb[q0 + l] = (i32)(base + below(neg_hash(rs, (u32)(q0 + l)), range));
                }
                const float* src = A.neg_xy;
                float* ox = bx + na;
                float* oy = by + na;
                for (int q = 0; q < Q; ++q) {
                    const i32 k = nb[q];
                    ox[q] = xi - src[2 * k];
                    oy[q] = yi - src[2 * k + 1];
                }
            }
            const int m = na + Q, mp = (m + VW - 1) / VW * VW;
            for (int t = m; t < mp; ++t) bx[t] = by[t] = 0.0f;
            // attraction (lanes below na) and repulsion in one vector loop:
            //   attraction  -2ab s^(b-1) / (a s^b + 1)
            //   repulsion   min(gamma, 16) tanh(u) / sqrt(s), u = g sqrt(s) / gamma, g = K / ((0.001 + s)(a s^b + 1))
            alignas(64) float ax[VW] = {}, ay[VW] = {};
            for (int t0 = 0; t0 < mp; t0 += VW) {
#pragma omp simd
                for (int l = 0; l < VW; ++l) {
                    const int t = t0 + l;
                    const float dx = bx[t], dy = by[t];
                    const float s = dx * dx + dy * dy;
                    const float ss = std::max(s, 1e-30f);
                    const float sb = exp_(b * ln_(ss));
                    const bool att = t < na;
                    const float num = att ? att_k * sb : K;
                    const float d1 = att ? ss : ss + 0.001f;
                    const float g = num / (d1 * (a * sb + 1.0f));
                    const float u2 = g * g * ss * ig * ig;
                    const float rep = u2 <= TANH_C2 ? gi * g * tanh_over_u(u2) : gcap / std::sqrt(ss);
                    float f = att ? g : rep;
                    f = s > 0.0f ? f : 0.0f;
                    ax[l] += f * dx;
                    ay[l] += f * dy;
                }
            }
            float fx = 0.0f, fy = 0.0f;
            for (int l = 0; l < VW; ++l) {
                fx += ax[l];
                fy += ay[l];
            }
            float* mv = A.mv + 4 * i;
            float nx = xi, ny = yi;
            if (fx != 0.0f) {
                mv[0] = b1 * mv[0] + (1.0f - b1) * fx;
                mv[2] = b2 * mv[2] + (1.0f - b2) * (fx * fx);
                nx = xi + alpha * (mv[0] * ibc1) / (std::sqrt(mv[2] * ibc2) + 1e-4f);
            }
            if (fy != 0.0f) {
                mv[1] = b1 * mv[1] + (1.0f - b1) * fy;
                mv[3] = b2 * mv[3] + (1.0f - b2) * (fy * fy);
                ny = yi + alpha * (mv[1] * ibc1) / (std::sqrt(mv[3] * ibc2) + 1e-4f);
            }
            A.xy_out[2 * i] = nx;
            A.xy_out[2 * i + 1] = ny;
        }
    }
}

}  // namespace EU_NS
}  // namespace eu
