// The optimized epoch kernel. Compiled once per CPU family (setup.py defines EU_NS and -march); dispatch.cpp
// picks one at run time.
//
// Per node, against the coordinates of the epoch's start (so the order of nodes and the number of threads do not
// change the result): find the edges firing this epoch from the closed-form schedule, gather the partners and the
// row's negatives into short buffers, compute the forces in vector loops (float32, polynomial log2/exp2, rational
// tanh), then apply the lazy Adam step and write the node's new coordinates to the other buffer.
#include <immintrin.h>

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

// log2 of a positive normal float: s = 2^e m, m in [sqrt(1/2), sqrt(2)), log2(m) = x P(x) with x = m - 1, P a
// minimax polynomial evaluated by Estrin's scheme (short dependency chains); absolute error 4e-7
inline float log2_(float s) {
    const u32 bits = (u32)as_i(s);
    const i32 e = (i32)(bits - 0x3f3504f3u) >> 23;  // 0x3f3504f3 = sqrt(1/2)
    const float x = as_f((i32)(bits - ((u32)e << 23))) - 1.0f;
    const float x2 = x * x, x4 = x2 * x2;
    const float p = (1.442699671e+00f + -7.213758826e-01f * x) + (4.804650247e-01f + -3.589618802e-01f * x) * x2 +
                    ((2.972629070e-01f + -2.726975381e-01f * x) + 1.706328839e-01f * x2) * x4;
    return (float)e + x * p;
}

// 2^y, y clamped to [-125, 126]: y = n + f with f in [-1/2, 1/2] (n by the 1.5 * 2^23 rounding trick), 2^f a
// minimax polynomial (Estrin); relative error 3e-7
inline float exp2_(float y) {
    y = std::min(std::max(y, -125.0f), 126.0f);
    const float t = y + 12582912.0f;
    const float f = y - (t - 12582912.0f);
    const i32 n = as_i(t) - 0x4b400000;
    const float f2 = f * f, f4 = f2 * f2;
    const float q = (1.000000119e+00f + 6.931469440e-01f * f) + (2.402212024e-01f + 5.550713465e-02f * f) * f2 +
                    (9.675515816e-03f + 1.327637699e-03f * f) * f4;
    return as_f((i32)((u32)as_i(q) + ((u32)n << 23)));
}

// tanh(u) / u as a function of u^2 for u <= TANH_C: Eigen's rational float tanh, evaluated by Estrin's scheme; relative
// error 3e-7
constexpr float TANH_C2 = 7.90531110763549805f * 7.90531110763549805f;
inline float tanh_over_u(float u2) {
    const float x2 = u2 * u2, x4 = x2 * x2;
    const float p = (4.89352455891786e-03f + 6.37261928875436e-04f * u2) +
                    (1.48572235717979e-05f + 5.12229709037114e-08f * u2) * x2 +
                    ((-8.60467152213735e-11f + 2.00018790482477e-13f * u2) + -2.76076847742355e-16f * x2) * x4;
    const float q = (4.89352518554385e-03f + 2.26843463243900e-03f * u2) +
                    (1.18534705686654e-04f + 1.19825839466702e-06f * u2) * x2;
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

#if defined(__AVX2__)
// For each 8-bit mask, the positions of its set bits, one per byte: the shuffle that packs a block's firing edges
struct Compact {
    u64 v[256];
    constexpr Compact() : v() {
        for (int m = 0; m < 256; ++m) {
            int k = 0;
            for (int b = 0; b < 8; ++b)
                if (m >> b & 1) v[m] |= (u64)b << (8 * k++);
        }
    }
};
constexpr Compact COMPACT{};

// negatives_closed of 8 edges at once, by the same float operations lane by lane (so the same counts): computed
// in the scan, so the packed r and k are never stored and read back (the read-back was a store-forwarding stall)
inline __m256i negatives_v(__m256 r, __m256i k, __m256 nf, __m256 rcn) {
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i km = _mm256_sub_epi32(k, one);
    __m256i p = _mm256_cvttps_epi32(_mm256_ceil_ps(_mm256_div_ps(_mm256_cvtepi32_ps(km), r)));
    const __m256i inc = _mm256_cmpgt_epi32(km, _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(p), r)));
    const __m256i fq = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(p, one)), r));
    const __m256i dec = _mm256_andnot_si256(inc, _mm256_andnot_si256(_mm256_cmpgt_epi32(km, fq), _mm256_cmpgt_epi32(p, one)));
    p = _mm256_add_epi32(_mm256_sub_epi32(p, inc), dec);  // masks are -1: p + inc - dec
    const __m256 rc = _mm256_mul_ps(r, rcn);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i tn = _mm256_max_epi32(zero, _mm256_sub_epi32(_mm256_cvttps_epi32(_mm256_mul_ps(nf, rc)), one));
    const __m256i tp = _mm256_max_epi32(zero, _mm256_sub_epi32(_mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(p), rc)), one));
    return _mm256_sub_epi32(tn, _mm256_and_si256(_mm256_cmpgt_epi32(k, one), tp));
}
#endif

// Per-thread buffers, 64-byte aligned.
struct Buffers {
    float *rb, *bx, *by;
    i32 *jb, *kb;
    void* mem;
    Buffers(size_t deg, size_t neg) {
        const size_t d = (deg + VW + 15) & ~(size_t)15, q = (neg + VW + 15) & ~(size_t)15, c = d + q;
        mem = std::aligned_alloc(64, 4 * (d * 3 + 2 * c));
        float* f = (float*)mem;
        rb = f;
        bx = f + d;
        by = bx + c;
        jb = (i32*)(by + c);
        kb = jb + d;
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
    // a thread per 16,384 edges and at least 64 nodes (a coarse level of a few thousand nodes still has a lot of
    // work per epoch), in chunks small enough to share the nodes out evenly. A pinned team (api.cpp) takes a level
    // from 2 x 4,096 edges on: its threads cannot be stacked, so small levels gain from it (experiments.md)
    const i64 per = pinned_team > 1 ? 4096 : 16384;
    const int T = (int)std::min<i64>(A.threads, std::max<i64>(1, std::min<i64>(n / 64, A.ptr[n] / per)));
    const int chunk = (int)std::min<i64>(256, std::max<i64>(16, n / (8 * (i64)T)));
#if defined(__AVX2__)
    const i64 nnz = A.ptr[n];
    const __m256 nfv = _mm256_set1_ps((float)nf), nf1v = _mm256_set1_ps((float)(nf - 1)), rcnv = _mm256_set1_ps(rcn);
#endif
#pragma omp parallel num_threads(team(T)) if (T > 1)
    {
        Buffers B(A.max_degree, max_neg);
#if !defined(__AVX2__)
        float* __restrict rb = (float*)__builtin_assume_aligned(B.rb, 64);
        i32* __restrict kb = (i32*)__builtin_assume_aligned(B.kb, 64);
#endif
        float* __restrict bx = (float*)__builtin_assume_aligned(B.bx, 64);
        float* __restrict by = (float*)__builtin_assume_aligned(B.by, 64);
        i32* __restrict jb = (i32*)__builtin_assume_aligned(B.jb, 64);
#pragma omp for schedule(dynamic, chunk)
        for (i64 i = 0; i < n; ++i) {
            const float xi = xy[2 * i], yi = xy[2 * i + 1];
            // the edges firing this epoch, without branches
            int na = 0, Q = 0;
#if defined(__AVX2__)
            // 8 edges at a time: the firing ones packed by a shuffle (the same float operations as fire_count), and
            // their negatives counted in registers
            __m256i qa = _mm256_setzero_si256();
            for (i64 e = A.ptr[i], end = A.ptr[i + 1]; e < end; e += 8) {
                const __m256i live = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)(end - e)),
                                                        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                __m256 r;
                __m256i j;
                if (e + 8 <= nnz) {  // past the row's end but inside the arrays: read, then masked off
                    r = _mm256_loadu_ps(A.r + e);
                    j = _mm256_loadu_si256((const __m256i*)(A.idx + e));
                } else {
                    r = _mm256_maskload_ps(A.r + e, live);
                    j = _mm256_maskload_epi32(A.idx + e, live);
                }
                const __m256i k = _mm256_cvttps_epi32(_mm256_mul_ps(nfv, r));
                const __m256i fire = _mm256_and_si256(live, _mm256_cmpgt_epi32(k, _mm256_cvttps_epi32(_mm256_mul_ps(nf1v, r))));
                const int m = _mm256_movemask_ps(_mm256_castsi256_ps(fire));
                const __m256i perm = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)COMPACT.v[m]));
                _mm256_storeu_si256((__m256i*)(jb + na), _mm256_permutevar8x32_epi32(j, perm));
                na += __builtin_popcount((unsigned)m);
                qa = _mm256_add_epi32(qa, _mm256_and_si256(fire, negatives_v(r, k, nfv, rcnv)));
            }
            {
                __m128i q4 = _mm_add_epi32(_mm256_castsi256_si128(qa), _mm256_extracti128_si256(qa, 1));
                q4 = _mm_add_epi32(q4, _mm_shuffle_epi32(q4, 0x4e));
                q4 = _mm_add_epi32(q4, _mm_shuffle_epi32(q4, 0xb1));
                Q = _mm_cvtsi128_si32(q4);
            }
#else
            for (i64 e = A.ptr[i]; e < A.ptr[i + 1]; ++e) {
                const float r = A.r[e];
                const int k = fire_count(r, nf);
                jb[na] = A.idx[e];
                rb[na] = r;
                kb[na] = k;
                na += k > fire_count(r, nf - 1);
            }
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
#endif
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
                const float* src = A.neg_xy;
                float* ox = bx + na;
                float* oy = by + na;
                // the hash right where the index is used: a buffer of indices written 8 at a time and read back
                // one by one cost more loads than the scalar hash (experiments.md, c3)
                for (int q = 0; q < Q; ++q) {
                    const i32 k = (i32)(base + below(neg_hash(rs, (u32)q), range));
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
                    const float sb = exp2_(b * log2_(ss));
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
