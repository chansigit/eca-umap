// The optimized epoch kernel. Compiled once per CPU family (setup.py defines EU_NS and -march); dispatch.cpp
// picks one at run time.
//
// Per node, against the coordinates of the epoch's start (so the order of nodes and the number of threads do not
// change the result): find the edges firing this epoch from the closed-form schedule, gather the partners and the
// row's negatives into short buffers, compute the forces in vector loops (float32, polynomial log/exp, rational
// tanh), then apply the lazy Adam step and write the node's new coordinates to the other buffer.
#include <algorithm>
#include <cmath>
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

void epoch(const EpochArgs& A) {
    const i64 n = A.n;
    const int nf = A.epoch;
    const float rcn = A.c_neg;
    const float a = A.a, b = A.b, m2ab = -2.0f * A.a * A.b, attr = A.attr_scale;
    const float K = A.rep_k, ig = A.inv_gamma, gcap = A.gcap, gi = A.gcap * A.inv_gamma;
    const float b1 = A.b1, b2 = A.b2, alpha = A.alpha, ibc1 = A.inv_bc1, ibc2 = A.inv_bc2;
    const int max_neg = A.max_degree * ((int)std::ceil(2.0f * rcn) + 2) + 16;
    const float* xy = A.xy;
#pragma omp parallel num_threads(A.threads) if (A.threads > 1 && n > 2048)
    {
        std::vector<i32> jb(A.max_degree + 16), nb(max_neg);
        std::vector<float> bx(std::max(A.max_degree + 16, max_neg)), by(bx.size());
#pragma omp for schedule(dynamic, 512)
        for (i64 i = 0; i < n; ++i) {
            const float xi = xy[2 * i], yi = xy[2 * i + 1];
            int na = 0, Q = 0;
            for (i64 e = A.ptr[i]; e < A.ptr[i + 1]; ++e) {
                const float r = A.r[e];
                const int k = fire_count(r, nf);
                const int f = k > fire_count(r, nf - 1);
                jb[na] = A.idx[e];
                na += f;
                if (f) Q += negatives_closed(r, r * rcn, nf, k);
            }
            float fx = 0.0f, fy = 0.0f;
            if (na) {
                for (int t = 0; t < na; ++t) {
                    const i32 j = jb[t];
                    bx[t] = xi - xy[2 * j];
                    by[t] = yi - xy[2 * j + 1];
                }
                float sx = 0.0f, sy = 0.0f;
#pragma omp simd reduction(+ : sx, sy)
                for (int t = 0; t < na; ++t) {
                    const float dx = bx[t], dy = by[t];
                    const float s = dx * dx + dy * dy;
                    const float ss = std::max(s, 1e-30f);
                    const float sb = exp_(b * ln_(ss));
                    float gc = m2ab * sb / (ss * (a * sb + 1.0f));
                    gc = s > 0.0f ? gc : 0.0f;
                    sx += gc * dx;
                    sy += gc * dy;
                }
                fx = attr * sx;
                fy = attr * sy;
            }
            if (Q) {
                if (Q > max_neg) Q = max_neg;  // cannot happen with the schedule's bound; guards the buffers
                const u32 rs = row_salt(A.salt, i);
                const u32 range = A.neg_range;
                u32 base = 0;
                if (A.rank) {
                    i64 st = (i64)A.rank[i] - (i64)(range / 2);
                    st = st < 0 ? 0 : (st > n - (i64)range ? n - (i64)range : st);
                    base = (u32)st;
                }
                for (int q = 0; q < Q; ++q) nb[q] = (i32)(base + below(neg_hash(rs, (u32)q), range));
                const float* src = A.neg_xy;
                for (int q = 0; q < Q; ++q) {
                    const i32 k = nb[q];
                    bx[q] = xi - src[2 * k];
                    by[q] = yi - src[2 * k + 1];
                }
                float sx = 0.0f, sy = 0.0f;
#pragma omp simd reduction(+ : sx, sy)
                for (int q = 0; q < Q; ++q) {
                    const float dx = bx[q], dy = by[q];
                    const float s = dx * dx + dy * dy;
                    const float ss = std::max(s, 1e-30f);
                    const float sb = exp_(b * ln_(ss));
                    const float gc = K / ((0.001f + ss) * (a * sb + 1.0f));
                    const float u2 = gc * gc * ss * ig * ig;
                    // min(gamma, 16) tanh(u) / sqrt(s), u = gc sqrt(s) / gamma
                    float f = u2 <= TANH_C2 ? gi * gc * tanh_over_u(u2) : gcap / std::sqrt(ss);
                    f = s > 0.0f ? f : 0.0f;
                    sx += f * dx;
                    sy += f * dy;
                }
                fx += sx;
                fy += sy;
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
