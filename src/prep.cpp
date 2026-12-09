// What umap() needs besides the graph, computed here since 0.1.5 so that the Python package and the C interface
// (eca_umap.h) share one implementation (0.1.4 used scipy's curve_fit and numpy's sampling and eigh): the output
// kernel's a, b, and the anchor (the PCA of sampled rows of the data that orients the layout). Compiled for the
// baseline x86-64 without FMA contraction, sums in a fixed order: the same bits on every CPU and thread count.
#include "eca_umap.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace eu {

// a, b of 1 / (1 + a x^(2b)) fitted by least squares to umap-learn's target curve on 300 points of [0, 3 spread]
// (1 below min_dist, exp(-(x - min_dist) / spread) above), as umap-learn's find_ab_params with scipy's curve_fit:
// Levenberg-Marquardt from (1, 1), here with the exact Jacobian, run until the step no longer changes a or b.
void ab_params(double spread, double min_dist, double* a_out, double* b_out) {
    const int N = 300;
    double x[N], y[N];
    const double step = spread * 3 / (N - 1);
    for (int i = 0; i < N; ++i) {
        x[i] = i < N - 1 ? i * step : spread * 3;  // numpy.linspace
        y[i] = x[i] < min_dist ? 1.0 : std::exp(-(x[i] - min_dist) / spread);
    }
    auto cost = [&](double a, double b) {
        double s = 0;
        for (int i = 0; i < N; ++i) {
            const double r = 1.0 / (1.0 + a * std::pow(x[i], 2 * b)) - y[i];
            s += r * r;
        }
        return s;
    };
    double a = 1, b = 1, c = cost(a, b), lambda = 1e-3;
    for (int it = 0; it < 1000; ++it) {
        double jaa = 0, jab = 0, jbb = 0, ga = 0, gb = 0;  // J^T J and J^T r
        for (int i = 0; i < N; ++i) {
            const double t = std::pow(x[i], 2 * b), f = 1.0 / (1.0 + a * t), r = f - y[i];
            const double da = -t * f * f, db = x[i] > 0 ? -a * t * 2 * std::log(x[i]) * f * f : 0.0;
            jaa += da * da; jab += da * db; jbb += db * db; ga += da * r; gb += db * r;
        }
        bool moved = false;
        while (lambda < 1e30) {
            const double maa = jaa * (1 + lambda), mbb = jbb * (1 + lambda), det = maa * mbb - jab * jab;
            const double sa = -(mbb * ga - jab * gb) / det, sb = -(maa * gb - jab * ga) / det;
            const double na = a + sa, nb = b + sb;
            const double nc = std::isfinite(na) && std::isfinite(nb) && na > 0 ? cost(na, nb) : INFINITY;
            if (nc <= c) {
                moved = na != a || nb != b;
                a = na; b = nb; c = nc;
                lambda = std::max(lambda / 10, 1e-15);
                break;
            }
            lambda *= 10;
        }
        if (!moved) break;
    }
    if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("eca-umap: the fit of a and b failed");
    *a_out = a;
    *b_out = b;
}

// x . y summed in a fixed order: four running sums (r mod 4), added as (s0 + s1) + (s2 + s3)
static double dot(const double* x, const double* y, i64 m) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    i64 r = 0;
    for (; r + 4 <= m; r += 4) {
        s0 += x[r] * y[r];
        s1 += x[r + 1] * y[r + 1];
        s2 += x[r + 2] * y[r + 2];
        s3 += x[r + 3] * y[r + 3];
    }
    for (; r < m; ++r) s0 += x[r] * y[r];
    return (s0 + s1) + (s2 + s3);
}

// The eigenvectors of the two largest eigenvalues of the symmetric d x d matrix A (row-major, destroyed), largest
// first, into w (2 x d): Householder reduction to a tridiagonal T, its two largest eigenvalues by bisection (Sturm
// counts), their eigenvectors of T by inverse iteration (the second kept orthogonal to the first), then back to A's
// basis. O(d^3) in the reduction, rows split over threads, each value computed by one thread in a fixed order.
static void top2(std::vector<double>& A, int d, int threads, double* w) {
    auto at = [&](int r, int c) -> double& { return A[(size_t)r * d + c]; };
    std::vector<double> a(d), e(d, 0.0), beta(d, 0.0), p(d);
    for (int k = 0; k + 2 < d; ++k) {  // H_k = I - beta v v^T, v stored in row k from column k + 1
        double* v = &at(k, k + 1);
        const int L = d - k - 1;
        double nx = 0;
        for (int i = 0; i < L; ++i) nx += v[i] * v[i];
        nx = std::sqrt(nx);
        a[k] = at(k, k);
        if (nx == 0) { e[k] = 0; continue; }
        const double alpha = v[0] > 0 ? -nx : nx;
        e[k] = alpha;
        v[0] -= alpha;
        double vv = 0;
        for (int i = 0; i < L; ++i) vv += v[i] * v[i];
        const double b = beta[k] = 2 / vv;
        // B = A[k+1.., k+1..]: p = b B v, q = p - (b/2)(p.v) v, B -= v q^T + q v^T
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && L >= 256)
        for (int i = 0; i < L; ++i) {
            const double* row = &at(k + 1 + i, k + 1);
            double s = 0;
            for (int j = 0; j < L; ++j) s += row[j] * v[j];
            p[i] = b * s;
        }
        double pv = 0;
        for (int i = 0; i < L; ++i) pv += p[i] * v[i];
        for (int i = 0; i < L; ++i) p[i] -= b / 2 * pv * v[i];
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && L >= 256)
        for (int i = 0; i < L; ++i) {
            double* row = &at(k + 1 + i, k + 1);
            for (int j = 0; j < L; ++j) row[j] -= v[i] * p[j] + p[i] * v[j];
        }
    }
    if (d >= 2) {
        a[d - 2] = at(d - 2, d - 2);
        e[d - 2] = at(d - 2, d - 1);
    }
    a[d - 1] = at(d - 1, d - 1);
    // T: diagonal a, off-diagonal e[0..d-2]. Its eigenvalues lie in the Gershgorin bounds.
    double lo = INFINITY, hi = -INFINITY, tn = 0;
    for (int i = 0; i < d; ++i) {
        const double r = (i > 0 ? std::fabs(e[i - 1]) : 0) + (i + 1 < d ? std::fabs(e[i]) : 0);
        lo = std::min(lo, a[i] - r);
        hi = std::max(hi, a[i] + r);
        tn = std::max(tn, std::fabs(a[i]) + r);
    }
    const double tiny = tn * 1e-300 > 0 ? tn * 1e-300 : 1e-300;
    auto below = [&](double x) {  // the number of eigenvalues of T below x
        int c = 0;
        double q = 1;
        for (int i = 0; i < d; ++i) {
            q = a[i] - x - (i > 0 ? e[i - 1] * e[i - 1] / q : 0.0);
            if (q == 0) q = -tiny;
            c += q < 0;
        }
        return c;
    };
    double lam[2];
    for (int c = 0; c < 2; ++c) {  // the (d - 1 - c)-th of the ascending eigenvalues
        double l = lo, h = hi;
        for (;;) {
            const double mid = l + (h - l) / 2;
            if (mid <= l || mid >= h) break;
            if (below(mid) <= d - 1 - c) l = mid;
            else h = mid;
        }
        lam[c] = l + (h - l) / 2;
    }
    // inverse iteration: solve (T - lam I) z' = z by Gaussian elimination with partial pivoting (dgttrf/dgttrs)
    std::vector<double> z((size_t)2 * d), u0(d), u1(d), u2(d), lm(d);
    std::vector<char> sw(d);
    for (int c = 0; c < 2; ++c) {
        for (int i = 0; i < d; ++i) u0[i] = a[i] - lam[c];
        for (int i = 0; i + 1 < d; ++i) { u1[i] = e[i]; u2[i] = 0; }
        for (int i = 0; i + 1 < d; ++i) {  // eliminate the subdiagonal e[i] of row i + 1
            double sub = e[i];
            if (std::fabs(u0[i]) >= std::fabs(sub)) {
                sw[i] = 0;
                if (u0[i] == 0) u0[i] = tiny;
                lm[i] = sub / u0[i];
                u0[i + 1] -= lm[i] * u1[i];
            } else {  // swap rows i and i + 1
                sw[i] = 1;
                const double f = u0[i] / sub;
                u0[i] = sub;
                const double t = u1[i];
                u1[i] = u0[i + 1];
                u0[i + 1] = t - f * u0[i + 1];
                if (i + 2 < d) {
                    u2[i] = u1[i + 1];
                    u1[i + 1] = -f * u2[i];
                }
                lm[i] = f;
            }
        }
        if (u0[d - 1] == 0) u0[d - 1] = tiny;
        double* x = &z[(size_t)c * d];
        u64 sd = 0x5EEDULL + c;
        for (int i = 0; i < d; ++i) x[i] = unit01(mix64(sd += 0x9E3779B97F4A7C15ULL)) - 0.5;
        for (int it = 0; it < 4; ++it) {
            for (int i = 0; i + 1 < d; ++i) {  // L^-1 with the row swaps
                if (sw[i]) std::swap(x[i], x[i + 1]);
                x[i + 1] -= lm[i] * x[i];
            }
            for (int i = d - 1; i >= 0; --i) {  // U^-1
                double s = x[i];
                if (i + 1 < d) s -= u1[i] * x[i + 1];
                if (i + 2 < d) s -= u2[i] * x[i + 2];
                x[i] = s / u0[i];
            }
            if (c == 1) {  // orthogonal to the first
                double s = 0;
                for (int i = 0; i < d; ++i) s += x[i] * z[i];
                for (int i = 0; i < d; ++i) x[i] -= s * z[i];
            }
            double mx = 0;
            for (int i = 0; i < d; ++i) mx = std::max(mx, std::fabs(x[i]));
            if (!(mx > 0) || !std::isfinite(mx)) throw std::runtime_error("eca-umap: the PCA of data failed");
            for (int i = 0; i < d; ++i) x[i] /= mx;  // scaled first: the squares below cannot overflow
            double n2 = 0;
            for (int i = 0; i < d; ++i) n2 += x[i] * x[i];
            const double f = 1 / std::sqrt(n2);
            for (int i = 0; i < d; ++i) x[i] *= f;
        }
        // back to A's basis: H_0 H_1 ... H_{d-3} x, in w (z keeps T's basis for the second vector's orthogonality)
        x = &w[(size_t)c * d];
        for (int i = 0; i < d; ++i) x[i] = z[(size_t)c * d + i];
        for (int k = d - 3; k >= 0; --k) {
            if (beta[k] == 0) continue;
            const double* v = &at(k, k + 1);
            double s = 0;
            for (int i = 0; i < d - k - 1; ++i) s += v[i] * x[k + 1 + i];
            s *= beta[k];
            for (int i = 0; i < d - k - 1; ++i) x[k + 1 + i] -= s * v[i];
        }
    }
}

// The rows of an anchor: m_max of n drawn without replacement (Floyd's algorithm on splitmix64 from seed), sorted;
// none (all rows) when n <= m_max.
std::vector<i64> anchor_sample(i64 n, u64 seed, i64 m_max) {
    std::vector<i64> sample;
    if (n <= m_max) return sample;
    std::unordered_set<i64> got;
    got.reserve((size_t)m_max * 2);
    u64 s = seed;
    for (i64 j = n - m_max; j < n; ++j) {
        const u64 r = mix64(s += 0x9E3779B97F4A7C15ULL);
        const i64 t = (i64)(((unsigned __int128)r * (u64)(j + 1)) >> 64);  // in [0, j]
        const i64 pick = got.count(t) ? j : t;
        got.insert(pick);
        sample.push_back(pick);
    }
    std::sort(sample.begin(), sample.end());
    return sample;
}

// PCA coordinates of the m rows (m x d float32, finite), scaled into [0, 10] with one factor for both axes, so they
// keep the PCA's shape: they orient the layout and place the coarsest level (umap()'s anchor). Exact PCA; the sign
// of each axis puts its largest loading positive (the first on ties), as scikit-learn's PCA does.
void anchor_of(const float* rows, i64 m, int d, int threads, float* out) {
    std::vector<double> x((size_t)m * d);
    for (i64 r = 0; r < m; ++r) {
        for (int j = 0; j < d; ++j) x[(size_t)r * d + j] = rows[(size_t)r * d + j];
    }
    for (int j = 0; j < d; ++j) {
        double s = 0;
        for (i64 r = 0; r < m; ++r) s += x[(size_t)r * d + j];
        const double mean = s / (double)m;
        for (i64 r = 0; r < m; ++r) x[(size_t)r * d + j] -= mean;
    }
    // coordinates of extreme magnitude are brought near 1 by a power of 2 (exact): the projection below is cast to
    // float32, where 1e40 is infinite and 1e-40 denormal
    double mx = 0;
    for (double v : x) mx = std::max(mx, std::fabs(v));
    if (mx > 1e30 || (mx > 0 && mx < 1e-30)) {
        const double f = std::ldexp(1.0, -(int)std::ceil(std::log2(mx)));
        for (double& v : x) v *= f;
    }
    std::vector<double> xt((size_t)d * m), C((size_t)d * d), w((size_t)2 * d);  // xt: x by columns
    for (i64 r = 0; r < m; ++r)
        for (int j = 0; j < d; ++j) xt[(size_t)j * m + r] = x[(size_t)r * d + j];
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) if (threads > 1)
    for (int p = 0; p < d; ++p)  // each entry by one thread
        for (int q = p; q < d; ++q) C[(size_t)p * d + q] = C[(size_t)q * d + p] = dot(&xt[(size_t)p * m], &xt[(size_t)q * m], m);
    top2(C, d, threads, w.data());
    for (int c = 0; c < 2; ++c) {  // the sign: the largest loading positive (the first on ties)
        int big = 0;
        for (int j = 1; j < d; ++j)
            if (std::fabs(w[(size_t)c * d + j]) > std::fabs(w[(size_t)c * d + big])) big = j;
        if (w[(size_t)c * d + big] < 0)
            for (int j = 0; j < d; ++j) w[(size_t)c * d + j] = -w[(size_t)c * d + j];
    }
    float* anchor = out;
    for (i64 r = 0; r < m; ++r)
        for (int c = 0; c < 2; ++c) {
            double s = 0;
            for (int j = 0; j < d; ++j) s += x[(size_t)r * d + j] * w[(size_t)c * d + j];
            anchor[(size_t)r * 2 + c] = (float)s;
        }
    float lo[2] = {INFINITY, INFINITY};
    for (i64 r = 0; r < m; ++r)
        for (int c = 0; c < 2; ++c) lo[c] = std::min(lo[c], anchor[(size_t)r * 2 + c]);
    float span = 0;
    for (i64 r = 0; r < m; ++r)
        for (int c = 0; c < 2; ++c) span = std::max(span, anchor[(size_t)r * 2 + c] -= lo[c]);
    if (span > 0) {
        const float f = (float)(10.0 / (double)span);
        for (i64 r = 0; r < 2 * m; ++r) anchor[r] *= f;
    }
    for (i64 r = 0; r < 2 * m; ++r)
        if (!std::isfinite(anchor[r])) throw std::invalid_argument("eca-umap: the PCA of data is not finite");
}

}  // namespace eu
