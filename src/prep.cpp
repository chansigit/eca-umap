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

// eigenvectors of the symmetric d x d matrix A (row-major, destroyed) by cyclic Jacobi rotations: V's columns, the
// eigenvalues on A's diagonal. ponytail: O(d^3) a sweep, about a second at d = 1000; the data are PCA coordinates.
static void jacobi(std::vector<double>& A, int d, std::vector<double>& V) {
    V.assign((size_t)d * d, 0.0);
    for (int i = 0; i < d; ++i) V[(size_t)i * d + i] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0, all = 0;
        for (int p = 0; p < d; ++p)
            for (int q = 0; q < d; ++q) {
                const double v = A[(size_t)p * d + q] * A[(size_t)p * d + q];
                all += v;
                if (p != q) off += v;
            }
        if (off <= 1e-36 * all || off == 0) break;
        for (int p = 0; p < d - 1; ++p)
            for (int q = p + 1; q < d; ++q) {
                const double apq = A[(size_t)p * d + q];
                if (apq == 0) continue;
                const double app = A[(size_t)p * d + p], aqq = A[(size_t)q * d + q];
                const double theta = (aqq - app) / (2 * apq);
                const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
                const double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < d; ++k) {  // A = J^T A J: columns p, q, then rows p, q
                    const double akp = A[(size_t)k * d + p], akq = A[(size_t)k * d + q];
                    A[(size_t)k * d + p] = c * akp - s * akq;
                    A[(size_t)k * d + q] = s * akp + c * akq;
                }
                for (int k = 0; k < d; ++k) {
                    const double apk = A[(size_t)p * d + k], aqk = A[(size_t)q * d + k];
                    A[(size_t)p * d + k] = c * apk - s * aqk;
                    A[(size_t)q * d + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < d; ++k) {
                    const double vkp = V[(size_t)k * d + p], vkq = V[(size_t)k * d + q];
                    V[(size_t)k * d + p] = c * vkp - s * vkq;
                    V[(size_t)k * d + q] = s * vkp + c * vkq;
                }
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
    std::vector<double> C((size_t)d * d), V;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) if (threads > 1)
    for (int p = 0; p < d; ++p)  // each entry summed over the rows in order, by one thread
        for (int q = p; q < d; ++q) {
            double s = 0;
            for (i64 r = 0; r < m; ++r) s += x[(size_t)r * d + p] * x[(size_t)r * d + q];
            C[(size_t)p * d + q] = C[(size_t)q * d + p] = s;
        }
    jacobi(C, d, V);
    int ax[2] = {0, 0};  // the two largest eigenvalues (the first column on ties)
    for (int k = 1; k < d; ++k)
        if (C[(size_t)k * d + k] > C[(size_t)ax[0] * d + ax[0]]) ax[0] = k;
    ax[1] = ax[0] == 0 ? 1 : 0;
    for (int k = 0; k < d; ++k)
        if (k != ax[0] && C[(size_t)k * d + k] > C[(size_t)ax[1] * d + ax[1]]) ax[1] = k;
    std::vector<double> w((size_t)2 * d);
    for (int c = 0; c < 2; ++c) {
        int big = 0;
        for (int j = 1; j < d; ++j)
            if (std::fabs(V[(size_t)j * d + ax[c]]) > std::fabs(V[(size_t)big * d + ax[c]])) big = j;
        const double sg = V[(size_t)big * d + ax[c]] < 0 ? -1.0 : 1.0;
        for (int j = 0; j < d; ++j) w[(size_t)c * d + j] = V[(size_t)j * d + ax[c]] * sg;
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
