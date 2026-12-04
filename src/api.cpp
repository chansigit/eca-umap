// The whole layout, as umap-learn 0.6's simplicial_set_embedding with init="recursive" and optimizer="adam":
// prune weak edges, recursive initialization, isotropic rescale, Adam layout; nodes without edges become NaN.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>

#include "eca_umap.hpp"

namespace eu {

bool verbose() {
    static const bool v = [] {
        const char* e = std::getenv("ECA_UMAP_VERBOSE");
        return e && *e && *e != '0';
    }();
    return v;
}

Clock clock_now() {
    return {std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
            (double)std::clock() / CLOCKS_PER_SEC};
}

void report(const char* what, const Clock& since) {
    const Clock t = clock_now();
    std::fprintf(stderr, "eca-umap: %s %.3fs (cpu %.3fs)\n", what, t.wall - since.wall, t.cpu - since.cpu);
}

void umap(i64 n, const i64* ptr, const i32* idx, const float* w, const float* anchor, const i64* sample, i64 m,
          const UmapParams& p, float* out) {
    const bool vb = verbose();
    Clock t0 = clock_now();
    const int E_default = n <= 10000 ? 500 : 200;
    const int E = p.n_epochs > 0 ? p.n_epochs : E_default;
    // edges below w_max / n_epochs never fire; umap-learn drops them before the initialization too
    float wmax = 0.0f;
    for (i64 e = 0; e < ptr[n]; ++e) wmax = std::max(wmax, w[e]);
    const float thr = wmax / (float)(E > 10 ? E : E_default);
    Csr g;
    g.n = n;
    g.ptr.assign(n + 1, 0);
    std::vector<char> isolated(n, 1);
    for (i64 i = 0; i < n; ++i) {
        i64 c = 0;
        for (i64 e = ptr[i]; e < ptr[i + 1]; ++e) {
            if (w[e] != 0.0f) isolated[i] = 0;
            c += !(w[e] < thr) && w[e] != 0.0f;
        }
        g.ptr[i + 1] = g.ptr[i] + c;
    }
    g.idx.resize(g.ptr[n]);
    g.w.resize(g.ptr[n]);
    for (i64 i = 0, o = 0; i < n; ++i)
        for (i64 e = ptr[i]; e < ptr[i + 1]; ++e)
            if (!(w[e] < thr) && w[e] != 0.0f) { g.idx[o] = idx[e]; g.w[o++] = w[e]; }

    if (vb) report("prune", t0);
    Clock t1 = clock_now();
    InitParams ip;
    ip.a = p.a;
    ip.b = p.b;
    ip.seed = mix64(p.seed ^ 0x696e6974ULL);
    ip.threads = p.threads;
    ip.kernel = p.kernel;
    std::vector<i64> smp(sample, sample + (sample ? m : 0));
    std::vector<float> xy = recursive_init(g, anchor, smp, ip);
    if (vb) report("initialization", t1);

    // isotropic rescale to a robust span of log10(n) * 3 * log2(gamma + 1)
    {
        double mean[2] = {0, 0};
        for (i64 i = 0; i < n; ++i) { mean[0] += xy[2 * i]; mean[1] += xy[2 * i + 1]; }
        const float m0 = (float)(mean[0] / (double)n), m1 = (float)(mean[1] / (double)n);
        for (i64 i = 0; i < n; ++i) { xy[2 * i] -= m0; xy[2 * i + 1] -= m1; }
        double sp[2];
        std::vector<double> v(n);
        for (int d = 0; d < 2; ++d) {
            for (i64 i = 0; i < n; ++i) v[i] = xy[2 * i + d];
            auto q = [&](double qq) {
                const double pos = qq * (double)(n - 1);
                const size_t lo = (size_t)std::floor(pos);
                std::nth_element(v.begin(), v.begin() + lo, v.end());
                const double a = v[lo];
                const double b = lo + 1 < (size_t)n ? *std::min_element(v.begin() + lo + 1, v.end()) : a;
                const double t = pos - (double)lo, dd = b - a;
                return t >= 0.5 ? b - dd * (1.0 - t) : a + dd * t;
            };
            const double hi = q(0.95), lo = q(0.05);
            sp[d] = hi - lo;
            if (sp[d] == 0.0) sp[d] = 1.0;
        }
        const double target = std::log10((double)n) * 3.0 * std::log2(p.gamma + 1.0);
        const float k = (float)(target / std::exp(0.5 * (std::log(sp[0]) + std::log(sp[1]))));
        for (i64 i = 0; i < 2 * n; ++i) xy[i] *= k;
    }

    LayoutParams lp;
    lp.a = p.a;
    lp.b = p.b;
    lp.gamma = p.gamma;
    lp.alpha0 = p.alpha0;
    lp.n_epochs = E;
    lp.nsr = p.nsr;
    lp.nsel = p.nsel;
    lp.good_init = true;
    lp.seed = mix64(p.seed ^ 0x6d61696eULL);
    lp.threads = p.threads;
    lp.kernel = p.kernel;
    t1 = clock_now();
    optimize_layout(g, xy.data(), lp);
    if (vb) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "layout of %lld nodes, %lld edges, %d epochs", (long long)n,
                      (long long)g.nnz(), E);
        report(buf, t1);
        report("total", t0);
    }

    for (i64 i = 0; i < n; ++i) {
        out[2 * i] = isolated[i] ? NAN : xy[2 * i];
        out[2 * i + 1] = isolated[i] ? NAN : xy[2 * i + 1];
    }
}

}  // namespace eu
