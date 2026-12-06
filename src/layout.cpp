// The Adam layout optimizer of umap-learn 0.6 (optimize_layout_euclidean, optimizer="adam"): the epoch loop,
// learning-rate schedule, hard-negative windows in a random projection order and their adaptive scale. The epoch
// itself runs in a kernel: the optimized one of this CPU (kernel.cpp) or the reference port below (tests).
#include "eca_umap.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <new>
#include <memory>
#include <numeric>
#include <stdexcept>

namespace eu {

EpochScratch::EpochScratch(int threads, i64 max_degree, i64 max_neg) {
    // room for a block of up to 16 padding lanes after the data (the kernels' vector width is 4 or 8)
    d = (max_degree + 16 + 15) & ~(i64)15;
    c = d + ((max_neg + 16 + 15) & ~(i64)15);
    const size_t bytes = 4 * (size_t)(3 * d + 2 * c);
    blocks.assign(std::max(threads, 1), nullptr);
    for (float*& b : blocks) {
        b = (float*)std::aligned_alloc(64, bytes);
        if (!b) {
            for (float* x : blocks) std::free(x);
            blocks.clear();
            throw std::bad_alloc();
        }
    }
}

EpochScratch::~EpochScratch() {
    for (float* b : blocks) std::free(b);
    blocks.clear();
}

std::vector<double> alpha_schedule(int E, double alpha0, bool good) {
    std::vector<double> s(E);
    const int W = good ? (int)std::min(100.0, E / 8.0) : (int)std::min(E / 2.0, 100.0);
    const double c0 = good ? 0.5 * alpha0 - 0.1 : 2.0 * alpha0 - 0.1;
    for (int n = 0; n < E; ++n) {
        if (n < W) {
            const double t = 1.0 - (double)n / (double)W;
            s[n] = c0 * (t * t) + 0.1;
        } else {
            s[n] = 0.15 * (1.0 - (double)(n - W) / (double)(E - W)) + 0.05;
        }
    }
    return s;
}

namespace {

constexpr i64 SMALL = 1024;  // layouts of at most this many nodes use umap-learn's small kernel

// umap-learn's make_epochs_per_sample
std::vector<double> epochs_per_sample(const float* w, i64 nnz, int E) {
    std::vector<double> eps(nnz, -1.0);
    const float wmax = *std::max_element(w, w + nnz);
    for (i64 e = 0; e < nnz; ++e) {
        const float ns = (float)E * (w[e] / wmax);
        if (ns > 0.0f) eps[e] = (double)E / (double)ns;
    }
    return eps;
}

// Nodes in the order of a random 1D projection, for hard negatives. The order only has to be right to within
// a small fraction of the negative window, so nodes are bucketed by projection (stable counting sort, fixed
// chunks: the result does not depend on the thread count).
struct Projection {
    std::vector<i32> order, rank;
    std::vector<float> sorted;  // coordinates in projection order
    std::vector<float> key;
    std::vector<i32> bucket;
    std::vector<i32> counts;  // per chunk and bucket: the count, then the chunk's first rank inside the bucket
    std::vector<i32> base;    // per bucket: the total, then the bucket's first rank
};

// order: also P.order (node at each rank), which only force_ratio and the test hook read; a random write per
// node fewer in the other epochs
void project(const float* xy, i64 n, double theta, Projection& P, int threads, bool order) {
    const float c = (float)std::cos(theta), s = (float)std::sin(theta);
    P.order.resize(n);
    P.rank.resize(n);
    P.sorted.resize(2 * n);
    P.key.resize(n);
    P.bucket.resize(n);
    float kmin = INFINITY, kmax = -INFINITY;
#pragma omp parallel for schedule(static) reduction(min : kmin) reduction(max : kmax) num_threads(threads) \
    if (threads > 1 && n > 4096)
    for (i64 i = 0; i < n; ++i) {
        const float k = xy[2 * i] * c + xy[2 * i + 1] * s;
        P.key[i] = k;
        kmin = std::min(kmin, k);
        kmax = std::max(kmax, k);
    }
    const i64 B = std::min<i64>(16384, std::max<i64>(16, n / 8));
    const float scale = kmax > kmin ? (float)B / (kmax - kmin) : 0.0f;
    // chunks of the counting sort; being a stable sort, its result does not depend on them
    const i64 CH = std::min<i64>(32768, std::max<i64>(4096, (n + 2 * threads - 1) / (2 * threads)));
    const i64 nch = (n + CH - 1) / CH;
    // Counts and ranks are below n <= 2^31 - 1 (int32 node ids). The counters are zeroed by each chunk's own thread
    // and ranked in parallel: a serial memset of nch x B counters and a walk across the chunks' rows for every
    // bucket (a stride of B entries, a page per step) cost a growing share of each epoch above 200,000 nodes as the
    // threads, so the chunks, grow (docs/experiments.md). The ranks are the same integers.
    P.counts.resize(nch * B);
    P.base.resize(B);
    const bool par = threads > 1 && n > 4096;
#pragma omp parallel for schedule(static) num_threads(threads) if (par)
    for (i64 ch = 0; ch < nch; ++ch) {
        i32* cnt = &P.counts[ch * B];
        std::fill(cnt, cnt + B, 0);
        for (i64 i = ch * CH; i < std::min(n, (ch + 1) * CH); ++i) {
            i64 b = (i64)((P.key[i] - kmin) * scale);
            b = b < 0 ? 0 : (b >= B ? B - 1 : b);
            P.bucket[i] = (i32)b;
            ++cnt[b];
        }
    }
    // a stable sort: bucket by bucket, inside a bucket chunk by chunk. Blocks of buckets in parallel, each walking
    // the chunks' rows over its own buckets (each chunk's offset inside the bucket, and the bucket's total)...
    const i64 BB = 512, nbb = (B + BB - 1) / BB;
#pragma omp parallel for schedule(static) num_threads(threads) if (par)
    for (i64 k = 0; k < nbb; ++k) {
        const i64 b0 = k * BB, b1 = std::min(B, b0 + BB);
        i32* tot = P.base.data();
        std::fill(tot + b0, tot + b1, 0);
        for (i64 ch = 0; ch < nch; ++ch) {
            i32* c = &P.counts[ch * B];
            for (i64 b = b0; b < b1; ++b) {
                const i32 t = c[b];
                c[b] = tot[b];
                tot[b] += t;
            }
        }
    }
    // ...then the buckets' first ranks, in order
    i32 run = 0;
    for (i64 b = 0; b < B; ++b) {
        const i32 t = P.base[b];
        P.base[b] = run;
        run += t;
    }
#pragma omp parallel for schedule(static) num_threads(threads) if (par)
    for (i64 ch = 0; ch < nch; ++ch) {
        i32* off = &P.counts[ch * B];
        const i32* base = P.base.data();
        for (i64 i = ch * CH; i < std::min(n, (ch + 1) * CH); ++i) {
            const i32 bk = P.bucket[i];
            const i64 r = (i64)base[bk] + off[bk]++;
            if (order) P.order[r] = (i32)i;
            P.rank[i] = (i32)r;
            P.sorted[2 * r] = xy[2 * i];
            P.sorted[2 * r + 1] = xy[2 * i + 1];
        }
    }
}

}  // namespace

void projection_order(const float* xy, i64 n, double theta, int threads, i32* order) {
    Projection P;
    project(xy, n, theta, P, threads, true);
    std::copy(P.order.begin(), P.order.end(), order);
}

namespace {

double quantile(std::vector<double> v, double q) {
    const size_t n = v.size();
    const double pos = q * (double)(n - 1);
    const size_t lo = (size_t)std::floor(pos);
    std::nth_element(v.begin(), v.begin() + lo, v.end());
    const double a = v[lo];
    const double b = lo + 1 < n ? *std::min_element(v.begin() + lo + 1, v.end()) : a;
    const double t = pos - (double)lo, d = b - a;
    return t >= 0.5 ? b - d * (1.0 - t) : a + d * t;
}

// umap-learn's _sample_negative_force_ratio: for 128 random sources, the norm of the summed repulsion from 5
// global negatives over that from 5 negatives in the source's window; a trimmed geometric mean of the ratios.
double force_ratio(const float* xy, const Projection& P, i64 n, i64 R, double a, double b, double gamma, u64 salt) {
    const i64 S = std::min<i64>(128, n);
    auto pick = [](u64 h, i64 range) { return (i64)(((unsigned __int128)h * (u64)range) >> 64); };
    auto force = [&](i32 src, i32 cand, double f[2]) {
        const i64 s2 = 2 * (i64)src, c2 = 2 * (i64)cand;
        const double d0 = (double)(xy[s2] - xy[c2]), d1 = (double)(xy[s2 + 1] - xy[c2 + 1]);
        const double d2 = (double)((float)d0 * (float)d0 + (float)d1 * (float)d1);
        const double coef = 2.0 * gamma * b / ((0.001 + d2) * (a * std::pow(d2, b) + 1.0));
        const double gn = coef * std::sqrt(d2);
        const double clip = gn > 0.0 ? gamma * std::tanh(gn / gamma) / gn : 1.0;
        f[0] += coef * d0 * clip;
        f[1] += coef * d1 * clip;
    };
    std::vector<double> lr;
    for (i64 s = 0; s < S; ++s) {
        const u64 h = mix64(salt + 0x9e3779b97f4a7c15ULL * (u64)(s + 1));
        const i64 sr = pick(h, n);
        const i32 src = P.order[sr];
        i64 start = sr - R / 2;
        start = start < 0 ? 0 : (start > n - R ? n - R : start);
        double g[2] = {0, 0}, l[2] = {0, 0};
        for (int t = 0; t < 5; ++t) {
            force(src, P.order[pick(mix64(h ^ (0x51ed27ULL * (u64)(t + 1))), n)], g);
            force(src, P.order[start + pick(mix64(h ^ (0xa24baedULL * (u64)(t + 1))), R)], l);
        }
        const double gn = std::hypot(g[0], g[1]), ln = std::hypot(l[0], l[1]);
        if (gn > 0.0 && ln > 0.0) lr.push_back(std::log(gn) - std::log(ln));
    }
    if (lr.empty()) return 1.0;
    const double lo = quantile(lr, 0.1), hi = quantile(lr, 0.9);
    double m = 0.0;
    for (double v : lr) m += std::min(std::max(v, lo), hi);
    return std::exp(m / (double)lr.size());
}

struct RefState {
    std::vector<double> next_s, eps, next_n, eps_n;
    std::vector<float> upd;
};

// Line-by-line port of umap-learn's optimize_(small_)layout_euclidean_single_epoch_adam: per-edge counters,
// coefficients in float64 like numba's mixed float32/float64 arithmetic, then the lazy Adam step. Negatives are
// the same hashes the optimized kernel draws.
void reference_epoch(const EpochArgs& A, float* xy, RefState& R, double a, double b, double gamma, double rep_scale,
                     bool small, bool closed) {
    const i64 n = A.n;
    const double gcap = std::min(gamma, 16.0);
#pragma omp parallel for schedule(dynamic, 256) num_threads(A.threads) if (A.threads > 1)
    for (i64 i = 0; i < n; ++i) {
        const float c0 = xy[2 * i], c1 = xy[2 * i + 1];
        const u32 rs = row_salt(A.salt, i);
        u32 q = 0;
        i64 start = 0;
        if (A.rank) {
            start = (i64)A.rank[i] - (i64)(A.neg_range / 2);
            start = start < 0 ? 0 : (start > n - (i64)A.neg_range ? n - (i64)A.neg_range : start);
        }
        float u0 = 0.0f, u1 = 0.0f;
        for (i64 e = A.ptr[i]; e < A.ptr[i + 1]; ++e) {
            int nneg;
            if (closed) {  // the optimized kernel's schedule, to compare the two kernels' arithmetic alone
                const float rr = A.r[e];
                const int k = fire_count(rr, A.epoch);
                if (k <= fire_count(rr, A.epoch - 1)) continue;
                nneg = negatives_closed(rr, rr * A.c_neg, A.epoch, k);
            } else {
                if (!(R.next_s[e] <= (double)A.epoch)) continue;
                R.next_s[e] += R.eps[e];
                nneg = (int)(((double)A.epoch - R.next_n[e]) / R.eps_n[e]);
                R.next_n[e] += nneg * R.eps_n[e];
            }
            const i32 j = A.idx[e];
            const float d0 = c0 - xy[2 * (i64)j], d1 = c1 - xy[2 * (i64)j + 1];
            const float s = d0 * d0 + d1 * d1;
            if (s > 0.0f) {
                float gc = (float)(-2.0 * a * b * std::pow((double)s, b - 1.0));
                gc = (float)((double)gc / (a * std::pow((double)s, b) + 1.0));
                if (small) {
                    u0 += 0.5f * gc * d0;
                    u1 += 0.5f * gc * d1;
                } else {
                    u0 += gc * d0;
                    u1 += gc * d1;
                }
            }
            for (int p = 0; p < nneg; ++p) {
                const u32 h = neg_hash(rs, q++);
                float o0, o1;
                if (A.rank) {
                    const i64 k = start + below(h, A.neg_range);
                    o0 = A.neg_xy[2 * k];
                    o1 = A.neg_xy[2 * k + 1];
                } else {
                    const i64 k = below(h, (u32)n);
                    o0 = xy[2 * k];
                    o1 = xy[2 * k + 1];
                }
                const float e0 = c0 - o0, e1 = c1 - o1;
                const float s2 = e0 * e0 + e1 * e1;
                if (!(s2 > 0.0f)) continue;
                float gc = (float)((small ? 1.0 : rep_scale) * 2.0 * gamma * b);
                gc = (float)((double)gc / ((0.001 + (double)s2) * (a * std::pow((double)s2, b) + 1.0)));
                if (gc > 0.0f) {
                    const float gn = std::sqrt(gc * gc * s2);
                    const double sc = gcap * std::tanh((double)gn / gamma) / (double)gn;
                    u0 = (float)((double)u0 + (double)(gc * e0) * sc);
                    u1 = (float)((double)u1 + (double)(gc * e1) * sc);
                }
            }
        }
        R.upd[2 * i] = u0;
        R.upd[2 * i + 1] = u1;
    }
    const double b1 = A.b1, b2 = A.b2;
    const double c1 = 1.0 - std::pow(b1, A.epoch + 1), c2 = 1.0 - std::pow(b2, A.epoch + 1);
    for (i64 i = 0; i < 2 * n; ++i) {
        const float u = R.upd[i];
        if (u == 0.0f) continue;
        float& m = A.mv[4 * (i / 2) + (i & 1)];
        float& v = A.mv[4 * (i / 2) + 2 + (i & 1)];
        m = (float)(b1 * m + (1.0 - b1) * u);
        v = (float)(b2 * v + (1.0 - b2) * (double)(u * u));
        const double me = m / c1, ve = v / c2;
        xy[i] = (float)((double)xy[i] + (double)A.alpha * me / (std::sqrt(ve) + 1e-4));
        R.upd[i] = 0.0f;
    }
}

}  // namespace

void schedule_totals(const float* w, i64 nnz, int E, int nsr, bool counters, i32* fires, i32* negs) {
    if (counters) {
        const auto eps = epochs_per_sample(w, nnz, E);
        for (i64 e = 0; e < nnz; ++e) {
            double ns = eps[e], en = eps[e] / nsr;
            en *= 1.5;
            double nn = en;
            int f = 0, g = 0;
            for (int n = 1; n < E; ++n) {
                if (!(ns <= (double)n)) continue;
                ++f;
                ns += eps[e];
                const int k = (int)(((double)n - nn) / en);
                g += k;
                nn += k * en;
            }
            fires[e] = f;
            negs[e] = g;
        }
        return;
    }
    const float wmax = *std::max_element(w, w + nnz);
    const float c = (float)(nsr / 1.5);
    for (i64 e = 0; e < nnz; ++e) {
        const float r = w[e] / wmax, rc = r * c;
        int f = 0, g = 0;
        for (int n = 1; n < E; ++n) {
            const int k = fire_count(r, n);
            if (k <= fire_count(r, n - 1)) continue;
            ++f;
            g += negatives_closed(r, rc, n, k);
        }
        fires[e] = f;
        negs[e] = g;
    }
}

void optimize_layout(const Csr& g, float* xy, const LayoutParams& p) {
    const i64 n = g.n, nnz = g.nnz();
    const int E = p.n_epochs;
    if (n == 0 || nnz == 0 || E < 2) return;  // epoch 0 never fires an edge
    if (p.device == 1) return gpu_optimize_layout(g, xy, p);
    if (n > INT32_MAX) throw std::overflow_error("eca-umap: at most 2^31 - 1 nodes");  // int32 ids and ranks
    const float wmax = *std::max_element(g.w.begin(), g.w.end());
    std::vector<float> rbuf;
    const float* r = g.w.data();
    if (wmax != 1.0f) {
        rbuf.resize(nnz);
        for (i64 e = 0; e < nnz; ++e) rbuf[e] = g.w[e] / wmax;
        r = rbuf.data();
    }
    i64 maxdeg = 0;
    for (i64 i = 0; i < n; ++i) maxdeg = std::max<i64>(maxdeg, g.ptr[i + 1] - g.ptr[i]);
    // a row's negatives in one epoch are at most this many (the kernels' buffers); far below INT_MAX, so the
    // kernels count them in int
    const float c_neg = (float)(p.nsr / 1.5);
    const i64 max_neg = maxdeg * ((i64)std::ceil(2.0f * c_neg) + 2) + 16;
    if (maxdeg > INT_MAX / 4 || max_neg > INT_MAX / 4)
        throw std::overflow_error("eca-umap: a node's degree times negative_sample_rate is too large");
    const int threads = std::max(p.threads, 1);

    const bool small = n <= SMALL;
    const i64 R = p.nsel;
    const bool window = !small && R < n;  // hard negatives
    const i64 Reff = std::min<i64>(n, std::max<i64>(200, R));
    double scale = std::pow((double)std::min(R, n) / (double)n, 0.75);
    const double prior = scale;
    double ratio_anchor = -1.0;
    const auto alpha = alpha_schedule(E, p.alpha0, p.good_init);
    const float b1 = 0.9f, b2 = 0.99f;

    std::vector<float> mv(4 * (size_t)n, 0.0f), other;
    Projection P;
    // kernel 1: the line-by-line port with umap-learn's per-edge counters; 2: the port on the closed-form schedule
    const bool port = p.kernel == 1 || p.kernel == 2;
    RefState RS;
    if (p.kernel == 1) {
        RS.eps = epochs_per_sample(g.w.data(), nnz, E);
        RS.next_s = RS.eps;
        RS.eps_n.resize(nnz);
        for (i64 e = 0; e < nnz; ++e) RS.eps_n[e] = RS.eps[e] / p.nsr * 1.5;
        RS.next_n = RS.eps_n;
    }
    if (port) RS.upd.assign(2 * (size_t)n, 0.0f);
    else other.resize(2 * (size_t)n);
    const EpochFn kernel = port ? nullptr : epoch_kernel();
    // the kernels' per-thread buffers, for every thread a team of this call can have (team(), api.cpp's Pin)
    std::unique_ptr<EpochScratch> scratch;
    if (!port) scratch.reset(new EpochScratch(std::max(threads, pinned_team), maxdeg, max_neg));
    float* cur = xy;
    float* nxt = other.data();

    for (int ep = 1; ep < E; ++ep) {
        poll_interrupt();  // Ctrl-C (api.cpp)
        const u64 es = mix64(p.seed + 0x9e3779b97f4a7c15ULL * (u64)ep);
        const bool ratio = window && p.adapt && ep >= 10 && ep <= E / 2 && ep % 10 == 0;
        if (window) project(cur, n, 2.0 * M_PI * unit01(es), P, threads, ratio);
        if (ratio) {
            const double fr = force_ratio(cur, P, n, Reff, p.a, p.b, p.gamma, mix64(es ^ 0xada9ULL));
            if (ratio_anchor < 0.0) {
                ratio_anchor = scale / fr;
            } else {
                const double raw = std::min(std::max(ratio_anchor * fr, 0.5 * prior), 2.0 * prior);
                const double lc = std::min(std::max(std::log(raw / scale), std::log(0.9)), std::log(1.1));
                scale *= std::exp(0.1 * lc);
            }
        }
        EpochArgs A;
        A.n = n;
        A.ptr = g.ptr.data();
        A.idx = g.idx.data();
        A.r = r;
        A.xy = cur;
        A.xy_out = nxt;
        A.mv = mv.data();
        A.neg_xy = window ? P.sorted.data() : cur;
        A.rank = window ? P.rank.data() : nullptr;
        A.neg_range = (u32)(window ? Reff : n);
        A.salt = (u32)(es >> 32);
        A.epoch = ep;
        A.c_neg = c_neg;
        A.a = (float)p.a;
        A.b = (float)p.b;
        A.attr_scale = small ? 0.5f : 1.0f;
        A.rep_k = (float)((small ? 1.0 : scale) * 2.0 * p.gamma * p.b);
        A.inv_gamma = (float)(1.0 / p.gamma);
        A.gcap = (float)std::min(p.gamma, 16.0);
        A.alpha = (float)alpha[ep];
        A.b1 = b1;
        A.b2 = b2;
        A.inv_bc1 = (float)(1.0 / (1.0 - std::pow((double)b1, ep + 1)));
        A.inv_bc2 = (float)(1.0 / (1.0 - std::pow((double)b2, ep + 1)));
        A.max_degree = (int)maxdeg;
        A.max_neg = max_neg;
        A.scratch = scratch.get();
        A.threads = threads;
        if (port) {
            reference_epoch(A, cur, RS, p.a, p.b, p.gamma, scale, small, p.kernel == 2);
        } else {
            kernel(A);
            std::swap(cur, nxt);
        }
    }
    if (cur != xy) std::copy(cur, cur + 2 * n, xy);
}

}  // namespace eu
