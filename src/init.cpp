// Recursive initialization (umap-learn 0.6 label_prop.recursive_init, default settings): coarsen the graph by label
// propagation from high-degree hubs into about a quarter as many parts, recursively, until it has at most 1024
// nodes; place that from a PCA anchor; lay each coarse level out with a short Adam run; expand back, centre and
// rotate onto the anchor.
#include "eca_umap.hpp"

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <numeric>

namespace eu {

namespace {

constexpr i64 BASE_THRESHOLD = 1024;
constexpr int N_ITER = 100;
constexpr double SHARE = 0.1;

// numpy.quantile(..., method="linear") of v (v is reordered)
double quantile(std::vector<double>& v, double q) {
    const size_t n = v.size();
    const double pos = q * (double)(n - 1);
    const size_t lo = (size_t)std::floor(pos);
    std::nth_element(v.begin(), v.begin() + lo, v.end());
    const double a = v[lo];
    const double b = lo + 1 < n ? *std::min_element(v.begin() + lo + 1, v.end()) : a;
    const double t = pos - (double)lo, d = b - a;
    return t >= 0.5 ? b - d * (1.0 - t) : a + d * t;
}

// q95 - q05 of each coordinate
void spreads(const float* xy, i64 n, double out[2]) {
    std::vector<double> v(n);
    for (int d = 0; d < 2; ++d) {
        for (i64 i = 0; i < n; ++i) v[i] = xy[2 * i + d];
        double hi = quantile(v, 0.95), lo = quantile(v, 0.05);
        out[d] = hi - lo;
    }
}

void centre(float* xy, i64 n) {
    double m[2] = {0, 0};
    for (i64 i = 0; i < n; ++i) { m[0] += xy[2 * i]; m[1] += xy[2 * i + 1]; }
    const float m0 = (float)(m[0] / (double)n), m1 = (float)(m[1] / (double)n);
    for (i64 i = 0; i < n; ++i) { xy[2 * i] -= m0; xy[2 * i + 1] -= m1; }
}

// Nodes of a level that have anchor coordinates: all, or a mask with the position of each in the anchor rows.
struct Sampled {
    bool all = true;
    std::vector<i64> pos;  // anchor row of node i, -1 if not sampled (empty when all)
    i64 at(i64 i) const { return all ? i : pos[i]; }
};

std::vector<float> base_case(const Csr& G, const std::vector<float>& D, const Sampled& S, int depth) {
    const i64 n = G.n;
    std::vector<float> res(2 * n);
    if (S.all) {
        std::copy(D.begin(), D.begin() + 2 * n, res.begin());
    } else {
        const i64 m = (i64)D.size() / 2;
        double f[2] = {0, 0};
        for (i64 k = 0; k < m; ++k) { f[0] += D[2 * k]; f[1] += D[2 * k + 1]; }
        const float f0 = (float)(f[0] / (double)m), f1 = (float)(f[1] / (double)m);
        for (i64 i = 0; i < n; ++i) {
            const i64 k = S.pos[i];
            if (k >= 0) { res[2 * i] = D[2 * k]; res[2 * i + 1] = D[2 * k + 1]; }
        }
        for (i64 i = 0; i < n; ++i) {
            if (S.pos[i] >= 0) continue;
            float tw = 0.0f, s0 = 0.0f, s1 = 0.0f;
            for (i64 e = G.ptr[i]; e < G.ptr[i + 1]; ++e) {
                const i64 k = S.pos[G.idx[e]];
                if (k < 0) continue;
                tw += G.w[e];
                s0 += G.w[e] * D[2 * k];
                s1 += G.w[e] * D[2 * k + 1];
            }
            if (tw > 0.0f) { res[2 * i] = s0 / tw; res[2 * i + 1] = s1 / tw; }
            else { res[2 * i] = f0; res[2 * i + 1] = f1; }
        }
    }
    const double scale = std::log10((double)n) * 3.0 * std::log2((double)depth + 1.0);
    centre(res.data(), n);
    double sp[2];
    spreads(res.data(), n, sp);
    for (int d = 0; d < 2; ++d) {
        if (sp[d] == 0.0) sp[d] = 1.0;
        const double k = scale / sp[d];
        for (i64 i = 0; i < n; ++i) res[2 * i + d] = (float)((double)res[2 * i + d] * k);
    }
    return res;
}

// Summed weights between parts, S = R^T W R, rows sorted. Sums of float32 weights in float64 are exact here
// (weights are multiples of 2^-33 after pruning and totals stay far below 2^20), so the order does not matter.
template <class W>
CsrD summed(const std::vector<i64>& wptr, const std::vector<i32>& widx, const std::vector<W>& ww,
            const std::vector<i32>& lab, i64 parts, const std::vector<i64>& pptr, const std::vector<i32>& members,
            int threads) {
    CsrD S;
    S.n = parts;
    S.ptr.assign(parts + 1, 0);
    std::vector<i64> len(parts);
    for (int pass = 0; pass < 2; ++pass) {
#pragma omp parallel num_threads(threads) if (threads > 1)
        {
            std::vector<double> acc(parts, 0.0);
            std::vector<i32> touched;
#pragma omp for schedule(dynamic, 64)
            for (i64 P = 0; P < parts; ++P) {
                touched.clear();
                for (i64 t = pptr[P]; t < pptr[P + 1]; ++t) {
                    const i32 i = members[t];
                    for (i64 e = wptr[i]; e < wptr[i + 1]; ++e) {
                        const i32 Q = lab[widx[e]];
                        if (acc[Q] == 0.0) touched.push_back(Q);
                        acc[Q] += (double)ww[e];
                    }
                }
                if (pass == 0) {
                    len[P] = (i64)touched.size();
                } else {
                    std::sort(touched.begin(), touched.end());
                    i64 o = S.ptr[P];
                    for (i32 Q : touched) { S.idx[o] = Q; S.w[o++] = acc[Q]; }
                }
                for (i32 Q : touched) acc[Q] = 0.0;
            }
        }
        if (pass == 0) {
            for (i64 P = 0; P < parts; ++P) S.ptr[P + 1] = S.ptr[P] + len[P];
            S.idx.resize(S.ptr[parts]);
            S.w.resize(S.ptr[parts]);
        }
    }
    return S;
}

// Layout weights of a level ("transition"): f_PQ = S_PQ / (external weight of P), combined with the fuzzy union
// f_PQ + f_QP - f_PQ f_QP, clipped to [0, 1], as float32. Same float64 operations as umap-learn's scipy ones.
Csr transition(const CsrD& S, int threads) {
    const i64 n = S.n;
    std::vector<double> inv(n);
    for (i64 P = 0; P < n; ++P) {
        double out = 0.0;
        for (i64 e = S.ptr[P]; e < S.ptr[P + 1]; ++e)
            if (S.idx[e] != P) out += S.w[e];
        inv[P] = 1.0 / (out > 0.0 ? out : 1.0);
    }
    Csr T;
    T.n = n;
    T.ptr.assign(n + 1, 0);
    for (i64 P = 0; P < n; ++P) {
        i64 c = 0;
        for (i64 e = S.ptr[P]; e < S.ptr[P + 1]; ++e) c += S.idx[e] != P;
        T.ptr[P + 1] = T.ptr[P] + c;
    }
    T.idx.resize(T.ptr[n]);
    T.w.resize(T.ptr[n]);
#pragma omp parallel for schedule(dynamic, 256) num_threads(threads) if (threads > 1)
    for (i64 P = 0; P < n; ++P) {
        i64 o = T.ptr[P];
        for (i64 e = S.ptr[P]; e < S.ptr[P + 1]; ++e) {
            const i32 Q = S.idx[e];
            if (Q == P) continue;
            // S_QP from row Q
            const i32* b = S.idx.data() + S.ptr[Q];
            const i32* f = std::lower_bound(b, S.idx.data() + S.ptr[Q + 1], (i32)P);
            const double sqp = (f != S.idx.data() + S.ptr[Q + 1] && *f == P) ? S.w[f - S.idx.data()] : 0.0;
            const double d1 = inv[P] * S.w[e];
            const double d2 = inv[Q] * sqp;
            const double s = d1 + d2;
            const double p = d1 * d2;
            double v = s - p;
            v = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
            T.idx[o] = Q;
            T.w[o++] = (float)v;
        }
    }
    return T;
}

}  // namespace

Coarse coarsen(const Csr& G, const CsrD* L, i64 parts, u64 seed, int threads) {
    const i64 n = G.n;
    Coarse C;
    C.parts = parts;
    // weighted degrees: float32 row sums in row order, as scipy's csr sum
    std::vector<float> deg(n);
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (i64 i = 0; i < n; ++i) {
        float s = 0.0f;
        for (i64 e = G.ptr[i]; e < G.ptr[i + 1]; ++e) s += G.w[e];
        deg[i] = s;
    }
    // hubs: the `parts` highest degrees, labelled in ascending (degree, node) order
    std::vector<i32> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    auto cmp = [&](i32 x, i32 y) { return deg[x] < deg[y] || (deg[x] == deg[y] && x < y); };
    std::nth_element(ord.begin(), ord.begin() + (n - parts), ord.end(), cmp);
    std::sort(ord.begin() + (n - parts), ord.end(), cmp);
    std::vector<i32>& lab = C.labels;
    lab.assign(n, -1);
    for (i64 t = 0; t < parts; ++t) lab[ord[n - parts + t]] = (i32)t;
    std::vector<i32>().swap(ord);

    // label propagation, synchronous. A node takes the label holding the most weight among its neighbours (the
    // last such label in neighbour order on ties) if that weight reaches 1 (top level, fuzzy weights) or a share
    // of the node's total (coarse levels, transition weights). Only nodes next to a newly labelled node can change,
    // so only those are re-evaluated; the result equals evaluating every node every iteration.
    const bool top = L == nullptr;
    std::vector<i32> cand, res, next;
    for (i64 i = 0; i < n; ++i)
        if (lab[i] < 0) cand.push_back((i32)i);
    std::vector<char> mark(n, 0);
    i64 unlabelled = (i64)cand.size();
    const i64 unlabelled0 = unlabelled;
    for (int it = 0; it < N_ITER && !cand.empty(); ++it) {
        ++C.iterations;
        res.assign(cand.size(), -1);
#pragma omp parallel num_threads(threads) if (threads > 1 && cand.size() > 4096)
        {
            std::vector<float> vote(parts, 0.0f);
            std::vector<i32> seen;
#pragma omp for schedule(dynamic, 1024)
            for (i64 c = 0; c < (i64)cand.size(); ++c) {
                const i32 i = cand[c];
                seen.clear();
                double total = 0.0;
                for (i64 e = G.ptr[i]; e < G.ptr[i + 1]; ++e) {
                    total += (double)G.w[e];
                    const i32 l = lab[G.idx[e]];
                    if (l < 0) continue;
                    if (vote[l] == 0.0f) seen.push_back(l);
                    vote[l] += G.w[e];
                }
                double best = top ? 1.0 : SHARE * total;
                i32 pick = -1;
                for (i32 l : seen) {
                    const double v = (double)vote[l];
                    if (v > best) { best = v; pick = l; }
                    else if (v == best) pick = l;
                    vote[l] = 0.0f;
                }
                res[c] = pick;
            }
        }
        next.clear();
        i64 newly = 0;
        for (size_t c = 0; c < cand.size(); ++c)
            if (res[c] >= 0) { lab[cand[c]] = res[c]; ++newly; }
        if (newly == 0) break;
        unlabelled -= newly;
        for (size_t c = 0; c < cand.size(); ++c) {
            if (res[c] < 0) continue;
            const i32 i = cand[c];
            for (i64 e = G.ptr[i]; e < G.ptr[i + 1]; ++e) {
                const i32 j = G.idx[e];
                if (lab[j] < 0 && !mark[j]) { mark[j] = 1; next.push_back(j); }
            }
        }
        std::sort(next.begin(), next.end());
        for (i32 j : next) mark[j] = 0;
        cand.swap(next);
    }
    C.propagated = unlabelled0 - unlabelled;

    // leftovers: the first labelled neighbour found by a bounded depth-first walk, else a random part
    {
        std::vector<i32> stack;
        const u32 num_labels = (u32)std::max<i64>(parts, 1);
        for (i64 i = 0; i < n; ++i) {
            if (lab[i] >= 0) continue;
            stack.clear();
            stack.push_back((i32)i);
            bool found = false;
            for (int k = 0; k < 100 && !found && !stack.empty(); ++k) {
                const i32 cur = stack.back();
                stack.pop_back();
                for (i64 e = G.ptr[cur]; e < G.ptr[cur + 1]; ++e) {
                    const i32 j = G.idx[e];
                    if (lab[j] >= 0) { lab[i] = lab[j]; found = true; break; }
                    stack.push_back(j);
                }
            }
            if (found) ++C.outliers;
            else { lab[i] = (i32)below((u32)mix64(seed ^ (u64)i), num_labels); ++C.random; }
        }
    }

    // members of each part, in node order
    std::vector<i64> pptr(parts + 1, 0);
    for (i64 i = 0; i < n; ++i) ++pptr[lab[i] + 1];
    for (i64 P = 0; P < parts; ++P) pptr[P + 1] += pptr[P];
    std::vector<i32> members(n);
    {
        std::vector<i64> pos(pptr.begin(), pptr.end() - 1);
        for (i64 i = 0; i < n; ++i) members[pos[lab[i]]++] = (i32)i;
    }
    C.S = top ? summed(G.ptr, G.idx, G.w, lab, parts, pptr, members, threads)
              : summed(L->ptr, L->idx, L->w, lab, parts, pptr, members, threads);
    C.T = transition(C.S, threads);
    return C;
}

void expand(const Csr& G, const i32* lab, const float* Y, double* out, int threads) {
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (i64 i = 0; i < G.n; ++i) {
        double tw = 0.0, s0 = 0.0, s1 = 0.0;
        for (i64 e = G.ptr[i]; e < G.ptr[i + 1]; ++e) {
            const double w = G.w[e];
            const i32 l = lab[G.idx[e]];
            tw += w;
            s0 += w * (double)Y[2 * l];
            s1 += w * (double)Y[2 * l + 1];
        }
        if (tw > 0.0) { s0 /= tw; s1 /= tw; }
        const i32 o = lab[i];
        out[2 * i] = 0.5 * (s0 + (double)Y[2 * o]);
        out[2 * i + 1] = 0.5 * (s1 + (double)Y[2 * o + 1]);
    }
}

// The rotation (no reflection) taking centred xy closest to the centred anchor; x_new = x @ rot. In 2D the
// orthogonal Procrustes problem has the closed form angle atan2(C10 - C01, C00 + C11), C = xy^T anchor.
void procrustes(const float* D, const float* X, i64 m, float rot[4]) {
    double m1[2] = {0, 0}, m2[2] = {0, 0};
    for (i64 i = 0; i < m; ++i)
        for (int d = 0; d < 2; ++d) { m1[d] += D[2 * i + d]; m2[d] += X[2 * i + d]; }
    for (int d = 0; d < 2; ++d) { m1[d] /= (double)m; m2[d] /= (double)m; }
    double c[2][2] = {{0, 0}, {0, 0}}, s1 = 0, s2 = 0;
    for (i64 i = 0; i < m; ++i) {
        const double a0 = D[2 * i] - m1[0], a1 = D[2 * i + 1] - m1[1];
        const double x0 = X[2 * i] - m2[0], x1 = X[2 * i + 1] - m2[1];
        c[0][0] += x0 * a0; c[0][1] += x0 * a1; c[1][0] += x1 * a0; c[1][1] += x1 * a1;
        s1 += a0 * a0 + a1 * a1;
        s2 += x0 * x0 + x1 * x1;
    }
    double th = 0.0;
    if (s1 > 0.0 && s2 > 0.0) th = std::atan2(c[1][0] - c[0][1], c[0][0] + c[1][1]);
    const double co = std::cos(th), si = std::sin(th);
    rot[0] = (float)co; rot[1] = (float)-si; rot[2] = (float)si; rot[3] = (float)co;
}

namespace {

std::vector<float> level(const Csr& G, CsrD&& L, bool top, const std::vector<float>& D, const Sampled& S,
                         double a, double b, i64 approx, int epochs, int depth, const InitParams& p) {
    const i64 n = G.n;
    if (n <= BASE_THRESHOLD) return base_case(G, D, S, depth);
    i64 parts = approx >= 0 ? approx : std::max<i64>(BASE_THRESHOLD, n / 4);
    parts = std::min<i64>(parts, n / 2);
    if (parts < 2) parts = 2;
    const u64 lseed = mix64(p.seed ^ (0x1000193ULL * (u64)depth));
    const bool vb = verbose();
    char buf[128];
    Clock t = clock_now();
    Coarse C = coarsen(G, top ? nullptr : &L, parts, lseed, p.threads);
    L = CsrD();  // the level above's sums are not needed any more
    if (vb) {
        std::snprintf(buf, sizeof buf, "level %d: coarsen %lld nodes (%lld edges) into %lld parts", depth,
                      (long long)n, (long long)G.nnz(), (long long)parts);
        report(buf, t);
    }

    // anchor of each part: the mean of its sampled members' anchors (parts without one stay unsampled)
    Sampled S2;
    std::vector<float> D2;
    {
        std::vector<i64> cnt(parts, 0);
        std::vector<double> acc(2 * parts, 0.0);
        for (i64 i = 0; i < n; ++i) {
            const i64 k = S.at(i);
            if (k >= 0) ++cnt[C.labels[i]];
        }
        std::vector<double> inv(parts);
        for (i64 P = 0; P < parts; ++P) inv[P] = cnt[P] ? 1.0 / (double)cnt[P] : 0.0;
        for (i64 i = 0; i < n; ++i) {
            const i64 k = S.at(i);
            if (k < 0) continue;
            const i32 P = C.labels[i];
            acc[2 * P] += inv[P] * (double)D[2 * k];
            acc[2 * P + 1] += inv[P] * (double)D[2 * k + 1];
        }
        S2.all = std::all_of(cnt.begin(), cnt.end(), [](i64 c) { return c > 0; });
        if (!S2.all) S2.pos.assign(parts, -1);
        for (i64 P = 0; P < parts; ++P) {
            if (!cnt[P]) continue;
            if (!S2.all) S2.pos[P] = (i64)D2.size() / 2;
            D2.push_back((float)acc[2 * P]);
            D2.push_back((float)acc[2 * P + 1]);
        }
    }
    std::vector<float> Y = level(C.T, std::move(C.S), false, D2, S2, std::pow(a, 0.25), std::pow(b, 0.25),
                                 parts / 4, (int)((double)epochs * std::sqrt(2.0)), depth + 1, p);
    std::vector<float>().swap(D2);

    LayoutParams lp;
    lp.a = a;
    lp.b = b;
    lp.gamma = 4.0;
    lp.alpha0 = 0.5;
    lp.n_epochs = epochs;
    lp.nsr = 1;
    lp.nsel = std::min<i64>(parts, std::max<i64>(1, (i64)std::nearbyint(0.5 * (double)parts)));
    lp.good_init = parts / 4 > BASE_THRESHOLD;
    lp.seed = mix64(lseed ^ 0x6c61796f7574ULL);
    lp.threads = p.threads;
    lp.kernel = p.kernel;
    t = clock_now();
    optimize_layout(C.T, Y.data(), lp);
    if (vb) {
        std::snprintf(buf, sizeof buf, "level %d: layout of %lld parts (%lld edges), %d epochs", depth,
                      (long long)parts, (long long)C.T.nnz(), epochs);
        report(buf, t);
    }
    t = clock_now();

    std::vector<double> ex(2 * n);
    expand(G, C.labels.data(), Y.data(), ex.data(), p.threads);
    double m[2] = {0, 0};
    for (i64 i = 0; i < n; ++i) { m[0] += ex[2 * i]; m[1] += ex[2 * i + 1]; }
    m[0] /= (double)n;
    m[1] /= (double)n;
    std::vector<float> res(2 * n);
    for (i64 i = 0; i < 2 * n; ++i) res[i] = (float)(ex[i] - m[i & 1]);
    std::vector<double>().swap(ex);

    float rot[4];
    if (S.all) {
        procrustes(D.data(), res.data(), n, rot);
    } else {
        std::vector<float> sel;
        sel.reserve(D.size());
        for (i64 i = 0; i < n; ++i)
            if (S.pos[i] >= 0) { sel.push_back(res[2 * i]); sel.push_back(res[2 * i + 1]); }
        procrustes(D.data(), sel.data(), (i64)sel.size() / 2, rot);
    }
    for (i64 i = 0; i < n; ++i) {
        const float x = res[2 * i], y = res[2 * i + 1];
        res[2 * i] = x * rot[0] + y * rot[2];
        res[2 * i + 1] = x * rot[1] + y * rot[3];
    }
    if (vb) {
        std::snprintf(buf, sizeof buf, "level %d: expand and rotate", depth);
        report(buf, t);
    }
    return res;
}

}  // namespace

std::vector<float> recursive_init(const Csr& g, const float* anchor, const std::vector<i64>& sample,
                                  const InitParams& p) {
    const i64 n = g.n;
    Sampled S;
    std::vector<float> D;
    if (sample.empty()) {
        D.assign(anchor, anchor + 2 * n);
    } else {
        S.all = false;
        S.pos.assign(n, -1);
        for (size_t k = 0; k < sample.size(); ++k) S.pos[sample[k]] = (i64)k;
        D.assign(anchor, anchor + 2 * sample.size());
    }
    return level(g, CsrD(), true, D, S, std::pow(p.a, 0.25), std::pow(p.b, 0.25), -1, 50, 1, p);
}

}  // namespace eu
