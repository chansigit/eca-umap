// eca_umap.h's functions: the Python package's fuzzy_graph() and umap() on the CPU (eca_umap/__init__.py), the same
// C++ calls with the same arguments. Built by setup.py into libeca_umap.so with the package's objects; only these
// functions are exported (-fvisibility=hidden). ECA_UMAP_VERSION is the package's version.
#include "../eca_umap/eca_umap.h"
#include "eca_umap.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>

#define API extern "C" __attribute__((visibility("default")))

namespace {
int say(char* err, int errlen, const char* why, int rc) {
    if (err && errlen > 0) std::snprintf(err, (size_t)errlen, "eca_umap: %s", why);
    return rc;
}
}  // namespace

API int eca_umap_abi(void) { return ECA_UMAP_ABI; }

API const char* eca_umap_version(void) { return ECA_UMAP_VERSION; }

API const char* eca_umap_init(void) {
    static thread_local char why[256];
    try {
        eu::epoch_kernel_name();
    } catch (const std::exception& e) {
        std::snprintf(why, sizeof why, "%s", e.what());
        return why;
    }
    return nullptr;
}

API int64_t eca_umap_fuzzy_graph(const int32_t* knn_idx, const float* knn_dist, int64_t n, int k, int fix_self_nn,
                                 int threads, int64_t* ptr, int32_t* idx, float* w, int64_t cap, char* err,
                                 int errlen) {
    if (n < 0 || n > INT32_MAX) return say(err, errlen, "n must be 0 to 2^31 - 1", -1);
    if (k < 1) return say(err, errlen, "k must be at least 1", -1);
    if (threads < 1) return say(err, errlen, "threads must be at least 1", -1);
    if (n == 0) {
        ptr[0] = 0;
        return 0;
    }
    try {
        eu::Csr g = eu::fuzzy_graph(n, k, knn_idx, knn_dist, fix_self_nn != 0, threads);
        const int64_t nnz = g.ptr[n];
        if (nnz > cap) return -nnz;
        std::memcpy(ptr, g.ptr.data(), sizeof(int64_t) * (n + 1));
        std::memcpy(idx, g.idx.data(), sizeof(int32_t) * nnz);
        std::memcpy(w, g.w.data(), sizeof(float) * nnz);
        return nnz;
    } catch (const std::bad_alloc&) {
        return say(err, errlen, "out of memory", -1);
    } catch (const std::exception& e) {
        return say(err, errlen, e.what(), -1);
    }
}

API int eca_umap_layout(const float* data, int64_t n, int d, const int64_t* ptr, const int32_t* idx, const float* w,
                        double min_dist, double spread, int n_epochs, double init_scale, double learning_rate,
                        double repulsion_strength, int negative_sample_rate, int64_t negative_selection_range,
                        uint64_t seed, int threads, float* xy, char* err, int errlen) {
    // the Python package's checks of umap()'s scalars (eca_umap/__init__.py)
    if (n < 1 || n > INT32_MAX) return say(err, errlen, "n must be 1 to 2^31 - 1", 1);
    if (d < 2) return say(err, errlen, "d must be at least 2", 1);
    if (!(std::isfinite(min_dist) && min_dist >= 0)) return say(err, errlen, "min_dist must be finite, >= 0", 1);
    if (!(std::isfinite(spread) && spread > 0)) return say(err, errlen, "spread must be finite, > 0", 1);
    if (!(std::isfinite(init_scale) && init_scale > 0)) return say(err, errlen, "init_scale must be finite, > 0", 1);
    if (!(std::isfinite(learning_rate) && learning_rate > 0))
        return say(err, errlen, "learning_rate must be finite, > 0", 1);
    if (!(std::isfinite(repulsion_strength) && repulsion_strength > 0))
        return say(err, errlen, "repulsion_strength must be finite, > 0", 1);
    if (n_epochs < -1) return say(err, errlen, "n_epochs must be -1 (the default) or more", 1);
    if (negative_sample_rate < 0) return say(err, errlen, "negative_sample_rate must be at least 0", 1);
    if (negative_selection_range < 1) return say(err, errlen, "negative_selection_range must be at least 1", 1);
    if (threads < 1) return say(err, errlen, "threads must be at least 1", 1);
    try {
        double a, b;
        eu::ab_params(spread, min_dist, &a, &b);
        const std::vector<eu::i64> sample = eu::anchor_sample(n, seed, eu::ANCHOR_SAMPLE);
        const eu::i64 m = sample.empty() ? n : (eu::i64)sample.size();
        std::vector<float> rows, anchor((size_t)m * 2);
        if (!sample.empty()) {
            rows.resize((size_t)m * d);
            for (eu::i64 r = 0; r < m; ++r)
                std::memcpy(&rows[(size_t)r * d], data + (size_t)sample[r] * d, sizeof(float) * d);
        }
        eu::anchor_of(sample.empty() ? data : rows.data(), m, d, threads, anchor.data());
        eu::UmapParams p;
        p.a = a;
        p.b = b;
        p.gamma = repulsion_strength;
        p.alpha0 = learning_rate;
        p.init_scale = init_scale;
        p.n_epochs = n_epochs;
        p.nsr = negative_sample_rate;
        p.nsel = negative_selection_range;
        p.seed = seed;
        p.threads = threads;
        eu::umap(n, ptr, idx, w, anchor.data(), sample.empty() ? nullptr : sample.data(),
                 sample.empty() ? 0 : m, p, xy);
        return 0;
    } catch (const std::bad_alloc&) {
        return say(err, errlen, "out of memory", 2);
    } catch (const std::invalid_argument& e) {
        return say(err, errlen, e.what(), 1);
    } catch (const std::exception& e) {
        return say(err, errlen, e.what(), 3);
    }
}
