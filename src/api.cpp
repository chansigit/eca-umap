// The whole layout, as umap-learn 0.6's simplicial_set_embedding with init="recursive" and optimizer="adam":
// prune weak edges, recursive initialization, isotropic rescale, Adam layout; nodes without edges become NaN.
// Two defaults differ from umap-learn's: init_scale 0.15 (its init_scale_factor, default 1) and 1200 epochs above
// 10,000 nodes (its 200; docs/experiments.md, Epochs by convergence); see the rescale below.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <stdexcept>
#include <vector>

#include <omp.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#include "eca_umap.hpp"

namespace eu {

namespace {

#if defined(__linux__)
// While Pin holds the team pinned: the calling thread's own CPU set and its one CPU (poll_interrupt)
thread_local const cpu_set_t* caller_set = nullptr;
thread_local cpu_set_t caller_cpu;
#endif

// When the team has one thread per CPU of the caller's CPU set (a pool task, cellgraph's threads()), thread t runs
// only on the t-th of those CPUs for the duration of the call, and every thread gets the caller's set back at the
// end. The set itself is never widened or narrowed. Unpinned threads that spin at the barriers get stacked on one
// core by the scheduler now and then, which makes a run 2 to 30 times slower; most often when the set spans two
// NUMA nodes, but inside one as well (docs/experiments.md, "Threads and NUMA nodes"). With fewer threads than CPUs
// nothing is pinned: on a shared machine the scheduler can then keep the threads off busy CPUs. While pinned, every
// parallel region runs with all the threads or one (team(), eca_umap.hpp), so libgomp keeps the same pinned threads.
class Pin {
#if defined(__linux__)
    cpu_set_t set_;
    int T_ = 0;

public:
    explicit Pin(int threads) {
        // caller_set: a call from a signal handler while this thread's team is pinned keeps that pinning
        if (threads < 2 || omp_in_parallel() || caller_set || sched_getaffinity(0, sizeof set_, &set_) != 0) return;
        if (CPU_COUNT(&set_) != threads) return;  // set_: the calling thread's set
        std::vector<int> cpus;
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set_)) cpus.push_back(c);
        int full = 0;
#pragma omp parallel num_threads(threads)
        {
            if (omp_get_num_threads() == threads) {  // a smaller team (a thread limit): no pinning
                cpu_set_t one;
                CPU_ZERO(&one);
                CPU_SET(cpus[omp_get_thread_num()], &one);
                pthread_setaffinity_np(pthread_self(), sizeof one, &one);
            }
#pragma omp master
            full = omp_get_num_threads() == threads;
        }
        if (full) {
            T_ = pinned_team = threads;
            caller_set = &set_;
            CPU_ZERO(&caller_cpu);
            CPU_SET(cpus[0], &caller_cpu);  // the caller is the team's thread 0
        }
    }
    ~Pin() {
        if (T_ == 0) return;
        caller_set = nullptr;
#pragma omp parallel num_threads(T_)
        pthread_setaffinity_np(pthread_self(), sizeof set_, &set_);
        pinned_team = 0;
    }
#else
public:
    explicit Pin(int) {}
#endif
    Pin(const Pin&) = delete;
    Pin& operator=(const Pin&) = delete;
};

// p.check as the calling thread's interrupt_check for the call (the previous one back at the end, even on a throw)
class CheckScope {
    int (*prev_)();

public:
    explicit CheckScope(int (*f)()) : prev_(interrupt_check) { interrupt_check = f; }
    ~CheckScope() { interrupt_check = prev_; }
    CheckScope(const CheckScope&) = delete;
    CheckScope& operator=(const CheckScope&) = delete;
};

}  // namespace

thread_local int pinned_team = 0;
thread_local int (*interrupt_check)() = nullptr;

void poll_interrupt() {
    static thread_local double next = 0.0;
    if (!interrupt_check) return;
    const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (now < next) return;
    next = now + 0.2;
    // the check runs Python code on this thread (signal handlers, the garbage collector): with the caller's own
    // CPUs, not the one CPU of a pinned team, which a thread or process it starts would inherit for its lifetime
#if defined(__linux__)
    const cpu_set_t* own = caller_set;
    if (own) pthread_setaffinity_np(pthread_self(), sizeof *own, own);
    const int stop = interrupt_check();
    if (own) pthread_setaffinity_np(pthread_self(), sizeof caller_cpu, &caller_cpu);
#else
    const int stop = interrupt_check();
#endif
    if (stop) throw Interrupted();
}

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
    if (p.threads < 1) throw std::invalid_argument("eca-umap: threads must be at least 1");
    const Pin pin(p.pin ? p.threads : 1);
    const CheckScope check(p.check);
    const bool vb = verbose();
    Clock t0 = clock_now();
    const int E_default = default_epochs(n);  // where knn converged on 19 datasets
    const int E = p.n_epochs >= 0 ? p.n_epochs : E_default;  // 0: the scaled initialization (no epoch fires)
    // edges below w_max / n_epochs never fire; umap-learn drops them before the initialization too. Runs of at
    // most 10 epochs prune at the default number of epochs, as umap-learn does (its default being 200, ours
    // E_default). In parallel from 65,536 edges per thread: a maximum, per-row counts and per-row copies do not
    // depend on the threads.
    const int T = (int)std::min<i64>(std::max(p.threads, 1), std::max<i64>(1, ptr[n] / 65536));
    float wmax = 0.0f;
#pragma omp parallel for reduction(max : wmax) schedule(static) num_threads(team(T)) if (T > 1)
    for (i64 e = 0; e < ptr[n]; ++e) wmax = std::max(wmax, w[e]);
    const float thr = wmax / (float)(E > 10 ? E : E_default);
    Csr g;
    g.n = n;
    g.ptr.assign(n + 1, 0);
    std::vector<char> isolated(n, 1);
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1)
    for (i64 i = 0; i < n; ++i) {
        i64 c = 0;
        char iso = 1;
        for (i64 e = ptr[i]; e < ptr[i + 1]; ++e) {
            if (w[e] != 0.0f) iso = 0;
            c += !(w[e] < thr) && w[e] != 0.0f;
        }
        isolated[i] = iso;
        g.ptr[i + 1] = c;
    }
    for (i64 i = 0; i < n; ++i) g.ptr[i + 1] += g.ptr[i];
    g.idx.resize(g.ptr[n]);
    g.w.resize(g.ptr[n]);
#pragma omp parallel for schedule(static) num_threads(team(T)) if (T > 1)
    for (i64 i = 0; i < n; ++i)
        for (i64 e = ptr[i], o = g.ptr[i]; e < ptr[i + 1]; ++e)
            if (!(w[e] < thr) && w[e] != 0.0f) { g.idx[o] = idx[e]; g.w[o++] = w[e]; }

    if (vb) report("prune", t0);
    if (p.device == 1) {  // the rest on the GPU, the pruned graph uploaded once (src/cuda/umap.cu)
        gpu_umap_pruned(g, isolated, anchor, sample, m, p, E, out);
        if (vb) report("total", t0);
        return;
    }
    Clock t1 = clock_now();
    std::vector<i64> smp(sample, sample + (sample ? m : 0));
    std::vector<float> xy = recursive_init(g, anchor, smp, init_params(p));
    if (vb) report("initialization", t1);
    scale_start(xy.data(), n, p);
    t1 = clock_now();
    optimize_layout(g, xy.data(), layout_params(p, E));
    if (vb) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "layout of %lld nodes, %lld edges, %d epochs", (long long)n,
                      (long long)g.nnz(), E);
        report(buf, t1);
        report("total", t0);
    }
    write_out(xy.data(), isolated.data(), n, out);
}

InitParams init_params(const UmapParams& p) {
    InitParams ip;
    ip.a = p.a;
    ip.b = p.b;
    ip.seed = mix64(p.seed ^ 0x696e6974ULL);
    ip.threads = p.threads;
    ip.kernel = p.kernel;
    return ip;
}

LayoutParams layout_params(const UmapParams& p, int E) {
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
    lp.device = p.device;
    return lp;
}

// isotropic rescale to a robust span of init_scale x log10(n) * 3 * log2(gamma + 1), init_scale = umap-learn's
// init_scale_factor: eca-umap's default 0.15, umap-learn's 1. Neither Adam nor the 0.5 SGD moves a group that is
// out of contact with the rest, so a loosely tied group ends about where the start puts it: at umap-learn's size
// far out and in pieces (lymph node myeloid cells); at 0.15, next to the rest as in the 0.5 layout, whose
// [0, 10] box is about that size (docs/experiments.md, "More compact").
// The pieces are shared with the CUDA path (src/cuda/umap.cu), which takes the order statistics from a sort on the
// device: the same values, so the same factor.
void centre_start(float* xy, i64 n) {
    double mean[2] = {0, 0};
    for (i64 i = 0; i < n; ++i) { mean[0] += xy[2 * i]; mean[1] += xy[2 * i + 1]; }
    const float m0 = (float)(mean[0] / (double)n), m1 = (float)(mean[1] / (double)n);
    for (i64 i = 0; i < n; ++i) { xy[2 * i] -= m0; xy[2 * i + 1] -= m1; }
}

i64 quantile_rank(double qq, i64 n) { return (i64)std::floor(qq * (double)(n - 1)); }

// numpy's linear quantile qq of n values from its order statistics a (at quantile_rank) and b (the next; a if none)
double quantile_of(double qq, i64 n, double a, double b) {
    const double pos = qq * (double)(n - 1);
    const double t = pos - std::floor(pos), dd = b - a;
    return t >= 0.5 ? b - dd * (1.0 - t) : a + dd * t;
}

// sp: each axis' 5 % to 95 % span; xy is multiplied in place
void apply_start_scale(float* xy, i64 n, const double sp_in[2], const UmapParams& p) {
    double sp[2] = {sp_in[0], sp_in[1]};
    for (int d = 0; d < 2; ++d)
        if (sp[d] == 0.0) sp[d] = 1.0;
    const double target = p.init_scale * std::log10((double)n) * 3.0 * std::log2(p.gamma + 1.0);
    const float k = (float)(target / std::exp(0.5 * (std::log(sp[0]) + std::log(sp[1]))));
    for (i64 i = 0; i < 2 * n; ++i) xy[i] *= k;
}

void scale_start(float* xy, i64 n, const UmapParams& p) {
    centre_start(xy, n);
    double sp[2];
    std::vector<double> v(n);
    for (int d = 0; d < 2; ++d) {
        for (i64 i = 0; i < n; ++i) v[i] = xy[2 * i + d];
        auto q = [&](double qq) {
            const size_t lo = (size_t)quantile_rank(qq, n);
            std::nth_element(v.begin(), v.begin() + lo, v.end());
            const double a = v[lo];
            const double b = lo + 1 < (size_t)n ? *std::min_element(v.begin() + lo + 1, v.end()) : a;
            return quantile_of(qq, n, a, b);
        };
        const double hi = q(0.95), lo = q(0.05);
        sp[d] = hi - lo;
    }
    apply_start_scale(xy, n, sp, p);
}

void write_out(const float* xy, const char* isolated, i64 n, float* out) {
    for (i64 i = 0; i < n; ++i) {
        out[2 * i] = isolated[i] ? NAN : xy[2 * i];
        out[2 * i + 1] = isolated[i] ? NAN : xy[2 * i + 1];
    }
}

}  // namespace eu
