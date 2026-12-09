// eca-umap: the UMAP layout of umap-learn 0.6 (recursive initialization + Adam) on the CPU.
//
// Everything random is a hash of (seed, stream, counters), never a stream shared by threads, so a result depends
// on the seed only, not on the number of threads.
#pragma once
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

// Functions the CUDA kernels share with the CPU ones (src/cuda/) are host-device under nvcc.
#ifdef __CUDACC__
#define EU_HD __host__ __device__
#else
#define EU_HD
#endif

namespace eu {

using i32 = std::int32_t;
using i64 = std::int64_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// CSR with float32 weights and sorted rows: the fuzzy graph, the pruned graph, a coarse level's transition graph.
struct Csr {
    i64 n = 0;
    std::vector<i64> ptr;
    std::vector<i32> idx;
    std::vector<float> w;
    i64 nnz() const { return (i64)idx.size(); }
};

// CSR with float64 weights: a coarse level's summed weights S = R^T W R (diagonal kept).
struct CsrD {
    i64 n = 0;
    std::vector<i64> ptr;
    std::vector<i32> idx;
    std::vector<double> w;
};

// An exception cannot leave an OpenMP region: inside one, run() keeps the first and the region carries on (loops
// skip their work once failed()); rethrow() after the region throws it on the calling thread.
struct OmpError {
    std::exception_ptr e;
    std::atomic<bool> set{false};
    template <class F>
    void run(F&& f) noexcept {
        try {
            f();
        } catch (...) {
            bool no = false;
            if (set.compare_exchange_strong(no, true)) e = std::current_exception();
        }
    }
    bool failed() const { return set.load(std::memory_order_relaxed); }
    void rethrow() const {
        if (e) std::rethrow_exception(e);
    }
};

// ---------------------------------------------------------------- hashing
EU_HD inline u64 mix64(u64 z) {
    z ^= z >> 30; z *= 0xbf58476d1ce4e5b9ULL;
    z ^= z >> 27; z *= 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
EU_HD inline u32 hash32(u32 x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    return x ^ (x >> 16);
}
EU_HD inline u32 below(u32 h, u32 range) { return (u32)(((u64)h * range) >> 32); }
EU_HD inline double unit01(u64 h) { return (double)(h >> 11) * 0x1.0p-53; }
// The q-th negative sample of row `row` in an epoch: a hash of the epoch salt, the row and q.
EU_HD inline u32 row_salt(u32 epoch_salt, i64 row) { return hash32((u32)row * 0x85ebca6bU ^ epoch_salt); }
EU_HD inline u32 neg_hash(u32 rsalt, u32 q) { return hash32(rsalt + q * 0x9e3779b9U); }

// ---------------------------------------------------------------- edge schedule
// umap-learn advances two counters per edge. In closed form: an edge with r = w / w_max fires in epoch n >= 1 when
// floor(n r) steps up (the k-th time, k = floor(n r)); a firing then draws T(n) - T(p) negatives, p being the
// edge's previous firing epoch and T(m) = max(0, floor(m r c) - 1), c = negative_sample_rate / 1.5. The two differ
// only where floating-point rounding lands on an integer.
EU_HD inline int fire_count(float r, int n) { return (int)((float)n * r); }
EU_HD inline int neg_total(float rc, int m) {
    const int t = (int)((float)m * rc) - 1;
    return t > 0 ? t : 0;
}
EU_HD inline int negatives_closed(float r, float rc, int n, int k) {
    // without branches, so that a vector loop can run it: p is the epoch of the (k-1)-th firing
    const int km = k - 1;
#ifdef __CUDA_ARCH__
    // the fast division (2 ulp) instead of CUDA's IEEE one: the estimate may move by one where km / r lies within
    // rounding of an integer, and the two corrections below bring it back to the same epoch
    int p = (int)ceilf(__fdividef((float)km, r));
#else
    int p = (int)std::ceil((float)km / r);
#endif
    const int inc = fire_count(r, p) < km;
    const int dec = (inc == 0) & (p > 1) & (fire_count(r, p - 1) >= km);
    p += inc - dec;
    return neg_total(rc, n) - (k >= 2) * neg_total(rc, p);  // a product, not ?: -- GCC vectorizes only this
}

// ---------------------------------------------------------------- optimizer
struct LayoutParams {
    double a = 1.577, b = 0.895, gamma = 1.0, alpha0 = 1.0;
    int n_epochs = 200;
    int nsr = 5;            // negative_sample_rate
    i64 nsel = 200000;      // negative_selection_range
    bool good_init = true;
    bool adapt = true;      // negative-scale adaptation (negative_sample_scale_adaptation_samples > 0)
    u64 seed = 0;           // seed of this optimization's stream
    int threads = 1;
    int kernel = 0;         // 0: optimized; 1: reference (line-by-line port of umap-learn's kernel, for tests)
    int device = 0;         // 0: the CPU; 1: the CUDA GPU (src/cuda/layout.cu)
};
// Adam layout of `xy` (n x 2, in place) on graph g (pruned, rows sorted).
// ECA_UMAP_VERBOSE=1 prints phase times (wall and process CPU seconds) on stderr
struct Clock {
    double wall, cpu;
};
bool verbose();
// Threads of a parallel region that would use T. While eu::umap has pinned its team (api.cpp), every parallel region
// uses all of the team or one thread: libgomp ends the threads a smaller team leaves out, and the ones it starts
// later inherit the calling thread's affinity, a single CPU while it is pinned (docs/experiments.md).
extern thread_local int pinned_team;
inline int team(int T) { return T > 1 && pinned_team > 1 ? pinned_team : T; }
Clock clock_now();
void report(const char* what, const Clock& since);

void optimize_layout(const Csr& g, float* xy, const LayoutParams& p);
// The hard negatives' order of the nodes xy (n x 2) projected at angle theta: a stable sort by bucket (test hook)
void projection_order(const float* xy, i64 n, double theta, int threads, i32* order);

// The same optimization on the GPU (src/cuda/layout.cu; a build without CUDA throws). gpu_available: whether
// the current device runs this build's kernels; info: its name, or why not.
void gpu_optimize_layout(const Csr& g, float* xy, const LayoutParams& p);
bool gpu_available(std::string* info);
int gpu_count();  // CUDA devices (0 without CUDA or a driver)

// Alpha schedule of umap-learn's Adam optimizer.
std::vector<double> alpha_schedule(int n_epochs, double alpha0, bool good_init);

// Per-edge schedule over a whole optimization, for tests: how many times each edge fires and how many negatives
// it draws, by umap-learn's counters (exact = true) or by the closed form the optimized kernel uses.
void schedule_totals(const float* w, i64 nnz, int n_epochs, int nsr, bool counters, i32* fires, i32* negatives);

// ---------------------------------------------------------------- recursive initialization
struct InitParams {
    double a = 1.577, b = 0.895;
    u64 seed = 0;
    int threads = 1;
    int kernel = 0;
};
// Initial coordinates (n x 2). anchor: m x 2 coordinates of the sampled nodes `sample` (sorted; empty = all).
std::vector<float> recursive_init(const Csr& g, const float* anchor, const std::vector<i64>& sample,
                                  const InitParams& p);

// Pieces of a level that the GPU's levels share (src/cuda/init.cu): a level of at most BASE_THRESHOLD nodes is
// placed from the anchor; the nodes that have anchor rows; the parts' anchors; the expanded coordinates centred and
// rotated onto the anchor.
constexpr i64 BASE_THRESHOLD = 1024;
struct Sampled {
    bool all = true;
    std::vector<i64> pos;    // anchor row of node i, -1 if not sampled (empty when all)
    std::vector<i64> nodes;  // the sampled nodes in ascending order (empty when all)
    i64 at(i64 i) const { return all ? i : pos[i]; }
    // f(i) for each sampled node i in ascending order: what a loop over all nodes skipping the unsampled visits
    template <class F> void each(i64 n, F f) const {
        if (all)
            for (i64 i = 0; i < n; ++i) f(i);
        else
            for (i64 i : nodes) f(i);
    }
};
std::vector<float> base_case(const Csr& G, const std::vector<float>& D, const Sampled& S, int depth);
void part_anchors(const i32* labels, i64 n, i64 parts, const std::vector<float>& D, const Sampled& S,
                  std::vector<float>& D2, Sampled& S2);
std::vector<float> centre_and_rotate(std::vector<double>& ex, i64 n, const std::vector<float>& D, const Sampled& S);
i64 level_parts(i64 n, i64 approx);                 // parts of a level (approx < 0: the top level's rule)
u64 level_seed(u64 seed, int depth);
LayoutParams level_layout(double a, double b, int epochs, i64 parts, u64 lseed, const InitParams& p);
Sampled sampled_of(i64 n, const float* anchor, const std::vector<i64>& sample, std::vector<float>& D);

// One coarsening step, exposed for tests. L = summed weights of the level above (null at the top level).
struct Coarse {
    std::vector<i32> labels;
    i64 parts = 0;
    CsrD S;                  // summed weights between parts
    Csr T;                   // transition graph of the parts (weights in (0, 1])
    int iterations = 0;      // label-propagation iterations run
    i64 propagated = 0;      // nodes labelled by propagation (hubs excluded)
    i64 outliers = 0;        // nodes labelled afterwards from a labelled neighbour
    i64 random = 0;          // nodes with no labelled node within reach, given a random part
};
Coarse coarsen(const Csr& G, const CsrD* L, i64 parts, u64 seed, int threads);
Coarse gpu_coarsen(const Csr& G, const CsrD* L, i64 parts, u64 seed);  // the same on the GPU
void expand(const Csr& G, const i32* labels, const float* Y, double* out, int threads);
void procrustes(const float* anchor, const float* xy, i64 m, float rot[4]);

// ---------------------------------------------------------------- fuzzy graph
// From a kNN table (n x k). fix_self: the table has no self column; each row gets itself first (distance 0).
Csr fuzzy_graph(i64 n, int k, const i64* knn_idx, const float* knn_dist, bool fix_self, int threads);
Csr fuzzy_graph(i64 n, int k, const i32* knn_idx, const float* knn_dist, bool fix_self, int threads);
// a, b of the output kernel 1 / (1 + a d^(2b)) for spread and min_dist (src/prep.cpp)
void ab_params(double spread, double min_dist, double* a, double* b);
// umap()'s anchor: the rows drawn (sorted; empty = all n) and their PCA coordinates in [0, 10] (m x 2)
std::vector<i64> anchor_sample(i64 n, u64 seed, i64 m_max);
void anchor_of(const float* rows, i64 m, int d, int threads, float* out);
constexpr i64 ANCHOR_SAMPLE = 16384;
// The same on the GPU (src/cuda/graph.cu).
// knn_idx: int32 (idx32) or int64; checked on the device (indices in [-1, n), distances finite, >= 0)
Csr gpu_fuzzy_graph(i64 n, int k, const void* knn_idx, bool idx32, const float* knn_dist, bool fix_self);

// ---------------------------------------------------------------- whole layout
inline int default_epochs(i64 n) { return n <= 10000 ? 500 : 1200; }  // umap-learn: 200
struct UmapParams {
    double a = 1.577, b = 0.895, gamma = 1.0, alpha0 = 1.0;
    double init_scale = 0.15;  // umap-learn's init_scale_factor (its default 1)
    int n_epochs = -1;      // < 0: 500 up to 10,000 nodes, else 1200 (umap-learn: 200); 0: no optimization
    int nsr = 5;
    i64 nsel = 200000;
    u64 seed = 0;
    int threads = 1;
    int kernel = 0;
    bool pin = true;  // pin the threads one per CPU of the caller's CPU set for the call (api.cpp, Pin)
    int device = 0;   // 0: the CPU; 1: the CUDA GPU
    const int* devices = nullptr;  // the GPUs (n_devices of them; none: the current one); the first builds the
    int n_devices = 0;             // graph and the initialization, large layouts are split over all (src/cuda)
    int (*check)() = nullptr;  // asked between epochs (poll_interrupt; the GPU's every 50); nonzero ends the call
};
// Ctrl-C: during umap() the calling thread's p.check, asked by poll_interrupt between the CPU's epochs at most every
// 0.2 s, outside parallel regions. Nonzero throws Interrupted; the Python wrapper's check (Python's signal handlers,
// main thread only) has then set the Python exception, which Cython keeps over the C++ one.
struct Interrupted : std::exception {
    const char* what() const noexcept override { return "eca-umap: interrupted"; }
};
extern thread_local int (*interrupt_check)();
void poll_interrupt();
// The layout of a symmetric fuzzy graph given as CSR (rows sorted, no duplicates). Writes n x 2 float32 to out;
// nodes without any edge get NaN, as umap-learn's UMAP class does.
void umap(i64 n, const i64* ptr, const i32* idx, const float* w, const float* anchor, const i64* sample, i64 m,
          const UmapParams& p, float* out);
// The steps of umap() the GPU path shares (api.cpp): the parameters of the initialization and of the main layout
// (E epochs), the start's rescale, the result with NaN for isolated nodes.
InitParams init_params(const UmapParams& p);
LayoutParams layout_params(const UmapParams& p, int E);
void scale_start(float* xy, i64 n, const UmapParams& p);
void centre_start(float* xy, i64 n);
i64 quantile_rank(double qq, i64 n);
double quantile_of(double qq, i64 n, double a, double b);
void apply_start_scale(float* xy, i64 n, const double sp[2], const UmapParams& p);
void write_out(const float* xy, const char* isolated, i64 n, float* out);
// After umap()'s pruning, on the GPU (src/cuda/umap.cu); from a kNN table on the GPU throughout (graph and pruning
// there too).
void gpu_umap_pruned(const Csr& g, const std::vector<char>& isolated, const float* anchor, const i64* sample, i64 m,
                     const UmapParams& p, int E, float* out);
void gpu_umap_knn(i64 n, int k, const void* knn_idx, bool idx32, const float* knn_dist, bool fix_self, const float* anchor,
                  const i64* sample, i64 m, const UmapParams& p, float* out);

// ---------------------------------------------------------------- kernels (one build per CPU family)
// Per-thread buffers of the optimized epoch kernels, allocated once per optimization (not per epoch, and not inside
// a parallel region, so a failed allocation throws on the calling thread). Block t, 64-byte aligned, belongs to
// thread t of an epoch's team: d floats (partner weights), c (x differences), c (y differences), d ints (partner
// nodes), d ints (firing counts), with room for a block of padding lanes after each.
struct EpochScratch {
    i64 d = 0, c = 0;
    std::vector<float*> blocks;
    EpochScratch(int threads, i64 max_degree, i64 max_neg);
    ~EpochScratch();
    EpochScratch(const EpochScratch&) = delete;
    EpochScratch& operator=(const EpochScratch&) = delete;
};

struct EpochArgs {
    i64 n = 0;
    const i64* ptr = nullptr;
    const i32* idx = nullptr;
    const float* r = nullptr;       // w / w_max per edge
    const float* xy = nullptr;      // coordinates at the start of the epoch (n x 2)
    float* xy_out = nullptr;        // coordinates after the epoch (n x 2)
    float* mv = nullptr;            // Adam moments (n x 4: m0 m1 v0 v1)
    const float* neg_xy = nullptr;  // where negatives are read: xy (uniform) or xy in projection order (window)
    const i32* rank = nullptr;      // rank of each node in the projection order (window), else null
    u32 neg_range = 0;              // window size (window) or n (uniform)
    u32 salt = 0;                   // epoch salt for negatives
    int epoch = 1;
    float c_neg = 0;                // negative_sample_rate / 1.5
    float a = 0, b = 0, attr_scale = 1, rep_k = 0, inv_gamma = 1, gcap = 1;
    float alpha = 0, b1 = 0, b2 = 0, inv_bc1 = 1, inv_bc2 = 1;
    int max_degree = 0;
    i64 max_neg = 0;                // bound of a row's negatives in one epoch (EpochScratch's capacity)
    const EpochScratch* scratch = nullptr;
    int threads = 1;
};

using EpochFn = void (*)(const EpochArgs&);
EpochFn epoch_kernel();             // chosen once from the CPU (or ECA_UMAP_ARCH)
const char* epoch_kernel_name();

}  // namespace eu
