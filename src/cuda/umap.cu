// umap() on the GPU with the graph kept on the device: the kNN table or the pruned graph goes up once and the
// layout comes down once. Each level of the recursive initialization coarsens, lays out and expands on the device;
// what stays on the host is what is small or serial: the parts' anchors, the base case (at most 1024 nodes), the
// centring and rotation of each level (from the expanded coordinates, n x 2) and the start's rescale.
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "common.cuh"

namespace eu {
namespace {

// init.cpp's expand: each node halfway between its part's position and the weighted mean of its neighbours'
// parts, in float64 in row order without fused multiply-adds (the CPU's result for the same input)
__global__ void expand_kernel(i64 n, const i64* ptr, const i32* idx, const float* w, const i32* lab, const float* Y,
                              double* out) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double tw = 0.0, s0 = 0.0, s1 = 0.0;
    for (i64 e = ptr[i]; e < ptr[i + 1]; ++e) {
        const double we = (double)w[e];
        const i64 l = lab[idx[e]];
        tw = __dadd_rn(tw, we);
        s0 = __dadd_rn(s0, __dmul_rn(we, (double)Y[2 * l]));
        s1 = __dadd_rn(s1, __dmul_rn(we, (double)Y[2 * l + 1]));
    }
    if (tw > 0.0) {
        s0 = __ddiv_rn(s0, tw);
        s1 = __ddiv_rn(s1, tw);
    }
    const i64 o = lab[i];
    out[2 * i] = __dmul_rn(0.5, __dadd_rn(s0, (double)Y[2 * o]));
    out[2 * i + 1] = __dmul_rn(0.5, __dadd_rn(s1, (double)Y[2 * o + 1]));
}

// api.cpp's pruning: entries below thr or zero are dropped; a row without a non-zero entry is isolated
__global__ void prune_count_kernel(i64 n, const i64* ptr, const float* w, float thr, i64* cnt, char* iso) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    i64 c = 0;
    char z = 1;
    for (i64 e = ptr[i]; e < ptr[i + 1]; ++e) {
        if (w[e] != 0.0f) z = 0;
        c += !(w[e] < thr) && w[e] != 0.0f;
    }
    cnt[i] = c;
    iso[i] = z;
}

// a warp per row, the kept entries placed by a ballot: the stores of a warp are contiguous (a thread per row wrote
// 32 rows' places at once: 8.1 ms for kidney's 10.3M entries on a 2080 Ti)
__global__ void prune_fill_kernel(i64 n, const i64* ptr, const i32* idx, const float* w, float thr, const i64* nptr,
                                  i32* nidx, float* nw) {
    const i64 i = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (i >= n) return;  // the whole warp
    i64 o = nptr[i];
    const i64 e1 = ptr[i + 1];
    for (i64 e0 = ptr[i]; e0 < e1; e0 += 32) {
        const i64 e = e0 + lane;
        float x = 0.0f;
        bool keep = false;
        if (e < e1) {
            x = w[e];
            keep = !(x < thr) && x != 0.0f;
        }
        const u32 m = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            const i64 r = o + __popc(m & ((1u << lane) - 1u));
            nidx[r] = idx[e];
            nw[r] = x;
        }
        o += __popc(m);
    }
}

__global__ void column_kernel(i64 n, const float2* xy, float* x, float* y) {
    const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = xy[i].x;
    y[i] = xy[i].y;
}

// api.cpp's scale_start with each axis' order statistics from a radix sort on the device instead of four
// nth_element passes on the host (12 ms for kidney's 438,842 nodes): the same values, so the same factor. The means
// stay on the host, summed in its order.
void scale_start_dev(float* xy, i64 n, const UmapParams& p) {
    centre_start(xy, n);
    Dev<float2> d((const float2*)xy, n);
    Dev<float> c(2 * n), s(n);
    column_kernel<<<blocks(n), TPB>>>(n, d.p, c.p, c.p + n);
    size_t tb = 0;
    CK(cub::DeviceRadixSort::SortKeys(nullptr, tb, c.p, s.p, n));
    Dev<char> tmp(std::max<size_t>(tb, 1));
    double sp[2];
    for (int a = 0; a < 2; ++a) {
        CK(cub::DeviceRadixSort::SortKeys(tmp.p, tb, c.p + a * n, s.p, n));
        auto q = [&](double qq) {
            const i64 lo = quantile_rank(qq, n);
            float v[2];
            const i64 cnt = lo + 1 < n ? 2 : 1;
            CK(cudaMemcpy(v, s.p + lo, cnt * sizeof(float), cudaMemcpyDeviceToHost));
            if (cnt == 1) v[1] = v[0];
            return quantile_of(qq, n, v[0], v[1]);
        };
        const double hi = q(0.95), lo = q(0.05);
        sp[a] = hi - lo;
    }
    apply_start_scale(xy, n, sp, p);
}

DevCsr prune_dev(const DevCsr& f, float thr, std::vector<char>& isolated) {
    const i64 n = f.n;
    Dev<i64> cnt(n);
    Dev<char> iso(n);
    prune_count_kernel<<<blocks(n), TPB>>>(n, f.ptr.p, f.w.p, thr, cnt.p, iso.p);
    DevCsr g;
    g.n = n;
    g.ptr = Dev<i64>(n + 1);
    offsets64(cnt.p, g.ptr.p, n);
    CK(cudaMemcpy(&g.nnz, g.ptr.p + n, sizeof(i64), cudaMemcpyDeviceToHost));
    g.idx = Dev<i32>(g.nnz);
    g.w = Dev<float>(g.nnz);
    prune_fill_kernel<<<blocks(32 * n), TPB>>>(n, f.ptr.p, f.idx.p, f.w.p, thr, g.ptr.p, g.idx.p, g.w.p);
    isolated.resize(n);
    iso.to_host(isolated.data(), n);
    CK(cudaGetLastError());
    return g;
}

// A level's graph waits on the host from the point its coarsening stops reading it until its expansion (the deeper
// levels and its parts' layout run without it) when it takes more than an eighth of the device: at 1e8 nodes the
// pruned graph is ~20 GB and level 1's ~18 GB of the ~80 GB level 2's coarsening would hold with both (1e7 measured:
// docs/experiments.md, 0.1.4 step 5). ECA_UMAP_CUDA_PARK=1 / 0: every level / none (tests).
bool park_graph(const DevCsr& G) {
    if (const char* e = std::getenv("ECA_UMAP_CUDA_PARK")) return std::atoi(e) != 0;
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    return 8 * (size_t)(G.n + 1 + G.nnz) * 8 > tot;  // 8 bytes a row and an entry, eight times
}

// init.cpp's level() with the level's graph G (and the sums L of the level above) on the device
std::vector<float> level_dev(DevCsr& G, DevCsrD&& L, bool top, const std::vector<float>& D, const Sampled& S,
                             double a, double b, i64 approx, int epochs, int depth, const InitParams& p) {
    const i64 n = G.n, nnz = G.nnz;  // G may be parked below
    if (n <= BASE_THRESHOLD) return base_case(download(G), D, S, depth);
    const i64 parts = level_parts(n, approx);
    const u64 lseed = level_seed(p.seed, depth);
    const bool vb = verbose();
    char buf[128];
    Clock t = clock_now();
    Csr parked;
    const bool park = park_graph(G);
    DevCoarse C = gpu_coarsen_dev(G, top ? nullptr : &L, parts, lseed, park ? &parked : nullptr);
    L = DevCsrD();  // the level above's sums are not needed any more
    std::vector<i32> labels(n);
    C.labels.to_host(labels.data(), n);
    if (vb) {
        std::snprintf(buf, sizeof buf, "level %d: coarsen %lld nodes (%lld edges) into %lld parts (cuda)", depth,
                      (long long)n, (long long)nnz, (long long)parts);
        report(buf, t);
        std::snprintf(buf, sizeof buf, "level %d: coarsen", depth);
        report_mem(buf);
    }
    Sampled S2;
    std::vector<float> D2;
    t = clock_now();
    part_anchors(labels.data(), n, parts, D, S, D2, S2);
    std::vector<i32>().swap(labels);
    if (vb) {
        std::snprintf(buf, sizeof buf, "level %d: part anchors (host)", depth);
        report(buf, t);
    }
    std::vector<float> Y = level_dev(C.T, std::move(C.S), false, D2, S2, std::pow(a, 0.25), std::pow(b, 0.25),
                                     parts / 4, (int)((double)epochs * std::sqrt(2.0)), depth + 1, p);
    std::vector<float>().swap(D2);
    t = clock_now();
    gpu_layout_dev(C.T, Y.data(), level_layout(a, b, epochs, parts, lseed, p));
    if (vb) {
        std::snprintf(buf, sizeof buf, "level %d: layout of %lld parts (%lld edges), %d epochs (cuda)", depth,
                      (long long)parts, (long long)C.T.nnz, epochs);
        report(buf, t);
    }
    C.T = DevCsr();  // the expansion needs the labels, not the parts' graph
    if (park) {
        t = clock_now();
        G = upload(parked);
        parked = Csr();
        if (vb) {
            std::snprintf(buf, sizeof buf, "level %d: graph back from the host", depth);
            report(buf, t);
        }
    }
    t = clock_now();
    std::vector<double> ex(2 * n);
    {
        Dev<float> dY(Y.data(), Y.size());
        Dev<double> dex(2 * n);
        expand_kernel<<<blocks(n), TPB>>>(n, G.ptr.p, G.idx.p, G.w.p, C.labels.p, dY.p, dex.p);
        dex.to_host(ex.data(), 2 * n);
    }
    if (vb) {
        std::snprintf(buf, sizeof buf, "level %d: expand (cuda)", depth);
        report(buf, t);
    }
    std::vector<float> res = centre_and_rotate(ex, n, D, S);
    if (vb) {
        std::snprintf(buf, sizeof buf, "level %d: expand and rotate (cuda)", depth);
        report(buf, t);
    }
    return res;
}

// the steps of umap() after the pruning, on the pruned graph g (device)
void umap_dev(DevCsr& g, const std::vector<char>& isolated, const float* anchor, const i64* sample, i64 m,
              const UmapParams& p, int E, float* out) {
    const i64 n = g.n;
    const bool vb = verbose();
    Clock t = clock_now();
    std::vector<i64> smp(sample, sample + (sample ? m : 0));
    std::vector<float> D;
    const Sampled S = sampled_of(n, anchor, smp, D);
    const InitParams ip = init_params(p);
    std::vector<float> xy = level_dev(g, DevCsrD(), true, D, S, std::pow(ip.a, 0.25), std::pow(ip.b, 0.25), -1, 50,
                                      1, ip);
    if (vb) {
        report("initialization (cuda)", t);
        report_mem("initialization");
    }
    t = clock_now();
    scale_start_dev(xy.data(), n, p);
    if (vb) report("start scale", t);
    t = clock_now();
    gpu_layout_dev(g, xy.data(), layout_params(p, E));
    if (vb) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "layout of %lld nodes, %lld edges, %d epochs (cuda)", (long long)n,
                      (long long)g.nnz, E);
        report(buf, t);
        report_mem("layout");
    }
    write_out(xy.data(), isolated.data(), n, out);
}

}  // namespace

void gpu_umap_pruned(const Csr& g, const std::vector<char>& isolated, const float* anchor, const i64* sample, i64 m,
                     const UmapParams& p, int E, float* out) {
    DeviceScope ds(p);
    DevCsr d = upload(g);
    umap_dev(d, isolated, anchor, sample, m, p, E, out);
}

void gpu_umap_knn(i64 n, int k, const void* knn_idx, bool idx32, const float* knn_dist, bool fix_self, const float* anchor,
                  const i64* sample, i64 m, const UmapParams& p, float* out) {
    if (k < 1) throw std::invalid_argument("eca-umap: the kNN table needs at least one column");
    DeviceScope ds(p);
    struct Check {  // Ctrl-C between epochs (poll_interrupt), as api.cpp's umap() sets it for the CPU
        int (*prev)() = interrupt_check;
        ~Check() { interrupt_check = prev; }
    } restore_check;
    interrupt_check = p.check;
    const bool vb = verbose();
    Clock t0 = clock_now();
    const int E = p.n_epochs >= 0 ? p.n_epochs : default_epochs(n);
    if (vb) pool_high();  // a new start for the high-water mark
    DevCsr f = gpu_fuzzy_graph_up(n, k, knn_idx, idx32, knn_dist, fix_self);
    if (vb) {
        report("graph (cuda)", t0);
        report_mem("graph");
    }
    // api.cpp's pruning: below w_max / epochs never fires (runs of at most 10 epochs prune at the default)
    float wmax = 0.0f;
    {
        Dev<float> d_wmax(1);
        size_t tb = 0;
        CK(cub::DeviceReduce::Max(nullptr, tb, f.w.p, d_wmax.p, f.nnz));
        Dev<char> tmp(std::max<size_t>(tb, 1));
        CK(cub::DeviceReduce::Max(tmp.p, tb, f.w.p, d_wmax.p, f.nnz));
        if (f.nnz) d_wmax.to_host(&wmax, 1);
    }
    const float thr = wmax / (float)(E > 10 ? E : default_epochs(n));
    std::vector<char> isolated;
    DevCsr g = prune_dev(f, thr, isolated);
    f = DevCsr();
    if (vb) {
        report("graph and prune (cuda)", t0);
        report_mem("prune");
    }
    umap_dev(g, isolated, anchor, sample, m, p, E, out);
    if (vb) report("total (cuda)", t0);
}

}  // namespace eu
