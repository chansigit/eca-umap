// Shared by the CUDA files: error checks and device buffers. All .cu files are compiled as one unit (all.cu).
#pragma once
#include <cuda_runtime.h>

#include <climits>
#include <mutex>
#include <stdexcept>
#include <string>

#include "../eca_umap.hpp"

namespace eu {
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("eca-umap CUDA: ") + what + ": " + cudaGetErrorString(e));
}
#define CK(x) check((x), #x)

// Whether this build's kernels run on the current device (makes its context): not on a GPU older than the oldest
// architecture compiled (setup.py's CUDA_ARCHS), nor on one another process holds in exclusive-process mode. Asked
// before any launch: after a failed launch, CUB's first call caches a device count of -1 for the whole process and
// every later call fails as "invalid device ordinal".
__global__ void probe_kernel() {}
inline cudaError_t kernels_here() {
    cudaFuncAttributes fa;
    const cudaError_t e = cudaFuncGetAttributes(&fa, probe_kernel);
    if (e != cudaSuccess) cudaGetLastError();
    return e;
}

// Device memory comes from one stream-ordered pool of ours (cudaMallocFromPoolAsync on the legacy stream, where
// every kernel runs): a free returns the block to the pool without the device-wide synchronization cudaFree does,
// and the next allocation of the same call reuses it. umap() runs 20 to 40 allocate-free pairs per level; each
// cudaFree stopped the host until the device was idle. The entry points release the pool's memory when they
// return (TrimPool), so nothing stays held between calls.
inline cudaMemPool_t pool() {  // one per device (the current one); calls from several Python threads (no GIL) lock
    static cudaMemPool_t P[64] = {};
    static std::mutex mu;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 64) throw std::runtime_error("eca-umap CUDA: device number above 63");
    std::lock_guard<std::mutex> lock(mu);
    if (!P[dev]) {
        check(kernels_here(), "eca-umap's kernels on this GPU");
        cudaMemPoolProps props = {};
        props.allocType = cudaMemAllocationTypePinned;
        props.handleTypes = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = dev;
        cudaMemPool_t q;
        CK(cudaMemPoolCreate(&q, &props));
        unsigned long long keep = ~0ULL;  // keep freed blocks until TrimPool
        CK(cudaMemPoolSetAttribute(q, cudaMemPoolAttrReleaseThreshold, &keep));
        P[dev] = q;
    }
    return P[dev];
}
// First local of every entry point: its destructor runs after every other local's, and gives the pool's memory back
struct TrimPool {
    ~TrimPool() {
        try {
            Clock t = clock_now();
            cudaStreamSynchronize(0);
            cudaMemPoolTrimTo(pool(), 0);
            if (verbose()) report("device memory given back", t);
        } catch (...) {  // a destructor may run during an exception: never throw from it
        }
    }
};

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t n_) : n(n_) {
        if (n) CK(cudaMallocFromPoolAsync((void**)&p, n * sizeof(T), pool(), 0));
    }
    Dev(const T* h, size_t n_) : Dev(n_) {
        if (n) CK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Dev() {
        if (p) cudaFreeAsync(p, 0);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    Dev(Dev&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    Dev& operator=(Dev&& o) noexcept {
        if (this != &o) {
            if (p) cudaFreeAsync(p, 0);
            p = o.p; n = o.n; o.p = nullptr; o.n = 0;
        }
        return *this;
    }
    void to_host(T* h, size_t count) const {
        if (count) CK(cudaMemcpy(h, p, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

// CSR on the device
struct DevCsr {
    i64 n = 0, nnz = 0;
    Dev<i64> ptr;
    Dev<i32> idx;
    Dev<float> w;
};

// cub's counts are int: the device path takes graphs of up to 2^31 - 1 entries (the CPU's has no such limit)
inline void check_entries(i64 m) {
    if (m > INT_MAX) throw std::overflow_error("eca-umap CUDA: " + std::to_string(m) + " graph entries, above 2^31 - 1; use device='cpu'");
}

inline DevCsr upload(const Csr& g) {
    check_entries(g.nnz());
    DevCsr d;
    d.n = g.n;
    d.nnz = g.nnz();
    d.ptr = Dev<i64>(g.ptr.data(), g.ptr.size());
    d.idx = Dev<i32>(g.idx.data(), g.idx.size());
    d.w = Dev<float>(g.w.data(), g.w.size());
    return d;
}

inline Csr download(const DevCsr& d) {
    Csr g;
    g.n = d.n;
    g.ptr.resize(d.n + 1);
    g.idx.resize(d.nnz);
    g.w.resize(d.nnz);
    d.ptr.to_host(g.ptr.data(), d.n + 1);
    d.idx.to_host(g.idx.data(), d.nnz);
    d.w.to_host(g.w.data(), d.nnz);
    return g;
}

constexpr int TPB = 256;
// at least one block: a launch of none fails ("invalid configuration argument"); every kernel checks its bound
inline unsigned blocks(i64 n) { return n > 0 ? (unsigned)((n + TPB - 1) / TPB) : 1u; }

}  // namespace
}  // namespace eu
