// Shared by the CUDA files: error checks and device buffers. All .cu files are compiled as one unit (all.cu).
#pragma once
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "../eca_umap.hpp"

namespace eu {
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("eca-umap CUDA: ") + what + ": " + cudaGetErrorString(e));
}
#define CK(x) check((x), #x)

// Device memory comes from one stream-ordered pool of ours (cudaMallocFromPoolAsync on the legacy stream, where
// every kernel runs): a free returns the block to the pool without the device-wide synchronization cudaFree does,
// and the next allocation of the same call reuses it. umap() runs 20 to 40 allocate-free pairs per level; each
// cudaFree stopped the host until the device was idle. The entry points release the pool's memory when they
// return (TrimPool), so nothing stays held between calls.
inline cudaMemPool_t pool() {  // one per device (the current one)
    static cudaMemPool_t P[64] = {};
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 64) throw std::runtime_error("eca-umap CUDA: device number above 63");
    if (!P[dev]) {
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
            cudaStreamSynchronize(0);
            cudaMemPoolTrimTo(pool(), 0);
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

inline DevCsr upload(const Csr& g) {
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
