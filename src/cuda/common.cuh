// Shared by the CUDA files: error checks and device buffers. All .cu files are compiled as one unit (all.cu).
#pragma once
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <cuda/std/functional>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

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
// and the next allocation reuses it. umap() runs 20 to 40 allocate-free pairs per level; each cudaFree stopped the
// host until the device was idle. The pool keeps its memory between calls (owner 2026-12-05: giving it back cost
// 17 ms a call on 438,842 nodes), so a process holds up to its largest call's peak until it exits.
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
        unsigned long long keep = ~0ULL;  // freed blocks stay in the pool for the next allocation
        CK(cudaMemPoolSetAttribute(q, cudaMemPoolAttrReleaseThreshold, &keep));
        P[dev] = q;
    }
    return P[dev];
}
// An allocation the pool cannot serve from its free blocks or from the device: the pool's free blocks go back to
// the device (they may be fragments too small for this one) and it is tried once more.
inline void* pool_alloc(size_t bytes) {
    void* p = nullptr;
    cudaMemPool_t q = pool();
    cudaError_t e = cudaMallocFromPoolAsync(&p, bytes, q, 0);
    if (e == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        CK(cudaStreamSynchronize(0));
        CK(cudaMemPoolTrimTo(q, 0));
        e = cudaMallocFromPoolAsync(&p, bytes, q, 0);
    }
    check(e, ("cudaMallocFromPoolAsync of " + std::to_string(bytes) + " bytes").c_str());
    return p;
}
// A free on the device the block came from (the legacy stream of that device; the layout on several GPUs holds
// buffers of each while another is current)
inline void free_on(void* p, int dev) {
    int cur = dev;
    cudaGetDevice(&cur);
    if (cur != dev) cudaSetDevice(dev);
    cudaFreeAsync(p, 0);
    if (cur != dev) cudaSetDevice(cur);
}
template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    int dev = 0;
    Dev() = default;
    explicit Dev(size_t n_) : n(n_) {
        if (n) {
            CK(cudaGetDevice(&dev));
            p = (T*)pool_alloc(n * sizeof(T));
        }
    }
    Dev(const T* h, size_t n_) : Dev(n_) {
        if (n) CK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Dev() {
        if (p) free_on(p, dev);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    Dev(Dev&& o) noexcept : p(o.p), n(o.n), dev(o.dev) { o.p = nullptr; o.n = 0; }
    Dev& operator=(Dev&& o) noexcept {
        if (this != &o) {
            if (p) free_on(p, dev);
            p = o.p; n = o.n; dev = o.dev; o.p = nullptr; o.n = 0;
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

// The pool's high-water mark since the last call, in bytes, and a new start (ECA_UMAP_VERBOSE's memory lines)
inline size_t pool_high(bool reset = true) {
    cudaMemPool_t q = pool();
    unsigned long long v = 0, zero = 0;
    CK(cudaMemPoolGetAttribute(q, cudaMemPoolAttrUsedMemHigh, &v));
    if (reset) CK(cudaMemPoolSetAttribute(q, cudaMemPoolAttrUsedMemHigh, &zero));
    return (size_t)v;
}
inline void report_mem(const char* what) {
    std::fprintf(stderr, "eca-umap: %s: device memory high-water %.3f GB\n", what, (double)pool_high() / 1e9);
}

// out[i] = in[0] + ... + in[i] for i < n, summed in 64 bits (InclusiveSum adds in the input's type: ints wrapped
// past 2^31 - 1, so a graph of more entries came out with a negative or, past 2^32, a too small count)
template <class In>
inline void scan64(const In* in, i64* out, i64 n) {
    size_t tb = 0;
    CK(cub::DeviceScan::InclusiveScanInit(nullptr, tb, in, out, ::cuda::std::plus<>{}, (i64)0, n));
    Dev<char> tmp(std::max<size_t>(tb, 1));
    CK(cub::DeviceScan::InclusiveScanInit(tmp.p, tb, in, out, ::cuda::std::plus<>{}, (i64)0, n));
}
// ptr[0] = 0, ptr[i + 1] = cnt[0] + ... + cnt[i]: a CSR's row offsets from its row lengths
template <class In>
inline void offsets64(const In* cnt, i64* ptr, i64 n) {
    CK(cudaMemsetAsync(ptr, 0, sizeof(i64)));
    if (n) scan64(cnt, ptr + 1, n);
}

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

// The GPUs of the current call (UmapParams.devices; empty: the current device alone), set by the entry points
// (umap.cu) for their duration. The first one is current during the call: the graph, the coarsening and every
// layout below MULTI_MIN nodes run there; larger layouts are split over all of them (layout.cu).
thread_local std::vector<int> call_devices;
struct DeviceScope {  // devices[0] current for the call, the caller's device back afterwards
    int prev = -1;
    std::vector<int> saved;
    explicit DeviceScope(const UmapParams& p) {
        saved.swap(call_devices);
        call_devices.assign(p.devices, p.devices + (p.devices ? p.n_devices : 0));
        if (!call_devices.empty()) {
            CK(cudaGetDevice(&prev));
            CK(cudaSetDevice(call_devices[0]));
        }
    }
    ~DeviceScope() {
        if (prev >= 0) cudaSetDevice(prev);
        call_devices.swap(saved);
    }
};
// Peer access between every two of devs, where the hardware allows it, for the copies and for our pools' memory
// (pool memory is not mapped to a peer by cudaDeviceEnablePeerAccess alone). Without it the copies go through the
// host. Leaves devs[0] current.
inline void enable_peers(const std::vector<int>& devs) {
    std::vector<cudaMemPool_t> pools;
    for (int d : devs) {
        CK(cudaSetDevice(d));
        pools.push_back(pool());
    }
    for (size_t i = 0; i < devs.size(); ++i)
        for (size_t j = 0; j < devs.size(); ++j) {
            int ok = 0;
            if (i == j || cudaDeviceCanAccessPeer(&ok, devs[i], devs[j]) != cudaSuccess || !ok) continue;
            CK(cudaSetDevice(devs[i]));
            const cudaError_t e = cudaDeviceEnablePeerAccess(devs[j], 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) check(e, "cudaDeviceEnablePeerAccess");
            cudaGetLastError();
            cudaMemAccessDesc a = {};
            a.location.type = cudaMemLocationTypeDevice;
            a.location.id = devs[i];
            a.flags = cudaMemAccessFlagsProtReadWrite;
            CK(cudaMemPoolSetAccess(pools[j], &a, 1));  // device i reaches device j's pool
        }
    CK(cudaSetDevice(devs[0]));
}

constexpr int TPB = 256;
// at least one block: a launch of none fails ("invalid configuration argument"); every kernel checks its bound
inline unsigned blocks(i64 n) { return n > 0 ? (unsigned)((n + TPB - 1) / TPB) : 1u; }

}  // namespace
}  // namespace eu
