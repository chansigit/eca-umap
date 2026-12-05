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

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t n_) : n(n_) {
        if (n) CK(cudaMalloc(&p, n * sizeof(T)));
    }
    Dev(const T* h, size_t n_) : Dev(n_) {
        if (n) CK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Dev() {
        if (p) cudaFree(p);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    Dev(Dev&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    Dev& operator=(Dev&& o) noexcept {
        if (this != &o) {
            if (p) cudaFree(p);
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
