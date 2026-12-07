// Built without CUDA (no ECA_UMAP_CUDA at build time): the GPU entry points say so.
#include <stdexcept>

#include "../eca_umap.hpp"

namespace eu {

bool gpu_available(std::string* info) {
    if (info) *info = "eca-umap was built without CUDA";
    return false;
}

int gpu_count() { return 0; }

void gpu_optimize_layout(const Csr&, float*, const LayoutParams&) {
    throw std::runtime_error("eca-umap was built without CUDA");
}

Csr gpu_fuzzy_graph(i64, int, const void*, bool, const float*, bool) {
    throw std::runtime_error("eca-umap was built without CUDA");
}

Coarse gpu_coarsen(const Csr&, const CsrD*, i64, u64) {
    throw std::runtime_error("eca-umap was built without CUDA");
}

void gpu_umap_pruned(const Csr&, const std::vector<char>&, const float*, const i64*, i64, const UmapParams&, int,
                     float*) {
    throw std::runtime_error("eca-umap was built without CUDA");
}

void gpu_umap_knn(i64, int, const void*, bool, const float*, bool, const float*, const i64*, i64, const UmapParams&,
                  float*) {
    throw std::runtime_error("eca-umap was built without CUDA");
}

}  // namespace eu
