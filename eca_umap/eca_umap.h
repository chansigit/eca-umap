/* eca-umap's C interface (libeca_umap.so beside this header, since 0.1.5): the fuzzy graph of a kNN table and the
 * UMAP layout of a graph, on the CPU, the same code as the Python package of the same version and the same bits.
 *
 * Every function is pure and reentrant: inputs are only read, outputs are caller-allocated. Results do not depend
 * on the number of threads. The epoch kernel is chosen for the CPU at run time (ECA_UMAP_ARCH=sse2|avx2|znver2|
 * avx512|znver4 forces one; the four built for AVX2 and later give the same bits, the
 * baseline sse2 one, chosen only on CPUs without AVX2, other bits). When threads equals the number of CPUs the calling thread
 * may run on, eca_umap_layout pins one thread per CPU for the call and gives the CPU set back before it returns.
 * The functions check scalar arguments only; the caller checks the arrays as each function says.
 */
#ifndef ECA_UMAP_H
#define ECA_UMAP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ECA_UMAP_ABI 1 /* raised when a signature or a contract below changes */

int eca_umap_abi(void);
const char *eca_umap_version(void); /* the package's version, e.g. "0.1.5" */
/* NULL when the library can run here; else why not (e.g. a bad ECA_UMAP_ARCH) */
const char *eca_umap_init(void);

/* umap-learn's fuzzy simplicial set of a kNN table (n x k, row-major): knn_idx in [-1, n), -1 = no neighbour, no
 * index twice in a row; knn_dist finite and >= 0 (the caller checks). By umap-learn's convention each row starts
 * with the node itself; fix_self_nn != 0: the table holds neighbours only and each row gets itself first.
 * Writes the symmetric graph as canonical CSR (rows sorted, no duplicates): ptr n + 1, idx and w cap each.
 * Returns its number of entries; -(the number needed) when cap is smaller, nothing written (2 * n * k is always
 * enough); -1 on any other error, err then says why (an entry count is even, so -1 is never a count). */
int64_t eca_umap_fuzzy_graph(const int32_t *knn_idx, const float *knn_dist, int64_t n, int k, int fix_self_nn,
                             int threads, int64_t *ptr, int32_t *idx, float *w, int64_t cap, char *err, int errlen);

/* The UMAP layout (xy, n x 2 float32) of a symmetric graph given as canonical CSR (ptr n + 1 from 0, idx in [0, n),
 * w finite and >= 0) and of data (n x d, d >= 2, finite: PCA or batch-corrected coordinates), which only orients
 * it. The arguments are those of the Python package's eca_umap.umap(); n_epochs -1: its default (500 up to 10,000
 * nodes, else 1200). Nodes without edges get NaN. Returns 0; 1 for an argument out of range, 2 out of memory, 3 any
 * other failure, err then says why. */
int eca_umap_layout(const float *data, int64_t n, int d, const int64_t *ptr, const int32_t *idx, const float *w,
                    double min_dist, double spread, int n_epochs, double init_scale, double learning_rate,
                    double repulsion_strength, int negative_sample_rate, int64_t negative_selection_range,
                    uint64_t seed, int threads, float *xy, char *err, int errlen);

#ifdef __cplusplus
}
#endif
#endif
