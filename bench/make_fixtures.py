"""Reference values from umap-learn 0.6 for tests/ (which then need no umap-learn):
python bench/make_fixtures.py tests/data/umap06.npz   (umap-learn 0.6 on the path)

- a kNN table of 600 points (self first) and umap-learn's fuzzy graph of it;
- umap-learn's coarsening of that graph (pruned as for 500 epochs): label propagation from the hubs eca-umap picks
  (umap-learn orders hubs of equal degree arbitrarily), leftovers, S = R^T W R and the transition graph;
- alpha schedules.
"""

import sys

import numpy as np
import scipy.sparse as sp
from umap import label_prop as lp
from umap import layouts
from umap.umap_ import fuzzy_simplicial_set

rng = np.random.default_rng(42)
n, k = 600, 12
centres = rng.normal(scale=6, size=(4, 8))
X = (centres[rng.integers(0, 4, n)] + rng.normal(size=(n, 8))).astype(np.float32)
d = np.linalg.norm(X[:, None] - X[None], axis=2)
idx = np.argsort(d, axis=1, kind="stable")[:, :k].astype(np.int64)
dist = np.take_along_axis(d, idx, 1).astype(np.float32)
idx[:, 0] = np.arange(n)
dist[:, 0] = 0.0
G, _, _ = fuzzy_simplicial_set(X, k, None, "euclidean", knn_indices=idx, knn_dists=dist)
G = G.tocsr()
G.sort_indices()

g = G.copy()
g.data[g.data < g.data.max() / 500.0] = 0.0
g.eliminate_zeros()
parts = 150
deg = np.zeros(n, np.float32)
for i in range(n):
    s = np.float32(0)
    for v in g.data[g.indptr[i] : g.indptr[i + 1]]:
        s = np.float32(s + v)
    deg[i] = s
labels = np.full(n, -1, np.int32)
labels[np.lexsort((np.arange(n), deg))[-parts:]] = np.arange(parts, dtype=np.int32)
rng_state = np.random.RandomState(0).randint(lp.INT32_MIN, lp.INT32_MAX, 3).astype(np.int64)
prev = np.sum(labels < 0)
for i in range(100):
    labels = lp.label_prop_iteration(g.indptr, g.indices, g.data, labels, rng_state)
    if i % 5 == 0:
        unl = np.sum(labels < 0)
        if unl == 0 or unl == prev:
            break
    prev = unl
labels = lp.remap_labels(lp.label_outliers(g.indptr, g.indices, labels, rng_state))
base_map, reduced = lp._coarsen_graph(g, labels)
S = lp._coarse_layout_graph(g, base_map, "transition").tocsr()
S.sort_indices()
T = lp._normalised_layout_edges(reduced, S, "transition")
alphas = {f"alpha_{E}_{a0}_{int(good)}": layouts._create_alpha_schedule("adam", E, a0, good)
          for E in (50, 98, 200, 500) for a0 in (0.5, 1.0) for good in (True, False)}
np.savez_compressed(sys.argv[1], X=X, knn_idx=idx, knn_dist=dist, G_ptr=G.indptr, G_idx=G.indices, G_w=G.data,
                    labels=labels, S_ptr=S.indptr, S_idx=S.indices, S_w=S.data, T_ptr=T.indptr, T_idx=T.indices,
                    T_w=T.data, parts=parts, **alphas)
print("graph", G.nnz, "pruned", g.nnz, "parts", parts, "S", S.nnz, "T", T.nnz)
