"""One timed layout in a fresh process: python bench/speed_one.py impl data.npz threads [seed]
impl: eca (eca-umap on the given graph), umap06 (umap-learn 0.6 simplicial_set_embedding, recursive init + Adam,
same graph), brisc (brisc's UMAP of brisc's own neighbours, as cellgraph.graph ran it; needs eca-rsi on the path).
Prints one JSON line: wall and CPU seconds of the layout call, peak RSS of the process."""

import json
import os
import resource
import sys
import time

import numpy as np
import scipy.sparse as sp

impl, path, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
z = np.load(path)
X = np.ascontiguousarray(z["X"], dtype=np.float32)
n = X.shape[0]
G = sp.csr_matrix((z["c_w"], z["c_idx"], z["c_ptr"]), shape=(n, n))
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
extra = {}
if impl == "eca":
    import eca_umap

    eca_umap.umap(X[:2000], graph=G[:2000, :2000], seed=seed, num_threads=threads)  # warm (page in the library)
    t, c = time.perf_counter(), time.process_time()
    Y = eca_umap.umap(X, graph=G, min_dist=0.5, seed=seed, num_threads=threads)
    extra["kernel"] = eca_umap.kernel_name()
elif impl == "umap06":
    from umap.umap_ import find_ab_params, simplicial_set_embedding

    a, b = find_ab_params(1.0, 0.5)

    def run(g, x, epochs):
        return simplicial_set_embedding(x, g, 2, 1.0, a, b, 1.0, 5, epochs, "recursive", np.random.RandomState(seed),
                                        "euclidean", {}, False, {}, False, parallel=True, compatibility_layout=False,
                                        optimizer="adam")[0]

    t = time.perf_counter()
    run(G, X, 20)  # numba compile (cached on disk after the first run) + 20 epochs
    extra["warmup"] = time.perf_counter() - t
    t, c = time.perf_counter(), time.process_time()
    Y = run(G, X, None)
elif impl == "brisc":
    from cellgraph import _cells, _knn

    idx, dist, s = _knn(_cells(n, obsm={"pca": X}), 14)
    t, c = time.perf_counter(), time.process_time()
    Y = s.umap(QC_column=None).obsm["umap"]
else:
    raise SystemExit(f"unknown impl {impl}")
wall, cpu = time.perf_counter() - t, time.process_time() - c
print(json.dumps(dict(impl=impl, data=os.path.basename(path), n=n, threads=threads, seed=seed, wall=round(wall, 3),
                      cpu=round(cpu, 3), maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                      base_rss_mb=round(rss0 / 1024), finite=bool(np.isfinite(Y).all()), **extra)), flush=True)
