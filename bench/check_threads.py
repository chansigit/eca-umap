"""Same seed -> same layout whatever the number of threads; another seed -> another layout.
python bench/check_threads.py data.npz [threads ...]"""

import sys
import time

import numpy as np
import scipy.sparse as sp

import eca_umap

z = np.load(sys.argv[1])
n = z["X"].shape[0]
G = sp.csr_matrix((z["c_w"], z["c_idx"], z["c_ptr"]), shape=(n, n))
threads = [int(t) for t in sys.argv[2:]] or [1, 2, 3, 16]
print("kernel", eca_umap.kernel_name())
base = None
for t in threads:
    t0 = time.perf_counter()
    Y = eca_umap.umap(z["X"], graph=G, min_dist=0.5, seed=0, num_threads=t)
    dt = time.perf_counter() - t0
    if base is None:
        base = Y
    print(f"threads {t:>2}: {dt:6.2f}s  identical to the first: {np.array_equal(Y, base)}", flush=True)
Y1 = eca_umap.umap(z["X"], graph=G, min_dist=0.5, seed=1, num_threads=threads[-1])
print("seed 1 differs from seed 0:", not np.array_equal(Y1, base), "| finite:", np.isfinite(base).all())
