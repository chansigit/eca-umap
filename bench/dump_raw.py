"""Raw dump of one dataset for bench/kbench.cpp: python bench/dump_raw.py data.npz outdir
data.npz: X (the coordinates the anchor is taken from) and the fuzzy graph as c_ptr, c_idx, c_w."""

import os, sys
import numpy as np, scipy.sparse as sp
import eca_umap
z = np.load(sys.argv[1]); out = sys.argv[2]
X = np.asarray(z["X"]); n = X.shape[0]
G = sp.csr_matrix((z["c_w"], z["c_idx"], z["c_ptr"]), shape=(n, n))
G.sum_duplicates()
anchor, sample = eca_umap._anchor(X, 0)
a, b = eca_umap.find_ab_params(1.0, 0.5)
os.makedirs(out, exist_ok=True)
np.asarray(G.indptr, np.int64).tofile(f"{out}/ptr.bin")
np.asarray(G.indices, np.int32).tofile(f"{out}/idx.bin")
np.asarray(G.data, np.float32).tofile(f"{out}/w.bin")
anchor.tofile(f"{out}/anchor.bin")
m = 0 if sample is None else len(sample)
if m: np.asarray(sample, np.int64).tofile(f"{out}/sample.bin")
open(f"{out}/meta.txt", "w").write(f"{n} {m} {a!r} {b!r}\n")
print(out, n, m, a, b)
