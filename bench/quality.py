"""Layout quality of eca-umap against umap-learn 0.6 (init="recursive", optimizer="adam") on the same graph and
parameters, several seeds each; brisc's old layout (umap 0.5) of the same data for context.

python bench/quality.py out.json data1.npz [data2.npz ...]   (umap-learn 0.6 on the path; env SEEDS, THREADS)
data.npz: X (Harmony coordinates), c_* (scanpy's connectivities), d_* (kNN table, rows of 16 with the cell
first), brisc_umap; data.labels.npy: the pipeline's Leiden (msp_leiden_r1.0). Layouts go to out.<data>.npz.

Metrics: knn = share of the 15 original-space neighbours among the 15 nearest in 2D; purity = share of the 15
nearest in 2D with the cell's Leiden label; rho = Spearman of Leiden centroid distances, original space vs 2D;
span = geometric mean of the 5-95 % ranges; edge = weighted median edge length / span; with r the distance of a cell
from the layout's median and r90 its 90th percentile, reach = max r / r90 and far = share of cells beyond 3 x r90
(groups thrown far from the rest, which span does not see). Times are indicative only.
"""

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from umap.umap_ import simplicial_set_embedding

import eca_umap

SEEDS = int(os.environ.get("SEEDS", 5))
THREADS = int(os.environ.get("THREADS", 8))
MIN_DIST = 0.5
K = 15


def metrics(Y, z, G, labels):
    n = Y.shape[0]
    X = z["X"]
    nx = z["d_idx"].reshape(n, -1)[:, 1 : K + 1]
    ny = cKDTree(Y).query(Y, k=K + 1)[1][:, 1:]
    knn = (nx[:, :, None] == ny[:, None, :]).any(2).mean()
    purity = (labels[ny] == labels[:, None]).mean()
    L = labels.max() + 1
    cnt = np.bincount(labels, minlength=L)[:, None]
    cx = np.stack([np.bincount(labels, X[:, d], L) for d in range(X.shape[1])], 1) / cnt
    cy = np.stack([np.bincount(labels, Y[:, d], L) for d in range(2)], 1) / cnt
    used = cnt[:, 0] > 0
    rho = spearmanr(pdist(cx[used]), pdist(cy[used])).statistic
    q = np.percentile(Y, [5, 95], axis=0)
    span = float(np.sqrt(np.prod(q[1] - q[0])))
    C = sp.triu(G, 1).tocoo()
    lens = np.linalg.norm(Y[C.row] - Y[C.col], axis=1)
    o = np.argsort(lens)
    cw = np.cumsum(C.data[o])
    edge = float(lens[o][np.searchsorted(cw, cw[-1] / 2)]) / span
    r = np.linalg.norm(Y - np.median(Y, 0), axis=1)
    r90 = np.quantile(r, 0.9)
    return dict(knn=float(knn), purity=float(purity), rho=float(rho), span=span, edge=edge,
                reach=float(r.max() / r90), far=float((r > 3 * r90).mean()))


def main(out, paths):
    a, b = eca_umap.find_ab_params(1.0, MIN_DIST)
    results = {}
    for path in paths:
        name = os.path.basename(path).removesuffix(".npz")
        z = np.load(path)
        n = z["X"].shape[0]
        G = sp.csr_matrix((z["c_w"], z["c_idx"], z["c_ptr"]), shape=(n, n))
        labels = np.load(path.removesuffix(".npz") + ".labels.npy").astype(np.int64)
        R = results[name] = {"n": n, "brisc": [metrics(z["brisc_umap"].astype(np.float32), z, G, labels)],
                             "umap06": [], "eca": []}
        layouts = {}
        if not results.get("_warm"):
            t = time.perf_counter()
            simplicial_set_embedding(z["X"], G, 2, 1.0, a, b, 1.0, 5, 20, "recursive", np.random.RandomState(0),
                                     "euclidean", {}, False, {}, False, parallel=True, compatibility_layout=False,
                                     optimizer="adam")
            results["_warm"] = time.perf_counter() - t
            print(f"umap-learn warm-up (numba compile + 20 epochs) {results['_warm']:.1f}s", flush=True)
        for seed in range(SEEDS):
            t = time.perf_counter()
            Y, _ = simplicial_set_embedding(z["X"], G, 2, 1.0, a, b, 1.0, 5, None, "recursive",
                                            np.random.RandomState(seed), "euclidean", {}, False, {}, False,
                                            parallel=True, compatibility_layout=False, optimizer="adam")
            dt = time.perf_counter() - t
            layouts[f"umap06_{seed}"] = Y = np.asarray(Y, np.float32)
            R["umap06"].append(dict(metrics(Y, z, G, labels), time=dt))
            t = time.perf_counter()
            Y = eca_umap.umap(z["X"], graph=G, min_dist=MIN_DIST, seed=seed, num_threads=THREADS)
            dt = time.perf_counter() - t
            layouts[f"eca_{seed}"] = Y
            R["eca"].append(dict(metrics(Y, z, G, labels), time=dt))
            print(name, seed, "umap06", R["umap06"][-1], "\n", name, seed, "eca   ", R["eca"][-1], flush=True)
        with open(out, "w") as f:
            json.dump(results, f, indent=1)
        np.savez(out.removesuffix(".json") + f".{name}.npz", **layouts)
        for key in ("knn", "purity", "rho", "span", "edge", "reach", "far", "time"):
            row = [f"{name:>10} {key:>6}"]
            for impl in ("brisc", "umap06", "eca"):
                v = np.array([r[key] for r in R[impl] if key in r])
                row.append(f"{impl} {v.mean():.4f} [{v.min():.4f}, {v.max():.4f}]" if v.size else f"{impl} -")
            print(" | ".join(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
