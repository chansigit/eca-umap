"""The coarsening hierarchy of eca-umap against umap-learn 0.6's, level by level, on the same pruned graph.

Run with umap-learn 0.6 on the path:  python bench/check_levels.py data.npz
data.npz: X (n x d) and the fuzzy graph as c_ptr, c_idx, c_w (scanpy's connectivities).
Compares hub labels, label propagation, leftovers, S = R^T W R and the transition graph, bit for bit.
"""

import sys

import numpy as np
import scipy.sparse as sp
from umap import label_prop as lp

from eca_umap import _core


def pruned(z):
    n = z["X"].shape[0]
    g = sp.csr_matrix((z["c_w"], z["c_idx"], z["c_ptr"]), shape=(n, n)).copy()
    g.sum_duplicates()
    g.sort_indices()
    E = 500 if n <= 10000 else 200
    g.data[g.data < (g.data.max() / float(E))] = 0.0
    g.eliminate_zeros()
    return g


def reference_level(graph, layout_graph, parts):
    labels = np.full(graph.shape[0], -1, dtype=np.int32)
    degrees = np.squeeze(np.asarray(graph.sum(axis=1)))
    labels = lp.initialize_labels_from_hubs(labels, parts, degrees)
    rng_state = np.random.RandomState(0).randint(lp.INT32_MIN, lp.INT32_MAX, 3).astype(np.int64)
    prev = np.sum(labels < 0)
    n_iter = 0
    for i in range(100):
        n_iter += 1
        if layout_graph is not None:
            labels = lp.label_prop_iteration_share(graph.indptr, graph.indices, graph.data, labels, rng_state, 0.1)
        else:
            labels = lp.label_prop_iteration(graph.indptr, graph.indices, graph.data, labels, rng_state)
        if i % 5 == 0:
            unl = np.sum(labels < 0)
            if unl == 0 or unl == prev:
                break
        prev = unl
    after_lp = labels.copy()
    labels = lp.label_outliers(graph.indptr, graph.indices, labels, rng_state)
    labels = lp.remap_labels(labels)
    base_map, reduced = lp._coarsen_graph(graph, labels)
    S = lp._coarse_layout_graph(graph if layout_graph is None else layout_graph, base_map, "transition")
    T = lp._normalised_layout_edges(reduced, S, "transition")
    return labels, after_lp, S.tocsr(), T, n_iter


def main(path):
    z = np.load(path)
    g = pruned(z)
    n = g.shape[0]
    parts = min(max(1024, n // 4), n // 2)
    G, L = g, None  # reference
    mine_G, mine_L = (np.asarray(g.indptr, np.int64), g.indices.astype(np.int32), g.data.astype(np.float32)), None
    depth = 1
    while G.shape[0] > 1024:
        parts = max(2, min(parts, G.shape[0] // 2))
        labels, after_lp, S, T, it = reference_level(G, L, parts)
        C = _core._coarsen(*mine_G, mine_L, parts, 1, 4)
        S.sort_indices()
        sp_, si, sw = C["S"]
        tp, ti, tw = C["T"]
        lab_eq = np.array_equal(labels, C["labels"])
        S_eq = np.array_equal(S.indptr, sp_) and np.array_equal(S.indices, si) and np.array_equal(S.data, sw)
        T_eq = np.array_equal(T.indptr, tp) and np.array_equal(T.indices, ti) and np.array_equal(T.data, tw)
        print(
            f"depth {depth}: {G.shape[0]} nodes -> {parts} parts | labels equal {lab_eq} "
            f"(differ {np.sum(labels != C['labels'])}) | S equal {S_eq} | T equal {T_eq} | "
            f"propagated ref {np.sum(after_lp >= 0) - parts} ours {C['propagated']} | iterations ref {it} ours "
            f"{C['iterations']} | leftovers ours {C['outliers']} + random {C['random']}",
            flush=True,
        )
        if not lab_eq:
            # same partition with parts numbered differently? (hubs of equal degree are ordered arbitrarily)
            pairs = set(zip(labels.tolist(), C["labels"].tolist()))
            a, b = zip(*pairs)
            bij = len(pairs) == len(set(a)) == len(set(b))
            perm = np.empty(parts, np.int64)
            perm[list(a)] = list(b)
            P = sp.csr_matrix((np.ones(parts), (np.arange(parts), perm)), shape=(parts, parts))
            S2 = (P.T @ S @ P).tocsr()
            S2.sort_indices()
            T2 = (P.T @ T.astype(np.float64) @ P).tocsr().astype(np.float32)
            T2.sort_indices()
            print(f"   same partition renumbered: {bij}, parts renumbered {sum(x != y for x, y in pairs)}; "
                  f"S equal after renumbering {np.array_equal(S2.data, sw) and np.array_equal(S2.indices, si)}; "
                  f"T equal {np.array_equal(T2.data, tw) and np.array_equal(T2.indices, ti)}", flush=True)
        G, L = T, S
        mine_G = (np.asarray(T.indptr, np.int64), T.indices.astype(np.int32), T.data.astype(np.float32))
        mine_L = (np.asarray(S.indptr, np.int64), S.indices.astype(np.int32), S.data.astype(np.float64))
        parts //= 4
        depth += 1


if __name__ == "__main__":
    main(sys.argv[1])
