"""Pieces of eca-umap against umap-learn 0.6 (on the path): alpha schedules, epochs per sample, the per-edge
schedule (counters vs closed form), layout expansion and the Procrustes rotation.  python bench/check_parts.py"""

import numpy as np
from umap import label_prop as lp
from umap import layouts
from umap.utils import make_epochs_per_sample

from eca_umap import _core

rng = np.random.default_rng(0)

# alpha schedules
worst = 0.0
for E in (50, 70, 98, 138, 195, 200, 275, 500, 7, 1, 2):
    for a0 in (0.5, 1.0, 0.3):
        for good in (True, False):
            ref = layouts._create_alpha_schedule("adam", E, a0, good)
            worst = max(worst, np.abs(ref - _core._alpha_schedule(E, a0, good)).max() if E else 0)
print("alpha schedules: max difference", worst)

# per-edge schedule: our port of the counters vs umap-learn's counters vs the closed form
w = np.concatenate([rng.random(200000).astype(np.float32), np.float32([1.0, 0.5, 0.25, 1 / 3, 0.2, 0.005])])
for E, nsr in ((200, 5), (500, 5), (50, 1), (138, 1)):
    eps = make_epochs_per_sample(w, E)
    f_ref = np.zeros(w.size, np.int64)
    g_ref = np.zeros(w.size, np.int64)
    ns, en = eps.copy(), eps / nsr
    en *= 1.5
    nn = en.copy()
    for n in range(E):
        fire = ns <= n
        f_ref += fire
        ns[fire] += eps[fire]
        k = ((n - nn[fire]) / en[fire]).astype(np.int64)
        g_ref[fire] += k
        nn[fire] += k * en[fire]
    f_c, g_c = _core._schedule(w, E, nsr, True)
    f_x, g_x = _core._schedule(w, E, nsr, False)
    print(f"schedule E={E} nsr={nsr}: counters port == umap-learn: {np.array_equal(f_c, f_ref) and np.array_equal(g_c, g_ref)}; "
          f"closed form: firings differ on {np.sum(f_x != f_ref)} edges (max {np.abs(f_x - f_ref).max()}), "
          f"negatives on {np.sum(g_x != g_ref)} (max {np.abs(g_x - g_ref).max()}) of {w.size}; "
          f"totals {f_ref.sum()}/{f_x.sum()} firings, {g_ref.sum()}/{g_x.sum()} negatives")

# expansion
n, parts = 5000, 700
import scipy.sparse as sp
A = sp.random(n, n, density=0.004, random_state=1, dtype=np.float32, format="csr")
A = (A + A.T).tocsr()
A.sort_indices()
labels = rng.integers(0, parts, n).astype(np.int32)
Y = rng.normal(size=(parts, 2)).astype(np.float32)
ref = lp._expand_layout(A.indptr, A.indices, A.data, labels, Y)
ours = _core._expand(A.indptr.astype(np.int64), A.indices.astype(np.int32), A.data, labels, Y, 4)
print("expansion: bit-identical", np.array_equal(ref, ours), "max", np.abs(ref - ours).max())

# Procrustes
worst = 0.0
for t in range(200):
    m = int(rng.integers(5, 3000))
    e1 = rng.normal(size=(m, 2)).astype(np.float32) * rng.uniform(0.1, 10, 2).astype(np.float32)
    th = rng.uniform(-np.pi, np.pi)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    e2 = (e1 @ R.T + rng.normal(scale=rng.uniform(0, 3), size=(m, 2))).astype(np.float32) + 5
    ref = lp.procrustes_align(e1, e2)
    ours = _core._procrustes(e1, e2)
    worst = max(worst, np.abs(ref - ours).max())
print("procrustes rotation: max difference", worst)
