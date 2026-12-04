"""The optimized epoch kernel against the line-by-line port on the same schedule (kernel 2), from the same state, a few epochs.
python bench/check_kernel.py data.npz   (eca-umap only; no umap-learn needed)

Both kernels draw the same negatives, so they differ only by float math (polynomial log/exp/tanh, float32
coefficients); the layout's dynamics amplify that over epochs, so look at the first few.
"""

import sys

import numpy as np

from eca_umap import _core, find_ab_params

z = np.load(sys.argv[1])
n = z["X"].shape[0]
ptr, idx, w = np.asarray(z["c_ptr"], np.int64), z["c_idx"].astype(np.int32), z["c_w"].astype(np.float32)
keep = w >= w.max() / 200.0
rows = np.repeat(np.arange(n), np.diff(ptr))[keep]
ptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=n))]).astype(np.int64)
idx, w = idx[keep], w[keep]
a, b = find_ab_params(1.0, 0.5)
rng = np.random.default_rng(0)
xy0 = (rng.normal(size=(n, 2)) * np.log10(n) * 3).astype(np.float32)
span = np.subtract(*np.percentile(xy0, [95, 5], axis=0)).mean()
for nsel in (200_000, 2_000):
    for E in (2, 3, 5, 9, 17, 33):
        out = []
        for kernel in (2, 0):
            xy = xy0.copy()
            _core._optimize(ptr, idx, w, xy, a, b, E, 1.0, 1.0, 5, nsel, True, False, 7, 4, kernel)
            out.append(xy)
        d = np.abs(out[0] - out[1])
        moved = np.abs(out[0] - xy0).max()
        print(f"nsel {nsel:>6} epochs 1..{E - 1:<2}: max |optimized - port| {d.max():.2e} (median {np.median(d):.1e}); "
              f"largest move {moved:.2e}; layout span {span:.1f}", flush=True)
