"""An m-fold lift of a kNN table: the test input of 0.1.4 at 1e7 to 1e8 cells (plan 2026-12-06).

python lift.py <knn.npz (idx, dist: n x k, self first)> <data.npz (X)> <m> <out dir>
writes <out>/idx.npy (int32), dist.npy (float32), X.npy (float32, 2 columns), m n rows.

Copy c of cell i is node c n + i. Neighbour j of i points into copy (c + s) mod m, s = h(min(i, j), max(i, j)) mod m
for i < j and its negative for i > j (0 for the cell itself): a mutual pair stays mutual, between the same copies.
Every copy looks like the original locally, and the copies are mixed, so the graph does not fall apart into m
pieces (noisy copies of the cells do beyond about 10 copies: every cell's neighbours become its own copies). The
distances get +-5 % (hashed, then each row sorted again), X the original's first two columns plus 1 % noise (it only
orients the layout)."""

import os
import sys

import numpy as np

src, data, m, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
z = np.load(src)
idx, dist = z["idx"], z["dist"]
n, k = idx.shape
X = np.load(data)["X"][:, :2].astype(np.float32)
os.makedirs(out, exist_ok=True)


def mix(x):  # splitmix64 finalizer, uint64 arrays
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(
        0xFFFFFFFFFFFFFFFF
    )
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(
        0xFFFFFFFFFFFFFFFF
    )
    return x ^ (x >> np.uint64(31))


i = np.arange(n, dtype=np.int64)[:, None]
j = idx.astype(np.int64)
lo, hi = np.minimum(i, j), np.maximum(i, j)
h = (mix((lo * n + hi).astype(np.uint64)) % np.uint64(m)).astype(np.int64)
s = np.where(i < j, h, np.where(i > j, (m - h) % m, 0))
if m * n >= 2**31:
    raise SystemExit("too many rows for int32 ids")
I = np.lib.format.open_memmap(f"{out}/idx.npy", "w+", np.int32, (m * n, k))
D = np.lib.format.open_memmap(f"{out}/dist.npy", "w+", np.float32, (m * n, k))
Y = np.lib.format.open_memmap(f"{out}/X.npy", "w+", np.float32, (m * n, 2))
scale = np.abs(X).mean()
for c in range(m):
    ii = (((c + s) % m) * n + j).astype(np.int32)
    e = mix(
        (np.uint64(c) * np.uint64(n * k) + np.arange(n * k, dtype=np.uint64)).reshape(
            n, k
        )
    )
    u = (e >> np.uint64(11)).astype(np.float64) / 2.0**53 * 2 - 1
    dd = (dist * (1 + 0.05 * u)).astype(np.float32)
    dd[:, 0] = dist[:, 0]  # the cell itself stays first, at its distance
    o = np.argsort(dd, axis=1, kind="stable")
    I[c * n : (c + 1) * n] = np.take_along_axis(ii, o, 1)
    D[c * n : (c + 1) * n] = np.take_along_axis(dd, o, 1)
    noise = mix(
        np.uint64(c + 1) * np.uint64(2 * n) + np.arange(2 * n, dtype=np.uint64)
    ) >> np.uint64(11)
    Y[c * n : (c + 1) * n] = (
        X
        + (noise.astype(np.float64) / 2.0**53 - 0.5).reshape(n, 2).astype(np.float32)
        * 0.02
        * scale
    )
I.flush()
D.flush()
Y.flush()
print(f"{m} copies of {n} cells: {m * n} rows, k {k} -> {out}", flush=True)
