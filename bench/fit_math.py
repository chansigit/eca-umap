"""Fits of the kernel's log2, exp2 and tanh approximations, and the float32 error of the whole force coefficients
they give, against float64 (docs/experiments.md, "Lower-degree math"). No eca_umap needed: python bench/fit_math.py

log2(1 + x) = x P(x) on [sqrt(1/2) - 1, sqrt(2) - 1] (absolute error), 2^f on [-1/2, 1/2] (relative), tanh(u)/u as
p(u^2)/q(u^2) on [0, C] (relative): minimax by Lawson-reweighted least squares, rounded to float32, evaluated by
Estrin's scheme in float32. The kernel's constants are these fits, printed to 10 digits.
"""

import math
import numpy as np

f32 = np.float32


def lawson(V, y, w, iters=80):
    c = np.linalg.lstsq(V * w[:, None], y * w, rcond=None)[0]
    wl = np.ones_like(y) / len(y)
    for _ in range(iters):
        e = np.abs((V @ c - y) * w)
        wl = wl * (e / e.max() + 1e-12)
        wl /= wl.sum()
        sw = w * np.sqrt(wl)
        c = np.linalg.lstsq(V * sw[:, None], y * sw, rcond=None)[0]
    return c


def estrin(c, x):
    """float32 Estrin evaluation of sum c_i x^i (c already float32)."""
    x = f32(x) if np.isscalar(x) else x.astype(f32)
    terms = [c[i] + c[i + 1] * x if i + 1 < len(c) else np.full_like(x, c[i]) for i in range(0, len(c), 2)]
    terms = [t.astype(f32) for t in terms]
    p = x * x
    while len(terms) > 1:
        terms = [(terms[i] + terms[i + 1] * p).astype(f32) if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
        p = (p * p).astype(f32)
    return terms[0]


N = 20000
lo, hi = math.sqrt(0.5) - 1, math.sqrt(2) - 1
xc = (lo + hi) / 2 + (hi - lo) / 2 * np.cos(np.pi * (np.arange(N) + 0.5) / N)
xt = np.linspace(lo, hi, 400001).astype(f32)
LOG2 = {}
for d in (3, 4, 6):
    c = lawson(np.vander(xc, d + 1, increasing=True), np.log2(1 + xc) / xc, np.abs(xc)).astype(f32)
    p = (estrin(c, xt) * xt).astype(f32)
    err = np.abs(p.astype(np.float64) - np.log2(1 + xt.astype(np.float64))).max()
    LOG2[d] = c
    print(f"log2 x*P{d}: abs err {err:.2e}  ", ", ".join(f"{v:.9e}f" for v in c))
fc = 0.5 * np.cos(np.pi * (np.arange(N) + 0.5) / N)
ft = np.linspace(-0.5, 0.5, 400001).astype(f32)
EXP2 = {}
for d in (3, 4, 5):
    c = lawson(np.vander(fc, d + 1, increasing=True), np.exp2(fc), 1 / np.exp2(fc)).astype(f32)
    q = estrin(c, ft)
    err = (np.abs(q.astype(np.float64) - np.exp2(ft.astype(np.float64))) / np.exp2(ft.astype(np.float64))).max()
    EXP2[d] = c
    print(f"exp2 Q{d}: rel err {err:.2e}  ", ", ".join(f"{v:.9e}f" for v in c))

# tanh(u)/u = p(v)/q(v), v = u^2, on [0, C^2]; relative error. Linearized (p - f q) with q(0) = 1, iterated.
def fit_rational(C, m, n, iters=40):
    v = (C * C) / 2 * (1 - np.cos(np.pi * (np.arange(N) + 0.5) / N))
    u = np.sqrt(v)
    f = np.where(u > 0, np.tanh(u) / np.where(u > 0, u, 1), 1.0)
    Vp = np.vander(v, m + 1, increasing=True)
    Vq = np.vander(v, n + 1, increasing=True)[:, 1:]
    qprev = np.ones_like(v)
    wl = np.ones_like(v) / N
    for it in range(iters):
        # p(v) - f (1 + sum b_j v^j) = 0  ->  [Vp, -f Vq] [a; b] = f, weighted by 1/(f qprev)
        A = np.hstack([Vp, -f[:, None] * Vq])
        w = 1 / (np.abs(f) * np.abs(qprev)) * np.sqrt(wl)
        sol = np.linalg.lstsq(A * w[:, None], f * w, rcond=None)[0]
        a, b = sol[: m + 1], np.concatenate([[1.0], sol[m + 1:]])
        qprev = np.vander(v, n + 1, increasing=True) @ b
        e = np.abs((Vp @ a) / qprev - f) / np.abs(f)
        wl = wl * (e / e.max() + 1e-12)
        wl /= wl.sum()
    return a.astype(f32), b.astype(f32)


def tanh_err(a, b, C):
    u = np.linspace(0, C, 400001)
    v = (u * u).astype(f32)
    r = (estrin(a, v) / estrin(b, v)).astype(f32)
    f = np.where(u > 0, np.tanh(u) / np.where(u > 0, u, 1), 1.0)
    return (np.abs(r.astype(np.float64) - f) / f).max()


TANH = {}
for C in (4.97, 7.90531110763549805):
    tail = 1 - math.tanh(C)
    for m, n in ((2, 1), (2, 2), (3, 1), (3, 2), (4, 2), (6, 3)):
        a, b = fit_rational(C, m, n)
        e = tanh_err(a, b, C)
        TANH[(C, m, n)] = (a, b)
        print(f"tanh(u)/u on u<={C:.2f} (1-tanh(C) {tail:.1e}): p{m}/q{n} rel err {e:.2e}  p", ", ".join(f"{v:.9e}f" for v in a),
              " q", ", ".join(f"{v:.9e}f" for v in b))

def log2_(s, c):
    bits = s.view(np.uint32)
    e = ((bits - np.uint32(0x3F3504F3)).view(np.int32) >> 23)
    x = ((bits - (e.astype(np.uint32) << np.uint32(23))).view(f32) - f32(1)).astype(f32)
    return (e.astype(f32) + x * estrin(c, x)).astype(f32)


def exp2_(y, c):
    y = np.clip(y, f32(-125), f32(126)).astype(f32)
    t = (y + f32(12582912.0)).astype(f32)
    f = (y - (t - f32(12582912.0))).astype(f32)
    n = t.view(np.int32) - np.int32(0x4B400000)
    q = estrin(c, f)
    return (q.view(np.uint32) + (n.astype(np.uint32) << np.uint32(23))).view(f32)


EIGEN_P = np.array([4.89352455891786e-03, 6.37261928875436e-04, 1.48572235717979e-05, 5.12229709037114e-08,
                    -8.60467152213735e-11, 2.00018790482477e-13, -2.76076847742355e-16], f32)
EIGEN_Q = np.array([4.89352518554385e-03, 2.26843463243900e-03, 1.18534705686654e-04, 1.19825839466702e-06], f32)


def forces(s, a, b, gamma, att_scale, L, E, TP, TQ, C):
    ss = np.maximum(s, f32(1e-30)).astype(f32)
    sb = exp2_((f32(b) * log2_(ss, L)).astype(f32), E)
    att_k = f32(-2.0 * a * b * att_scale)
    att = (att_k * sb / (ss * (f32(a) * sb + f32(1)))).astype(f32)
    K = f32(2.0 * gamma * b)
    ig = f32(1.0 / gamma)
    gcap = f32(min(gamma, 16.0))
    gi = f32(gcap * ig)
    g = (K / ((ss + f32(0.001)) * (f32(a) * sb + f32(1)))).astype(f32)
    u2 = (g * g * ss * ig * ig).astype(f32)
    v = np.minimum(u2, f32(C * C)).astype(f32)
    rep = np.where(u2 <= f32(C * C), (gi * g * (estrin(TP, v) / estrin(TQ, v))).astype(f32), (gcap / np.sqrt(ss)).astype(f32))
    # exact
    sd = s.astype(np.float64)
    sbd = sd ** b
    attd = -2.0 * a * b * att_scale * sbd / (sd * (a * sbd + 1))
    gd = 2.0 * gamma * b / ((sd + 0.001) * (a * sbd + 1))
    ud = gd * np.sqrt(sd) / gamma
    repd = min(gamma, 16.0) * np.tanh(ud) / np.sqrt(sd)
    return (np.abs(att / attd - 1).max(), np.abs(rep / repd - 1).max(), np.abs(sb / sbd - 1).max())


s = np.logspace(-6, 5, 400001).astype(f32)
cur = dict(L=LOG2[6], E=EXP2[5], TP=EIGEN_P, TQ=EIGEN_Q, C=7.90531110763549805)
opts = {
    "before lp (log2 P6, exp2 Q5, tanh Eigen 6/3, C 7.9)": cur,
    "A (log2 P3, exp2 Q3, tanh 2/2, C 4.97)": dict(L=LOG2[3], E=EXP2[3], TP=TANH[(4.97, 2, 2)][0], TQ=TANH[(4.97, 2, 2)][1], C=4.97),
    "B, the kernel since lp (log2 P4, exp2 Q3, tanh 2/2, C 4.97)": dict(L=LOG2[4], E=EXP2[3], TP=TANH[(4.97, 2, 2)][0], TQ=TANH[(4.97, 2, 2)][1], C=4.97),
    "C (log2 P3, exp2 Q4, tanh 2/2, C 4.97)": dict(L=LOG2[3], E=EXP2[4], TP=TANH[(4.97, 2, 2)][0], TQ=TANH[(4.97, 2, 2)][1], C=4.97),
}
cases = [("main md0.5", 0.583, 1.3342, 1.0, 1.0), ("main md0.1", 1.5769, 0.8951, 1.0, 1.0),
         ("level1 md0.5", 0.583 ** 0.25, 1.3342 ** 0.25, 4.0, 1.0), ("small md0.5", 0.583, 1.3342, 1.0, 0.5)]
for name, o in opts.items():
    print(name)
    for cname, a, b, gamma, sc in cases:
        ea, er, eb = forces(s, a, b, gamma, sc, **o)
        print(f"   {cname:13s} s^b {eb:.1e}  attraction {ea:.1e}  repulsion {er:.1e}")
