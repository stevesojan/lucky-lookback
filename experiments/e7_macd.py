"""E7: two-dial sweep (MACD = EMA_fast - EMA_slow of price), fast 3..30, slow 10..200 (step 2), slow >= 2 fast.
Linear sizing: Gaussian kinematic formula (expected Euler characteristic) with Lipschitz-Killing curvatures from the
closed-form kernel: P ~ Phibar(u) + L1 e^{-u^2/2}/(2pi) + L2 u e^{-u^2/2}/(2pi)^{3/2}, L1 = half boundary length,
L2 = area, both in the metric induced by the kernel (coordinates ln fast, ln slow).
Checked against simulation on (i) a fine log grid (tests the formula) and (ii) the integer practitioner grid.
Sign sizing: simulation only (rough field).
"""
from common import RES, CACHE
import sys, time
import numpy as np
from math import pi, sqrt, log
from lee import core as C

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 400_000
rng = np.random.default_rng(7007)


def beta(nv):
    return (nv - 1) / (nv + 1)


def gfun(a, b):
    return a * b / (1 - a * b)


def kpair(f1, s1, f2, s2):
    """Kernel between MACD settings (elementwise arrays), real-valued lookbacks allowed."""
    bf1, bs1, bf2, bs2 = beta(f1), beta(s1), beta(f2), beta(s2)
    c12 = gfun(bs1, bs2) - gfun(bs1, bf2) - gfun(bf1, bs2) + gfun(bf1, bf2)
    c11 = gfun(bs1, bs1) - 2 * gfun(bs1, bf1) + gfun(bf1, bf1)
    c22 = gfun(bs2, bs2) - 2 * gfun(bs2, bf2) + gfun(bf2, bf2)
    return c12 / np.sqrt(c11 * c22)


def metric(a, b, h=1e-3):
    """Induced metric g_ij at (a, b) = (ln fast, ln slow), by central differences of the kernel."""
    e = np.array([[h, 0.0], [0.0, h]])
    G = np.empty(a.shape + (2, 2))
    for i in range(2):
        for j in range(2):
            def K(si, sj):
                p1 = (a + si * e[i, 0], b + si * e[i, 1]); p2 = (a + sj * e[j, 0], b + sj * e[j, 1])
                return kpair(np.exp(p1[0]), np.exp(p1[1]), np.exp(p2[0]), np.exp(p2[1]))
            G[..., i, j] = (K(1, 1) - K(1, -1) - K(-1, 1) + K(-1, -1)) / (4 * h * h)
    return G


def lkc():
    a0, a1, b0, b1 = log(3), log(30), log(10), log(200)
    A = np.linspace(a0, a1, 600); Bv = np.linspace(b0, b1, 900)
    AA, BB = np.meshgrid(A, Bv, indexing="ij")
    mask = BB >= np.maximum(b0, AA + log(2))
    G = metric(AA, BB)
    det = G[..., 0, 0] * G[..., 1, 1] - G[..., 0, 1] ** 2
    area = float(np.sum(np.sqrt(np.clip(det, 0, None)) * mask) * (A[1] - A[0]) * (Bv[1] - Bv[0]))
    verts = [(a0, b0), (log(5), b0), (a1, a1 + log(2)), (a1, b1), (a0, b1), (a0, b0)]
    per = 0.0
    for (p, q), (r, s) in zip(verts[:-1], verts[1:]):
        tt = np.linspace(0, 1, 4001)
        aa = p + (r - p) * tt; bb = q + (s - q) * tt
        Gl = metric(aa, bb); v = np.array([r - p, s - q])
        speed = np.sqrt(np.einsum("ni,nij,nj->n", np.broadcast_to(v, (len(tt), 2)), Gl, np.broadcast_to(v, (len(tt), 2))))
        per += float(np.trapezoid(speed, tt))
    return area, per


def gkf(u, area, per):
    return C.Phibar(u) + 0.5 * per * np.exp(-u * u / 2) / (2 * pi) + area * u * np.exp(-u * u / 2) / (2 * pi) ** 1.5


def grid_points(kind):
    if kind == "integer":
        pts = [(f, s) for f in range(3, 31) for s in range(10, 201, 2) if s >= 2 * f]
    else:
        pts = [(f, s) for f in np.geomspace(3, 30, 45) for s in np.geomspace(10, 200, 70) if s >= max(10, 2 * f)]
    P = np.array(pts, float)
    return P[:, 0], P[:, 1]


if __name__ == "__main__":
    t0 = time.time()
    area, per = lkc()
    lines = [f"E7 MACD two-dial sweep. Induced-metric area L2 = {area:.3f}, boundary length = {per:.3f} (L1 = {per/2:.3f})"]
    for kind in ("fine-log", "integer"):
        f, s = grid_points(kind)
        R = C.macd_corr(f, s)
        for sz in (("linear",) if kind == "fine-log" else ("linear", "sign")):
            K = C.field_kernel(R, sz)
            reps = REPS if sz == "linear" else REPS // 4
            mx = C.sim_max(K, reps, rng, chunk=20_000)
            row = []
            for u in (2.5, 3.0, 3.5):
                p = float((mx >= u).mean())
                g = gkf(u, area, per) if sz == "linear" else np.nan
                row.append(f"u={u}: sim {p:.4f}" + (f" GKF {g:.4f} ({(g/p-1)*100:+.1f}%)" if sz == "linear" else ""))
            lines.append(f"  {kind:8} {len(f):5d} pts {sz:6} " + "  ".join(row) + f"  [5% crit {np.quantile(mx, 0.95):.3f}]")
            print(lines[-1], flush=True)
    (RES / "E7_summary.txt").write_text("\n".join(lines) + f"\nE7 done in {time.time()-t0:.0f}s\n")
    print(f"E7 done in {time.time()-t0:.0f}s")
