"""Check the regularity conditions of Proposition (two-dial sweeps) on the MACD domain of Section 7.3.

Domain D in (a, b) = (ln n_fast, ln n_slow): a in [ln 3, ln 30], b in [ln 10, ln 200], b >= a + ln 2.
The null dimmer field is Z(a, b) = <v(a, b), W> with v = theta / ||theta|| in l2 and W white noise, where
theta_j = tanh(b/2)^(j+1) - tanh(a/2)^(j+1) (since beta_n = (n-1)/(n+1) = tanh(ln n / 2)).
So Cov of (Z, dZ, d2Z) is the Gram matrix of (v, dv, d2v). We report, over a fine mesh of D,
  (1) the smallest eigenvalue of the induced metric g = Cov(grad Z)            (gradient non-degeneracy),
  (2) the smallest eigenvalue of the correlation matrix of (Z, grad Z, Hess Z)  (joint non-degeneracy),
  (3) the largest correlation between two settings at least 0.05 apart in (a, b) (correlation one only on the diagonal).
Derivatives of v use central differences with step h on the vector itself (error O(h^2)).
"""
import numpy as np
from math import log

J = 8000
j1 = np.arange(1, J + 1, dtype=float)
H = 1e-4


def v(a, b):
    th = np.tanh(b / 2) ** j1 - np.tanh(a / 2) ** j1
    return th / np.linalg.norm(th)


def jet(a, b, h=H):
    """v, dv/da, dv/db, d2v/da2, d2v/dadb, d2v/db2 at (a, b)."""
    f = {(i, k): v(a + i * h, b + k * h) for i in (-1, 0, 1) for k in (-1, 0, 1)}
    va, vb = (f[1, 0] - f[-1, 0]) / (2 * h), (f[0, 1] - f[0, -1]) / (2 * h)
    vaa = (f[1, 0] - 2 * f[0, 0] + f[-1, 0]) / h ** 2
    vbb = (f[0, 1] - 2 * f[0, 0] + f[0, -1]) / h ** 2
    vab = (f[1, 1] - f[1, -1] - f[-1, 1] + f[-1, -1]) / (4 * h ** 2)
    return np.stack([f[0, 0], va, vb, vaa, vab, vbb])


def in_domain(a, b):
    return (log(3) - 1e-12 <= a <= log(30) + 1e-12 and log(10) - 1e-12 <= b <= log(200) + 1e-12
            and b >= a + log(2) - 1e-12)


if __name__ == "__main__":
    A = np.linspace(log(3), log(30), 41)
    B = np.linspace(log(10), log(200), 61)
    pts = [(a, b) for a in A for b in B if in_domain(a, b)]
    # add points on the slanted edge b = a + ln 2
    pts += [(a, a + log(2)) for a in A if in_domain(a, a + log(2))]
    lam_g, lam_joint, worst = [], [], None
    for a, b in pts:
        X = jet(a, b)
        G = X @ X.T                                    # Gram matrix = covariance of (Z, Za, Zb, Zaa, Zab, Zbb)
        g = G[1:3, 1:3]
        lam_g.append(np.linalg.eigvalsh(g)[0])
        d = np.sqrt(np.diag(G))
        lj = np.linalg.eigvalsh(G / np.outer(d, d))[0]
        lam_joint.append(lj)
        if worst is None or lj < worst[0]:
            worst = (lj, np.exp(a), np.exp(b))
    lam_g, lam_joint = np.array(lam_g), np.array(lam_joint)
    # correlation one only on the diagonal: max correlation between settings at least 0.05 apart
    V = np.array([v(a, b) for a, b in pts])
    P = np.array(pts)
    Kc = V @ V.T
    dist = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    far = dist >= 0.05
    lines = [
        f"MACD domain: fast 3-30, slow 10-200, slow >= 2 fast; {len(pts)} mesh points (incl. slanted edge)",
        f"smallest eigenvalue of the metric g over D: {lam_g.min():.4e} (median {np.median(lam_g):.4e})",
        f"smallest eigenvalue of corr(Z, grad Z, Hess Z) over D: {lam_joint.min():.4e} "
        f"at fast {worst[1]:.2f}, slow {worst[2]:.2f}",
        f"largest correlation between settings >= 0.05 apart in log coordinates: {Kc[far].max():.6f}",
    ]
    # step-size check for the finite differences
    a0, b0 = np.log(worst[1]), np.log(worst[2])
    for h in (2e-4, 5e-5):
        X = jet(a0, b0, h); G = X @ X.T; d = np.sqrt(np.diag(G))
        lines.append(f"  step check h={h:g}: smallest joint eigenvalue at the worst point {np.linalg.eigvalsh(G / np.outer(d, d))[0]:.4e}")
    out = "\n".join(lines)
    print(out)
    import pathlib
    pathlib.Path(__file__).with_suffix(".log").write_text(out + "\n")
