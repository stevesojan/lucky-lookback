"""Independent helpers for the second set of checks (do not depend on lee/ unless stated).

Methods deliberately differ from the main code:
- sizing kernels R_f(rho) by direct 2-D quadrature of E[(f(X)-f(Y))^2] in rotated coordinates (not a Mehler series);
- tail probabilities of maxima by the Naiman-Priebe / Adler-Blanchet-Liu importance-sampling estimator
  P(max Z >= u) = m * Phibar(u) * E[1/N_u | Z_I >= u, I uniform], with N_u = #{j : Z_j >= u};
- stationary processes on long uniform grids by circulant embedding (Dietrich-Newsam).
"""
import numpy as np
from math import sqrt, pi
from scipy.special import erfc, ndtri
from scipy.stats import norm
from scipy.interpolate import CubicSpline

SQ2PI = sqrt(2 * pi)


def Phibar(u):
    return 0.5 * erfc(np.asarray(u, float) / sqrt(2))


def phi(u):
    return np.exp(-np.asarray(u, float) ** 2 / 2) / SQ2PI


# ---------------------------------------------------------------- sizing functions
def sizing(name):
    if name == "linear":
        return lambda z: z
    if name == "sign":
        return np.sign
    if name.startswith("tanh"):
        k = float(name[4:]); return lambda z: np.tanh(k * z)
    if name.startswith("clip"):
        c = float(name[4:]); return lambda z: np.clip(z, -c, c)
    if name == "relu0":          # mean-zero, not odd: z^+ - phi(0)
        return lambda z: np.maximum(z, 0.0) - 1 / SQ2PI
    if name == "herm":           # mean-zero, not odd: He2 + 0.3 He1
        return lambda z: z * z - 1 + 0.3 * z
    if name == "shift1":         # NOT mean-zero: z + 1 (long-biased dimmer)
        return lambda z: z + 1.0
    if name == "cubic":          # odd, mean-zero: z + 0.5 z^3
        return lambda z: z + 0.5 * z ** 3
    raise ValueError(name)


def moments_1d(f, zmax=12.0, npts=2_400_001):
    z = np.linspace(-zmax, zmax, npts)
    w = phi(z) * (z[1] - z[0])
    fz = f(z)
    return float(np.sum(fz * w)), float(np.sum(fz * fz * w))


def kappa_quad(name, zmax=12.0, npts=2_400_001):
    """E f'(Z)^2 / E f(Z)^2 by quadrature with analytic derivatives (independent of lee)."""
    z = np.linspace(-zmax, zmax, npts); w = phi(z) * (z[1] - z[0])
    if name.startswith("tanh"):
        k = float(name[4:]); fp = k / np.cosh(k * z) ** 2; f = np.tanh(k * z)
    elif name.startswith("clip"):
        c = float(name[4:]); fp = (np.abs(z) < c).astype(float); f = np.clip(z, -c, c)
    elif name == "linear":
        fp = np.ones_like(z); f = z
    elif name == "cubic":
        fp = 1 + 1.5 * z * z; f = z + 0.5 * z ** 3
    else:
        raise ValueError(name)
    return float(np.sum(fp ** 2 * w) / np.sum(f ** 2 * w))


def one_minus_R(name, rho, hU=0.002, hV=0.004, L=9.0):
    """1 - R_f(rho) = E[(f(X)-f(Y))^2] / (2 E f^2 - 2 (E f)^2 * 0) ... computed for RAW second moments:
    R_f(rho) = E f(X) f(Y) / E f^2, so 1 - R = E (f(X)-f(Y))^2 / (2 E f^2).
    X = aU + bV, Y = aU - bV, a = sqrt((1+rho)/2), b = sqrt((1-rho)/2), U, V iid N(0,1). 2-D trapezoid."""
    f = sizing(name)
    a = sqrt((1 + rho) / 2); b = sqrt(max(1 - rho, 0.0) / 2)
    U = np.arange(-L, L + hU / 2, hU); V = np.arange(-L, L + hV / 2, hV)
    wU = phi(U) * hU; wV = phi(V) * hV
    _, ef2 = moments_1d(f)
    tot = 0.0
    for i0 in range(0, len(U), 500):
        uu = U[i0:i0 + 500, None]
        d = f(a * uu + b * V[None, :]) - f(a * uu - b * V[None, :])
        tot += float((wU[i0:i0 + 500, None] * (d * d) * wV[None, :]).sum())
    return tot / (2 * ef2)


class Kernel:
    """R_f(rho) for rho in [0, 1] from a table in theta = arccos(rho); q(theta) = (1-R)/(1-rho) is smooth."""

    def __init__(self, name, ntheta=70):
        self.name = name
        if name in ("linear", "sign", "herm", "shift1"):
            self.tab = None; return
        th = np.concatenate([[1e-3, 3e-3, 6e-3], np.linspace(0.01, pi / 2, ntheta)])
        rho = np.cos(th)
        q = np.array([one_minus_R(name, r) / (1 - r) for r in rho])
        self.th, self.q = th, q
        self.spl = CubicSpline(th, q)

    def __call__(self, rho):
        rho = np.clip(np.asarray(rho, float), -1, 1)
        if self.name == "linear":
            return rho.copy()
        if self.name == "sign":
            return (2 / pi) * np.arcsin(rho)
        if self.name == "herm":      # He2 + 0.3 He1: c1 = .09/2.09, c2 = 2/2.09
            return (0.09 * rho + 2 * rho ** 2) / 2.09
        if self.name == "shift1":    # z + 1: (1 + rho)/2
            return (1 + rho) / 2
        if (rho < 0).any():
            raise ValueError("table only for rho >= 0")
        th = np.arccos(rho)
        q = self.spl(np.clip(th, self.th[0], None))
        return 1 - q * (1 - rho)


# ---------------------------------------------------------------- Gaussian vectors
def sqrt_factor(K, tol=1e-12):
    K = (K + K.T) / 2
    w, V = np.linalg.eigh(K)
    keep = w > tol * w.max()
    return V[:, keep] * np.sqrt(w[keep])


def p_max_is(K, u, nsamp, rng, A=None, chunk=20000):
    """Importance-sampling estimate of P(max_j Z_j >= u), Z ~ N(0, K), unit variances. Returns (p, se)."""
    m = K.shape[0]
    if A is None:
        A = sqrt_factor(K)
    pu = float(Phibar(u))
    vals = []
    done = 0
    while done < nsamp:
        n = min(chunk, nsamp - done)
        I = rng.integers(0, m, n)
        zi = -ndtri(rng.random(n) * pu)                  # Z_I | Z_I >= u
        W = rng.standard_normal((n, A.shape[1])) @ A.T     # N(0, K)
        Z = W + K[I, :] * (zi - W[np.arange(n), I])[:, None]
        N = (Z >= u).sum(1)
        N = np.maximum(N, 1)
        vals.append(1.0 / N)
        done += n
    v = np.concatenate(vals)
    return m * pu * v.mean(), m * pu * v.std() / sqrt(len(v))


def p_max_mc(K, us, nsamp, rng, A=None, chunk=50000):
    """Plain Monte Carlo of P(max Z >= u) for several u."""
    if A is None:
        A = sqrt_factor(K)
    cnt = np.zeros(len(us)); done = 0
    us = np.asarray(us, float)
    while done < nsamp:
        n = min(chunk, nsamp - done)
        mx = (rng.standard_normal((n, A.shape[1])) @ A.T).max(1)
        cnt += (mx[:, None] >= us[None, :]).sum(0)
        done += n
    p = cnt / nsamp
    return p, np.sqrt(p * (1 - p) / nsamp)


def sim_max_mc(K, nsamp, rng, A=None, chunk=50000, dtype=np.float32):
    if A is None:
        A = sqrt_factor(K)
    A = A.astype(dtype)
    out = []; done = 0
    while done < nsamp:
        n = min(chunk, nsamp - done)
        out.append((rng.standard_normal((n, A.shape[1]), dtype=dtype) @ A.T).max(1))
        done += n
    return np.concatenate(out)


# ---------------------------------------------------------------- stationary processes on a long uniform grid
def circulant_sampler(cov_fn, N, delta):
    """Returns a function draw(rng) -> two independent length-N stationary paths with covariance cov_fn(k*delta)."""
    k = np.arange(N)
    c = cov_fn(k * delta)
    row = np.concatenate([c, c[-2:0:-1]])
    lam = np.fft.fft(row).real
    M = len(row)
    if lam.min() < -1e-8 * lam.max():
        raise ValueError(f"circulant embedding not PSD: min eig {lam.min():.3e}")
    lam = np.clip(lam, 0, None)
    sq = np.sqrt(lam / M)

    def draw(rng):
        z = rng.standard_normal(M) + 1j * rng.standard_normal(M)
        y = np.fft.fft(sq * z)
        return y.real[:N], y.imag[:N]
    return draw


# ---------------------------------------------------------------- EMA family
def ema_corr(n):
    n = np.asarray(n, float)
    return 2 * np.sqrt(np.outer(n, n)) / np.add.outer(n, n)


def gd(y):
    return 2 * np.arctan(np.tanh(np.asarray(y, float) / 2))


def H_series(eta, K=None):
    """Closed form claimed in the paper: (1/eta) exp(-2 sum_k Phibar(sqrt(k eta/2))/k)."""
    if K is None:
        K = int(max(2000, 400 / eta))
    k = np.arange(1, K + 1, dtype=float)
    s = np.sum(Phibar(np.sqrt(k * eta / 2)) / k)
    return float(np.exp(-2 * s) / eta)
