"""Core maths: rule-family kernels, sizing kernels, closed-form p-values, Gaussian-field simulation, plateau statistics.

Conventions
- Lookback n (days). EMA decay beta = (n-1)/(n+1). Signal = price - EMA(price) = sum_j beta^(j+1) r_(t-j).
- Sizing f maps the standardised signal to a position (linear = 'dimmer', sign = 'switch').
- Under the null (martingale-difference returns, constant variance), the t-stats over a sweep form a Gaussian field
  whose correlation is R_f(rho), where rho is the correlation of the raw signals.
"""
import numpy as np
from math import sqrt, pi, log
from scipy.special import erfc

SQ2PI = sqrt(2 * pi)


def Phibar(u):
    return 0.5 * erfc(np.asarray(u, float) / sqrt(2))


def phi(u):
    return np.exp(-np.asarray(u, float) ** 2 / 2) / SQ2PI


# ---------------------------------------------------------------- rule families (return weights)
def ema_beta(n):
    n = np.asarray(n, float)
    return (n - 1) / (n + 1)


def family_weights(family, n, J=None):
    """Discrete return weights theta_j (j = 0..) of signal = sum_j theta_j r_(t-j) for one lookback n."""
    n = int(round(n))
    if family == "sma":      # price - SMA(n): (n-1-j)/n, j = 0..n-2
        j = np.arange(n - 1)
        return (n - 1 - j) / n
    if family == "lma":      # price - LMA(n), LMA price weights proportional to (n-i)
        j = np.arange(n - 1)
        return (n - 1 - j) * (n - j) / (n * (n + 1))
    if family == "mom":      # P_t - P_(t-n)
        return np.ones(n)
    raise ValueError(family)


def family_corr(family, lookbacks):
    """Correlation of the raw signals across lookbacks under white-noise returns."""
    n = np.asarray(lookbacks, float)
    if family == "ema":
        b = ema_beta(n)
        G = np.outer(b, b) / (1 - np.outer(b, b))          # sum_j (b1 b2)^(j+1)
    else:
        W = [family_weights(family, k) for k in n]
        J = max(len(w) for w in W)
        M = np.zeros((len(n), J))
        for i, w in enumerate(W):
            M[i, :len(w)] = w
        G = M @ M.T
    d = np.sqrt(np.diag(G))
    return np.clip(G / np.outer(d, d), -1, 1)


def macd_corr(fast, slow):
    """MACD = EMA_fast - EMA_slow of price = sum_j (b_s^(j+1) - b_f^(j+1)) r_(t-j); closed-form Gram matrix."""
    bf, bs = ema_beta(fast), ema_beta(slow)
    g = lambda a, b: np.outer(a, b) / (1 - np.outer(a, b))
    G = g(bs, bs) - g(bs, bf) - g(bf, bs) + g(bf, bf)
    d = np.sqrt(np.diag(G))
    return np.clip(G / np.outer(d, d), -1, 1)


# continuum speed constants c_w (per unit ln n) for scale families; inf = rough (kinked kernel)
FAMILY_SPEED = {"ema": 0.5, "sma": sqrt(3) / 2, "mom": np.inf}


def scale_family_speed(w, x_max=1.0, npts=200_001):
    """speed^2 = int (w/2 + x w')^2 / int w^2 for weights w(x) on [0, x_max] (continuum scale family)."""
    x = np.linspace(0, x_max, npts)
    wx = w(x)
    dw = np.gradient(wx, x)
    num = np.trapezoid((0.5 * wx + x * dw) ** 2, x)
    return sqrt(num / np.trapezoid(wx ** 2, x))


FAMILY_SPEED["lma"] = scale_family_speed(lambda x: (1 - x) ** 2)


# ---------------------------------------------------------------- sizing
def sizing_fn(name):
    """Returns (f, f') for a sizing name; f' None means handled analytically / singular."""
    if name == "linear":
        return (lambda z: z), (lambda z: np.ones_like(z))
    if name == "sign":
        return np.sign, None
    if name.startswith("tanh"):
        k = float(name[4:])
        return (lambda z: np.tanh(k * z)), (lambda z: k / np.cosh(k * z) ** 2)
    if name.startswith("clip"):
        c = float(name[4:])
        return (lambda z: np.clip(z, -c, c)), (lambda z: (np.abs(z) < c).astype(float))
    raise ValueError(name)


def sizing_ratio(name):
    """E f'(X)^2 / E f(X)^2 for X ~ N(0,1); inf for sign."""
    if name == "sign":
        return np.inf
    f, fp = sizing_fn(name)
    z = np.linspace(-12, 12, 400_001)
    pz = np.exp(-z * z / 2) / SQ2PI
    return float(np.trapezoid(fp(z) ** 2 * pz, z) / np.trapezoid(f(z) ** 2 * pz, z))


_RHO_GRID = np.linspace(-1, 1, 8001)
_RF_CACHE = {}


def mehler_coeffs(f, K=1000, zmax=16.0, npts=640_001):
    """a_k = E[f He_k]^2 / (k! E f^2): the Mehler (Hermite) expansion R_f(rho) = sum_k a_k rho^k.
    Computed with normalised Hermite functions on a dense grid (stable recurrence, exact for kinked f)."""
    z = np.linspace(-zmax, zmax, npts)
    dz = z[1] - z[0]
    sq = np.exp(-z * z / 4) / (2 * pi) ** 0.25          # sqrt(phi(z))
    g = f(z) * sq
    ef2 = float(np.sum(g * g) * dz)
    a = np.empty(K + 1)
    h_prev = np.zeros_like(z)
    h = sq.copy()
    for k in range(K + 1):
        a[k] = (np.sum(g * h) * dz) ** 2 / ef2
        h_next = (z * h - sqrt(k) * h_prev) / sqrt(k + 1)
        h_prev, h = h, h_next
    return a


def sizing_map(name, K=1000):
    """R_f(rho) on a grid: correlation of f(X), f(Y) when corr(X, Y) = rho.
    Mehler series up to K plus a tail term tau*sign(rho)|rho|^k* matched so that R_f(1) = 1 and
    R_f'(1) = E f'^2 / E f^2 exactly (the tail carries the high-order roughness of kinked or steep f)."""
    if name in _RF_CACHE:
        return _RF_CACHE[name]
    import pathlib
    cache = pathlib.Path(__file__).resolve().parents[1] / "results" / "cache" / f"sizing_map_{name}_K{K}.npy"
    if cache.exists():
        _RF_CACHE[name] = np.load(cache)
        return _RF_CACHE[name]
    g = _RHO_GRID
    if name == "linear":
        R = g.copy()
    elif name == "sign":
        R = (2 / pi) * np.arcsin(g)
    else:
        f, _ = sizing_fn(name)
        a = mehler_coeffs(f, K)
        k = np.arange(K + 1)
        tau = max(1.0 - a.sum(), 0.0)
        R = np.polynomial.polynomial.polyval(g, a)
        if tau > 1e-12:
            kstar = max((sizing_ratio(name) - float((k * a).sum())) / tau, K + 1.0)
            R = R + tau * np.sign(g) * np.abs(g) ** kstar
    _RF_CACHE[name] = R
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, R)
    return R


def field_kernel(rho, sizing):
    if sizing == "linear":
        return rho.copy()
    if sizing == "sign":
        return (2 / pi) * np.arcsin(np.clip(rho, -1, 1))
    return np.interp(rho, _RHO_GRID, sizing_map(sizing))


# ---------------------------------------------------------------- closed-form p-values
def p_tube(u, L):
    """Smooth field (finite speed): Rice / Hotelling-Naiman / Davies tube formula, L = Riemannian length."""
    return Phibar(u) + L * phi(u) / SQ2PI


def p_rough(u, C, Lambda):
    """Kinked field (kernel ~ 1 - C|h|): Pickands alpha=1 regime (H_1 = 1), dense grid. Lambda = parameter length."""
    return Phibar(u) + C * Lambda * u * phi(u)


def L_smooth(family, nmin, nmax, sizing="linear"):
    """L_f = c_w ln(nmax/nmin) sqrt(E f'^2 / E f^2)."""
    return FAMILY_SPEED[family] * log(nmax / nmin) * sqrt(sizing_ratio(sizing))


def p_formula(u, family, nmin, nmax, sizing):
    """Continuum closed form for the classes the theory covers; nan otherwise."""
    c = FAMILY_SPEED[family]
    Lam = log(nmax / nmin)
    if np.isfinite(c) and sizing != "sign":
        return p_tube(u, L_smooth(family, nmin, nmax, sizing))
    if np.isfinite(c) and sizing == "sign":
        return p_rough(u, (2 / pi) * c, Lam)
    if family == "mom" and sizing == "linear":
        return p_rough(u, 0.5, Lam)          # kernel sqrt(min/max) = exp(-|D|/2): Ornstein-Uhlenbeck in ln n
    return np.nan


def L_grid(K):
    """Polygonal geodesic length of a sampled smooth curve: sum arccos(K_i,i+1)."""
    return float(np.arccos(np.clip(np.diag(K, 1), -1, 1)).sum())


# ---------------------------------------------------------------- grid-aware rough-field approximation
_WM = {}
_ETAS = np.geomspace(2e-4, 20, 36)


def _yint(a, u):
    return u * sqrt(pi / 2) * np.exp(u * u / 2) * (erfc(u / sqrt(2)) - erfc((a + u * u) / (u * sqrt(2))))


def _walk_tables(seed=3, paths=20_000):
    if _WM:
        return
    import pathlib
    cache = pathlib.Path(__file__).resolve().parents[1] / "results" / "cache" / "walk_tables.npz"
    if cache.exists():
        z = np.load(cache)
        for i, e in enumerate(_ETAS):
            _WM[e] = z[f"w{i}"]
        return
    rng = np.random.default_rng(seed)
    for e in _ETAS:
        J = int(np.ceil(40 / e)) + 10
        out = np.empty(paths); done = 0
        while done < paths:
            m = min(paths - done, max(200, int(3e7 // J)))
            S = np.cumsum(rng.normal(-e, sqrt(2 * e), (m, J)).astype(np.float32), 1)
            out[done:done + m] = S.max(1); done += m
        _WM[e] = out
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"w{i}": _WM[e] for i, e in enumerate(_ETAS)})


def p_rough_grid(u, x, C):
    """Grid-aware discrete-Pickands approximation on parameter points x (e.g. ln n), kernel ~ 1 - C|h|."""
    _walk_tables()
    qt = np.array([np.mean(np.where(_WM[e] < 0, _yint(-np.minimum(_WM[e], 0), u), 0.0)) for e in _ETAS])
    eta = C * u * u * np.diff(np.asarray(x, float))
    q = np.exp(np.interp(np.log(eta), np.log(_ETAS), np.log(qt)))
    lam = float(phi(u)) / u * (_yint(np.inf, u) + q.sum())
    return 1 - np.exp(-lam)


# ---------------------------------------------------------------- Gaussian-field simulation
def sampler(K, tol=1e-10):
    K = (K + K.T) / 2
    w, V = np.linalg.eigh(K)
    keep = w > tol * w.max()
    return (V[:, keep] * np.sqrt(w[keep])).astype(np.float32)


def field_draws(A, reps, rng, chunk=100_000):
    """Yields chunks of field draws Z (chunk x m)."""
    done = 0
    while done < reps:
        m = min(chunk, reps - done)
        z = rng.standard_normal((m, A.shape[1]), dtype=np.float32)
        yield z @ A.T
        done += m


def sim_max(K, reps, rng, chunk=100_000):
    A = sampler(K)
    return np.concatenate([Z.max(1) for Z in field_draws(A, reps, rng, chunk)])


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def exact_p(null_max_sorted, observed):
    """P(max >= observed) from a sorted array of simulated null maxima."""
    s = np.asarray(null_max_sorted)
    return 1.0 - np.searchsorted(s, observed, side="left") / len(s)


# ---------------------------------------------------------------- plateau statistics
def runs_above(Z, u):
    """Start/end indices of runs where Z >= u. Z: (reps, m). Returns (row, start, end_inclusive)."""
    reps = Z.shape[0]
    pad = np.zeros((reps, 1), np.int8)
    a = np.concatenate([pad, (Z >= u).astype(np.int8), pad], axis=1)
    d = np.diff(a, axis=1)
    r, s = np.nonzero(d == 1)
    _, e = np.nonzero(d == -1)
    return r, s, e - 1


def widest_plateau_ratio(Z, n, u):
    """Widest run of lookbacks with t >= u, as the ratio n_end / n_start (0 if no run)."""
    r, s, e = runs_above(Z, u)
    best = np.zeros(Z.shape[0])
    np.maximum.at(best, r, np.asarray(n, float)[e] / np.asarray(n, float)[s])
    return best


def cluster_mass(Z, x, u0):
    """Largest sum over a run of (Z - u0) * dx, with dx the local spacing of x (e.g. ln n)."""
    dx = np.gradient(np.asarray(x, float)).astype(np.float32)
    ex = np.clip(Z - u0, 0, None) * dx
    above = Z > u0
    out = np.zeros(Z.shape[0], np.float32); cur = np.zeros(Z.shape[0], np.float32)
    for j in range(Z.shape[1]):
        cur = np.where(above[:, j], cur + ex[:, j], 0.0)
        np.maximum(out, cur, out=out)
    return out


def averaged_stat(Z, x):
    """One-sided analogue of the Andrews-Ploberger Exp-LM_inf: log mean_w exp(max(Z,0)^2 / 2), weights ~ dx."""
    w = np.gradient(np.asarray(x, float)); w = w / w.sum()
    zp = np.clip(Z, 0, None).astype(np.float64)
    m = (zp ** 2 / 2).max(1, keepdims=True)
    return (np.log((np.exp(zp ** 2 / 2 - m) * w).sum(1)) + m[:, 0])
