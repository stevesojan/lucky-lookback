"""Benchmark corrections for the best of K correlated strategies.

All tests are one-sided for 'best strategy beats zero'. Inputs are PnL matrices D (T x K) of one sweep.
- naive: best t-stat against N(0,1)
- bonferroni: K * Phibar(max t)
- sidak_meff: 1 - (1 - Phibar(max t))^M_eff, M_eff from Li & Ji (2005) eigenvalue rule
- dsr: Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014), N = K or N = M_eff; p = 1 - DSR
- rc: White (2000) Reality Check, stationary bootstrap (Politis & Romano 1994)
- spa: Hansen (2005) SPA, consistent version (g_c recentring), studentised with bootstrap variances
"""
import numpy as np
from scipy.stats import norm, skew, kurtosis

EULER_GAMMA = 0.5772156649015329


def li_ji_meff(C):
    lam = np.abs(np.linalg.eigvalsh((C + C.T) / 2))
    return float(np.sum((lam >= 1).astype(float) + (lam - np.floor(lam))))


def expected_max_iid(N):
    if N <= 1:
        return 0.0
    return (1 - EULER_GAMMA) * norm.isf(1 / N) + EULER_GAMMA * norm.isf(1 / (N * np.e))


def dsr_p(D, N):
    """1 - DSR for the best column of D (T x K)."""
    T = D.shape[0]
    sr = D.mean(0) / D.std(0, ddof=1)
    k = int(np.argmax(sr))
    sr0 = np.sqrt(np.var(sr, ddof=1)) * expected_max_iid(N)
    x = D[:, k]
    g3 = skew(x); g4 = kurtosis(x, fisher=False)
    denom = np.sqrt(max(1 - g3 * sr[k] + (g4 - 1) / 4 * sr[k] ** 2, 1e-12))
    z = (sr[k] - sr0) * np.sqrt(T - 1) / denom
    return float(norm.sf(z))


def stationary_bootstrap_counts(T, B, mean_block, rng):
    """(B x T) float32 matrix of how often each time index is drawn by the circular stationary bootstrap."""
    nb_max = int(T / mean_block + 6 * np.sqrt(T / mean_block) + 20)
    L = rng.geometric(1.0 / mean_block, size=(B, nb_max))
    S = rng.integers(0, T, size=(B, nb_max))
    cum = np.cumsum(L, axis=1)
    # truncate so that total length is exactly T
    before = cum - L
    L = np.clip(np.minimum(L, T - before), 0, None)
    valid = L > 0
    diff = np.zeros((B, 2 * T + 1), np.float32)
    rows = np.repeat(np.arange(B)[:, None], nb_max, axis=1)
    np.add.at(diff, (rows[valid], S[valid]), 1.0)
    np.add.at(diff, (rows[valid], (S + L)[valid]), -1.0)
    c = np.cumsum(diff, axis=1)
    counts = c[:, :T] + c[:, T:2 * T]
    if not np.allclose(counts.sum(1), T):
        raise RuntimeError("bootstrap block bookkeeping failed")
    return counts


def rc_spa(D, B=1000, mean_block=10.0, rng=None, counts=None):
    """White RC and Hansen SPA_c p-values for H0: max_k E[D_k] <= 0."""
    T, K = D.shape
    if counts is None:
        counts = stationary_bootstrap_counts(T, B, mean_block, rng)
    Df = D.astype(np.float32)
    dbar = Df.mean(0)
    Mstar = (counts @ Df) / T                                 # (B, K) bootstrap means
    dev = np.sqrt(T) * (Mstar - dbar)
    V = np.sqrt(T) * dbar.max()
    p_rc = (1 + np.sum(dev.max(1) >= V)) / (len(counts) + 1)
    omega = np.sqrt(np.mean(dev ** 2, axis=0)) + 1e-12
    t_spa = max(float(np.max(np.sqrt(T) * dbar / omega)), 0.0)
    thr = -omega * np.sqrt(2 * np.log(np.log(T)) / T)
    g = np.where(dbar >= thr, dbar, 0.0)
    Z = np.sqrt(T) * (Mstar - g) / omega
    tstar = np.maximum(Z.max(1), 0.0)
    p_spa = (1 + np.sum(tstar >= t_spa)) / (len(counts) + 1) if t_spa > 0 else 1.0
    return float(p_rc), float(p_spa)


def tstats_of(D):
    T = D.shape[0]
    return D.mean(0) / D.std(0, ddof=1) * np.sqrt(T)


def robust_corr(D):
    """Heteroskedasticity-robust correlation of the t-stats: Omega_ij = mean_t D_ti D_tj, standardised.
    Under a martingale-difference null without constant conditional variance this is the limit correlation."""
    Om = (D.T.astype(np.float64) @ D.astype(np.float64)) / D.shape[0]
    sd = np.sqrt(np.diag(Om))
    return Om / np.outer(sd, sd)


def robust_p(D, max_t, B, rng):
    """Gaussian-limit Monte Carlo p-value with the estimated correlation (a Gaussian multiplier bootstrap)."""
    from .core import sampler
    A = sampler(robust_corr(D))
    hits, done = 0, 0
    while done < B:
        m = min(25_000, B - done)
        G = rng.standard_normal((m, A.shape[1]), dtype=np.float32)
        hits += int(np.sum((G @ A.T).max(1) >= max_t))
        done += m
    return hits / B


def all_tests(D, p_ours_formula, p_ours_exact, null_avg_sorted=None, x=None, B=1000, mean_block=10.0, rng=None,
              counts=None, robust_B=0, robust_rng=None):
    """Run every correction on one sweep. p_ours_*: callables of the observed max t (and x for averaged test)."""
    from .core import Phibar, averaged_stat, exact_p
    t = tstats_of(D)
    K = len(t)
    mt = float(t.max())
    C = np.corrcoef(D.T)
    meff = li_ji_meff(C)
    p_rc, p_spa = rc_spa(D, B, mean_block, rng, counts)
    res = {
        "max_t": mt,
        "argmax": int(np.argmax(t)),
        "naive": float(Phibar(mt)),
        "bonferroni": float(min(1.0, K * Phibar(mt))),
        "meff": meff,
        "sidak_meff": float(1 - (1 - Phibar(mt)) ** meff),
        "dsr_N": dsr_p(D, K),
        "dsr_meff": dsr_p(D, meff),
        "rc": p_rc,
        "spa": p_spa,
        "ours_formula": float(p_ours_formula(mt)),
        "ours_exact": float(p_ours_exact(mt)),
    }
    if null_avg_sorted is not None:
        a = float(averaged_stat(t[None, :], x)[0])
        res["averaged"] = float(exact_p(null_avg_sorted, a))
    if robust_B > 0:
        res["robust"] = robust_p(D, mt, robust_B, robust_rng)
    return res, t
