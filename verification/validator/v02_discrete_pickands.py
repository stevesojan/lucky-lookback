"""Second check v02: discrete Pickands constant for alpha = 1.

Claim (thm:switch(d), eq. pickands-grid):  H(eta) = (1/eta) exp(-2 sum_k Phibar(sqrt(k eta/2))/k).
Compared with three Monte Carlo representations (seed differs from the main code's):
 (B) O'Brien / extremal-index form   H = eta^-1 P(max_{k>=1} S_k + E < 0), S_k steps N(-eta, 2 eta), E ~ Exp(1);
 (C1) cluster-count form             H = eta^-1 E[ 1 / #{k in Z : E + W(k eta) > 0} ], W two-sided walk, W(0)=0;
 (C2) Dieker-Yakir max/sum form      H = E[ max_k e^{W(k eta)} / (eta sum_k e^{W(k eta)}) ].
and with Siegmund's nu function: nu(x) = 2 x^-2 exp(-2 sum_k Phi(-x sqrt(k)/2)/k), at x = sqrt(2 eta),
plus the small-x law nu(x) ~ exp(-0.5826 x) (0.5826 = -zeta(1/2)/sqrt(2 pi)).
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from math import sqrt, pi, log
from scipy.stats import norm
from vcommon import H_series, Phibar

rng = np.random.default_rng(424242)
res = []


def rep(s):
    print(s, flush=True); res.append(s)


def walk(eta, paths, J):
    return np.cumsum(rng.normal(-eta, sqrt(2 * eta), (paths, J)), axis=1)


def estimators(eta, paths):
    J = int(np.ceil(70 / eta)) + 20
    chunk = max(100, int(2e7 // (2 * J)))
    b, c1, c2 = [], [], []
    done = 0
    while done < paths:
        m = min(chunk, paths - done)
        R = walk(eta, m, J)                 # right side k = 1..J
        Lw = walk(eta, m, J)                # left side  k = -1..-J
        M = R.max(1)
        b.append(np.where(M < 0, 1 - np.exp(np.minimum(M, 0)), 0.0))
        E = rng.exponential(1.0, m)
        N = 1 + (R > -E[:, None]).sum(1) + (Lw > -E[:, None]).sum(1)
        c1.append(1.0 / N)
        mx = np.maximum(np.maximum(R.max(1), Lw.max(1)), 0.0)
        ssum = 1.0 + np.exp(R - mx[:, None]).sum(1) * np.exp(mx) + np.exp(Lw - mx[:, None]).sum(1) * np.exp(mx)
        c2.append(np.exp(mx) / ssum)
        done += m
    out = {}
    for nm, v, scale in (("B", np.concatenate(b), 1 / eta), ("C1", np.concatenate(c1), 1 / eta), ("C2", np.concatenate(c2), 1 / eta)):
        out[nm] = (v.mean() * scale, v.std() * scale / sqrt(len(v)))
    return out


def nu_siegmund(x, K=200000):
    k = np.arange(1, K + 1)
    return 2 / x ** 2 * np.exp(-2 * np.sum(norm.cdf(-x * np.sqrt(k) / 2) / k))


def nu_approx(x):  # Siegmund & Yakir (2007) closed-form approximation
    return (2 / x) * (norm.cdf(x / 2) - 0.5) / ((x / 2) * norm.cdf(x / 2) + norm.pdf(x / 2))


rep("eta      series     B:O'Brien(se)        C1:1/N(se)          C2:DY max/sum(se)     nu(sqrt(2eta))  nu-approx")
t0 = time.time()
for eta, paths in ((0.05, 200_000), (0.2, 400_000), (0.5, 1_000_000), (1.0, 1_000_000), (2.0, 1_000_000), (5.0, 1_000_000), (20.0, 1_000_000)):
    hs = H_series(eta)
    est = estimators(eta, paths)
    zs = {k: (v[0] - hs) / v[1] for k, v in est.items()}
    x = sqrt(2 * eta)
    rep(f"{eta:<6} {hs:.5f}   " + "   ".join(f"{est[k][0]:.5f}({est[k][1]:.5f},z={zs[k]:+.1f})" for k in ("B", "C1", "C2"))
        + f"   {nu_siegmund(x):.5f}   {nu_approx(x):.5f}")
rep(f"[{time.time()-t0:.0f}s]")
for eta in (1e-6, 1e-5, 1e-4, 1e-3):
    hs = H_series(eta, K=int(200 / eta))
    rep(f"small eta={eta:g}: H={hs:.6f}, -ln H / sqrt(2 eta) = {-log(hs)/sqrt(2*eta):.4f} (Siegmund: 0.5826)")
# monotonicity and bounds  H <= min(1, 1/eta)
etas = np.geomspace(1e-3, 50, 200); Hs = np.array([H_series(e) for e in etas])
rep(f"H decreasing on [1e-3,50]: {bool(np.all(np.diff(Hs) < 0))};  max(H*eta) = {np.max(Hs*etas):.5f} (<=1);  H(50)*50 = {Hs[-1]*50:.6f}")
pathlib.Path(__file__).with_suffix(".log").write_text("\n".join(res) + "\n", encoding="utf8")
