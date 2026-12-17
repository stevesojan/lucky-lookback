"""Second check v06: thm:trend (a) on simulated markets.
Hidden AR(1) drift, r_{t+1} = mu_t + eps_{t+1}, s_T^2 = delta sigma^2 sqrt(1-phi^2)/(phi sqrt T).
Mean t-curve vs delta * E[Z f]/sqrt(E f^2) * sech(ln(n/n*)/2), n* = (1+phi)/(1-phi).
Returns from lee.market.simulate_returns(kind='trend') AND from an independent generator; my own t-stat code.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from math import sqrt, pi, log
from scipy.signal import lfilter
from vcommon import sizing, phi as npdf
from lee import market as MK

res = []


def rep(s):
    print(s, flush=True); res.append(s)


def my_returns(m, n, rng, phi_, s2):
    eta = rng.standard_normal((m, n)) * sqrt(s2 * (1 - phi_ ** 2))
    mu0 = rng.standard_normal(m) * sqrt(s2)
    mu = lfilter([1.0], [1.0, -phi_], eta, axis=1, zi=(phi_ * mu0)[:, None])[0]
    r = np.empty((m, n))
    r[:, 0] = rng.standard_normal(m)
    r[:, 1:] = mu[:, :-1] + rng.standard_normal((m, n - 1))
    return r


def tcurve(r, lookbacks, burn, sizes):
    T = r.shape[1] - burn - 1
    nxt = r[:, burn + 1:]
    out = {s: np.empty((r.shape[0], len(lookbacks))) for s in sizes}
    for k, n in enumerate(lookbacks):
        b = (n - 1) / (n + 1)
        s = lfilter([b], [1.0, -b], r, axis=1)[:, burn:burn + T]
        sd = b / sqrt(1 - b * b)                    # null sd with sigma = 1 (known in the simulation)
        for nm in sizes:
            x = sizing(nm)(s / sd)
            p = x * nxt
            out[nm][:, k] = p.mean(1) / p.std(1, ddof=1) * sqrt(T)
    return out


z = np.linspace(-12, 12, 1_200_001); w = npdf(z) * (z[1] - z[0])
fac = {}
for nm in ("linear", "sign", "tanh1"):
    f = sizing(nm)(z); fac[nm] = float(np.sum(z * f * w) / sqrt(np.sum(f * f * w)))
rep("factor E[Zf]/sqrt(E f^2): " + ", ".join(f"{k} {v:.5f}" for k, v in fac.items()) + f"  (sqrt(2/pi) = {sqrt(2/pi):.5f})")

phi_, delta = 0.95, 2.5
nstar = (1 + phi_) / (1 - phi_)
lbs = np.array([5, 8, 12, 20, 30, 39, 50, 80, 120, 180, 250], float)
sizes = ("linear", "sign", "tanh1")
burn = 2500
for gen in ("lee", "mine"):
    for T, paths in ((10_000, 2000), (40_000, 1000)):
        s2 = delta * sqrt(1 - phi_ ** 2) / (phi_ * sqrt(T))
        rng = np.random.default_rng(2026 + T + (0 if gen == "lee" else 7))
        acc = {s: [] for s in sizes}
        t0 = time.time()
        for c in range(paths // 100):
            r = MK.simulate_returns("trend", 100, burn + 1 + T, rng, trend=(phi_, s2)) if gen == "lee" else my_returns(100, burn + 1 + T, rng, phi_, s2)
            o = tcurve(r, lbs, burn, sizes)
            for s in sizes:
                acc[s].append(o[s])
        rep(f"-- generator={gen} T={T} paths={paths} phi={phi_} n*={nstar:.0f} delta={delta} [{time.time()-t0:.0f}s]")
        for s in sizes:
            A = np.vstack(acc[s]); mean = A.mean(0); se = A.std(0) / sqrt(A.shape[0])
            pred = delta * fac[s] / np.cosh(np.log(lbs / nstar) / 2)
            zz = (mean - pred) / se
            rep(f"   {s:7s} " + " ".join(f"n={int(n)}:{m:.3f}/{p:.3f}" for n, m, p in zip(lbs, mean, pred)) + f"   max|z|={np.abs(zz).max():.1f}, max|diff|={np.abs(mean-pred).max():.3f}, sd(t) at n*={A[:, 5].std():.3f}")
pathlib.Path(__file__).with_suffix(".log").write_text("\n".join(res) + "\n", encoding="utf8")
