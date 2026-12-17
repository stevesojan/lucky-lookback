"""Second check v07: prop:drift (b) demeaning bias, and the finite-sample bias of the raw t-stat.
Gaussian i.i.d. returns (sigma = 1), T = 2500 (also T = 10000), EMA lookbacks 20/100/250, sizings linear/sign/tanh1/tanh2.
Variants:
  RAW  : no demeaning; signals use a stationary burn-in.
  DM-B : main code's variant: all returns (burn-in included) minus the in-sample mean.
  DM-S : in-sample only: the EMA starts at zero on day 1 of the sample, returns minus in-sample mean.
Claim (eq. bias): E t_T(n) ~ -E f'(Z)/sqrt(E f^2) * sqrt(n/T).
Derivation for the RAW linear t-stat: E t ~ -(1/2) sqrt(n/T) (self-normalisation, Cov(numerator, denominator)),
so the demeaned dimmer should have E t ~ -(3/2) sqrt(n/T) to first order; the switch has no self-normalisation term.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from math import sqrt, pi
from scipy.signal import lfilter
from vcommon import sizing, phi as npdf

res = []


def rep(s):
    print(s, flush=True); res.append(s)


z = np.linspace(-12, 12, 1_200_001); w = npdf(z) * (z[1] - z[0])
bf = {}
for nm in ("linear", "sign", "tanh1", "tanh2"):
    f = sizing(nm)(z)
    fp = np.gradient(f, z) if nm != "sign" else None
    efp = 2 * npdf(0) if nm == "sign" else float(np.sum(fp * w))
    bf[nm] = efp / sqrt(float(np.sum(f * f * w)))


def tstats(r, lbs, start, sizes):
    """t-stats over profits on days start+1 .. end; signals at days start .. end-1."""
    nxt = r[:, start + 1:]
    T = nxt.shape[1]
    out = {s: np.empty((r.shape[0], len(lbs))) for s in sizes}
    for k, n in enumerate(lbs):
        b = (n - 1) / (n + 1)
        s = lfilter([b], [1.0, -b], r, axis=1)[:, start:start + T]
        sd = b / sqrt(1 - b * b)
        for nm in sizes:
            p = sizing(nm)(s / sd) * nxt
            out[nm][:, k] = p.mean(1) / p.std(1, ddof=1) * sqrt(T)
    return out


lbs = [20.0, 100.0, 250.0]
sizes = ("linear", "sign", "tanh1", "tanh2")
for T, paths in ((2500, 40_000), (10_000, 10_000)):
    rng = np.random.default_rng(90210 + T)
    burn = 1500
    acc = {v: {s: [] for s in sizes} for v in ("RAW", "DM-B", "DM-S")}
    t0 = time.time()
    for c in range(paths // 500):
        r = rng.standard_normal((500, burn + 1 + T))
        o = tstats(r, lbs, burn, sizes)
        for s in sizes: acc["RAW"][s].append(o[s])
        rd = r - r[:, burn + 1:].mean(1, keepdims=True)
        o = tstats(rd, lbs, burn, sizes)
        for s in sizes: acc["DM-B"][s].append(o[s])
        ri = r[:, burn:]                            # in-sample only: day 0 .. T
        ri = ri - ri[:, 1:].mean(1, keepdims=True)
        o = tstats(ri, lbs, 0, sizes)
        for s in sizes: acc["DM-S"][s].append(o[s])
    rep(f"== T={T}, paths={paths} [{time.time()-t0:.0f}s]; sqrt(n/T) = {np.round(np.sqrt(np.array(lbs)/T),4)}")
    for s in sizes:
        m = {v: np.vstack(acc[v][s]) for v in acc}
        mean = {v: m[v].mean(0) for v in m}
        se = {v: m[v].std(0) / sqrt(m[v].shape[0]) for v in m}
        pred = -bf[s] * np.sqrt(np.array(lbs) / T)
        rep(f"  {s:7s} paper eq.bias {np.round(pred,3)}")
        for v in m:
            rep(f"     E t [{v:4s}] = {np.round(mean[v],3)} (se {np.round(se[v],3)})")
        rep(f"     DM-B minus RAW = {np.round(mean['DM-B']-mean['RAW'],3)};  DM-B / eq.bias = {np.round(mean['DM-B']/pred,2)};  DM-S / eq.bias = {np.round(mean['DM-S']/pred,2)}")
        if s == "linear":
            rep(f"     first-order: RAW -0.5 sqrt(n/T) = {np.round(-0.5*np.sqrt(np.array(lbs)/T),3)}; demeaned -1.5 sqrt(n/T) = {np.round(-1.5*np.sqrt(np.array(lbs)/T),3)}")
pathlib.Path(__file__).with_suffix(".log").write_text("\n".join(res) + "\n", encoding="utf8")
