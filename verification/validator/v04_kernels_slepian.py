"""Second check v04: (i) independent sizing kernels R_f vs lee.core.field_kernel and Monte Carlo;
(ii) thm:cheapest: R_f(rho) <= rho on [0,1] and Slepian ordering P(max Z_lin >= u) <= P(max Z_f >= u)
on several grids / families, incl. non-odd mean-zero sizings; plus a counterexample with E f(Z) != 0.
Tail probabilities by importance sampling (u >= 2) and plain MC (u = 1).
"""
import sys, pathlib, time, pickle
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from math import sqrt, pi, log
from vcommon import Kernel, sizing, ema_corr, sqrt_factor, p_max_is, p_max_mc, kappa_quad, one_minus_R
from lee import core as LC

rng = np.random.default_rng(55555)
res = []


def rep(s):
    print(s, flush=True); res.append(s)


t0 = time.time()
names = ["tanh1", "tanh2", "tanh4", "tanh10", "clip1", "clip0.5", "relu0", "cubic"]
cache = pathlib.Path(__file__).with_name("kernels.pkl")
if cache.exists():
    KER = pickle.loads(cache.read_bytes())
else:
    KER = {nm: Kernel(nm) for nm in names}
    cache.write_bytes(pickle.dumps(KER))
for nm in ("linear", "sign", "herm", "shift1"):
    KER[nm] = Kernel(nm)
rep(f"kernels built [{time.time()-t0:.0f}s]")

# (i) validation of kernels: slope at rho->1 vs kappa, comparison with lee, MC at rho = 0.5, 0.9
for nm in ("tanh1", "tanh2", "tanh4", "tanh10", "clip1", "clip0.5", "cubic"):
    kap = kappa_quad(nm)
    th = 2e-3; r = np.cos(th)
    slope = (1 - KER[nm](np.array([r]))[0]) / (1 - r)
    line = f"{nm:8s} (1-R)/(1-rho) at theta=2e-3: {slope:.4f} vs kappa {kap:.4f}"
    if nm in ("tanh1", "tanh2", "tanh4", "tanh10", "clip1", "clip0.5"):
        rr = np.array([0.3, 0.6, 0.9, 0.99, 0.999, 0.99999])
        mine = KER[nm](rr); lee = LC.field_kernel(rr, nm)
        line += "  |mine-lee| (rho=.3..0.99999): " + " ".join(f"{d:.1e}" for d in np.abs(mine - lee))
        line += "  rel diff of 1-R at 0.99999: " + f"{abs((1-mine[-1])-(1-lee[-1]))/(1-mine[-1]):.2e}"
    rep(line)
f = sizing("relu0"); X = rng.standard_normal(4_000_000); Y = 0.7 * X + sqrt(1 - 0.49) * rng.standard_normal(4_000_000)
mc = np.mean(f(X) * f(Y)) / np.mean(f(X) ** 2)
rep(f"relu0 R(0.7): quadrature {KER['relu0'](np.array([0.7]))[0]:.4f} vs MC {mc:.4f}")
f = sizing("tanh4"); Y = 0.9 * X + sqrt(1 - 0.81) * rng.standard_normal(4_000_000)
mc = np.mean(f(X) * f(Y)) / np.mean(f(X) ** 2)
rep(f"tanh4 R(0.9): quadrature {KER['tanh4'](np.array([0.9]))[0]:.5f} vs MC {mc:.5f}")

# (ii-a) R_f(rho) <= rho on [0,1]
g = np.linspace(0, 1, 4001)
for nm in names + ["herm", "shift1", "sign"]:
    d = float((KER[nm](g) - g).max())
    rep(f"R_f(rho) - rho max over [0,1] for {nm:7s}: {d:+.2e}" + ("   <-- E f != 0: R_f > rho, cheaper than the dimmer" if nm == "shift1" else ""))

# (ii-b) Slepian ordering on several grids
def sma_corr(ns):
    W = [(n - 1 - np.arange(n - 1)) / n for n in ns]; J = max(len(w) for w in W)
    M = np.zeros((len(ns), J))
    for i, w in enumerate(W):
        M[i, :len(w)] = w
    G = M @ M.T; d = np.sqrt(np.diag(G)); return G / np.outer(d, d)
def macd_corr(pairs):
    bf = np.array([(a - 1) / (a + 1) for a, b in pairs]); bs = np.array([(b - 1) / (b + 1) for a, b in pairs])
    gg = lambda a, b: np.outer(a, b) / (1 - np.outer(a, b))
    G = gg(bs, bs) - gg(bs, bf) - gg(bf, bs) + gg(bf, bf); d = np.sqrt(np.diag(G)); return G / np.outer(d, d)

grids = {
    "EMA integer 5-250": ema_corr(np.arange(5, 251, dtype=float)),
    "EMA log-spaced 25 pts 5-250": ema_corr(np.geomspace(5, 250, 25)),
    "SMA integer 5-100": sma_corr(np.arange(5, 101)),
    "MACD fast 3..30 step 3 x slow 10..200 step 10 (slow>=2fast)": macd_corr([(a, b) for a in range(3, 31, 3) for b in range(10, 201, 10) if b >= 2 * a]),
}
us = [1.0, 2.0, 3.0, 4.0]
for gname, Rho in grids.items():
    rep(f"-- {gname}: m={Rho.shape[0]}, min rho={Rho.min():.3f}")
    P = {}
    for nm in ["linear", "tanh1", "tanh4", "clip0.5", "sign", "relu0", "herm", "cubic", "shift1"]:
        K = KER[nm](np.clip(Rho, 0, 1)); np.fill_diagonal(K, 1.0)
        A = sqrt_factor(K)
        p1, s1 = p_max_mc(K, [1.0], 200_000, rng, A=A)
        row = [(p1[0], s1[0])]
        for u in us[1:]:
            row.append(p_max_is(K, u, 60_000, rng, A=A))
        P[nm] = row
    for nm in P:
        if nm == "linear":
            continue
        z = [(P[nm][i][0] - P["linear"][i][0]) / sqrt(P[nm][i][1] ** 2 + P["linear"][i][1] ** 2) for i in range(len(us))]
        ok = all(zz > -3 for zz in z)
        tag = "OK " if ok else "VIOLATION"
        if nm == "shift1":
            tag = "(E f != 0, not covered)"
        rep(f"   {tag:10s} {nm:8s} " + "  ".join(f"u={u}: {P[nm][i][0]:.3e} vs lin {P['linear'][i][0]:.3e} (z={z[i]:+.1f})" for i, u in enumerate(us)))
rep(f"[{time.time()-t0:.0f}s]")
pathlib.Path(__file__).with_suffix(".log").write_text("\n".join(res) + "\n", encoding="utf8")
