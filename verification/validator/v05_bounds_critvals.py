"""Second check v05:
 (a) thm:smooth(b): P(max_N Z_f >= u) <= Phibar(u) + L_f e^{-u^2/2}/(2 pi) on a fine log grid and the integer grid,
     for tanh/clip sizings, with the kernels of vcommon.py AND lee.core.field_kernel (importance sampling at u >= 2).
 (b) cor:grid for sign sizing (and tanh4) on the integer grid 5..250.
 (c) tab:crit: exact critical values with 4e6 plain-MC draws; check formula >= exact for the dimmer.
 (d) cor:neff numbers for 5-250 (dimmer and switch), importance sampling.
"""
import sys, pathlib, time, pickle
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from math import sqrt, pi, log
from vcommon import Kernel, ema_corr, sqrt_factor, p_max_is, p_max_mc, sim_max_mc, kappa_quad, Phibar
from lee import core as LC

rng = np.random.default_rng(8675309)
res = []


def rep(s):
    print(s, flush=True); res.append(s)


KER = pickle.loads(pathlib.Path(__file__).with_name("kernels.pkl").read_bytes())
for nm in ("linear", "sign"):
    KER[nm] = Kernel(nm)
t0 = time.time()

# (a) tube bound
Lam = log(50.0)
grids = {"fine log grid 1500 pts": np.geomspace(5, 250, 1500), "integer grid 5..250": np.arange(5, 251, dtype=float)}
us = [1.5, 2.0, 3.0, 4.0, 5.0]
for gname, nn in grids.items():
    Rho = ema_corr(nn)
    rep(f"(a) {gname}: P(max>=u) / tube bound   (bound uses L_f = 0.5 ln50 sqrt(kappa_f))")
    for nm in ("linear", "tanh1", "tanh2", "tanh4", "tanh10", "clip1", "clip0.5"):
        kap = 1.0 if nm == "linear" else kappa_quad(nm)
        Lf = 0.5 * Lam * sqrt(kap)
        for src in (("mine", "lee") if nm in ("tanh2", "tanh4", "tanh10", "clip0.5") else ("mine",)):
            K = KER[nm](Rho) if src == "mine" else LC.field_kernel(Rho, nm)
            np.fill_diagonal(K, 1.0)
            A = sqrt_factor(K)
            row = []
            worst = 0.0
            for u in us:
                bound = Phibar(u) + Lf * np.exp(-u * u / 2) / (2 * pi)
                if u < 2:
                    p, se = p_max_mc(K, [u], 400_000, rng, A=A); p, se = p[0], se[0]
                else:
                    p, se = p_max_is(K, u, 80_000, rng, A=A)
                z = (p - bound) / se
                worst = max(worst, z)
                row.append(f"u={u}: {p/bound:.3f}(z={z:+.1f})")
            rep(f"   {nm:7s} [{src}] L_f={Lf:.3f}  " + "  ".join(row) + ("   <-- bound exceeded" if worst > 3 else ""))
rep(f"   [{time.time()-t0:.0f}s]")

# (b) cor:grid
nn = np.arange(5, 251, dtype=float); Rho = ema_corr(nn)
for nm in ("sign", "tanh4", "linear"):
    K = KER[nm](Rho); np.fill_diagonal(K, 1.0)
    Lg = float(np.arccos(np.clip(np.diag(K, 1), -1, 1)).sum())
    A = sqrt_factor(K)
    row = []
    for u in (1.0, 2.0, 3.0, 4.0, 5.0):
        b = Phibar(u) + Lg * np.exp(-u * u / 2) / (2 * pi)
        if u < 2:
            p, se = p_max_mc(K, [u], 400_000, rng, A=A); p, se = p[0], se[0]
        else:
            p, se = p_max_is(K, u, 80_000, rng, A=A)
        row.append(f"u={u}: P={p:.2e} bound={b:.2e} ratio={p/b:.3f}")
    rep(f"(b) cor:grid {nm:6s} integer 5..250, L_grid={Lg:.3f}: " + "; ".join(row))

# (c) critical values
rows = [(5, 50), (10, 100), (20, 200), (5, 100), (20, 250), (10, 250), (5, 250), (10, 500)]
paper = {(5, 50): (1.980, 2.632, 2.321, 2.944), (10, 100): (1.976, 2.634, 2.362, 2.988), (20, 200): (1.975, 2.634, 2.386, 3.016),
         (5, 100): (2.039, 2.673, 2.427, 3.051), (20, 250): (1.999, 2.664, 2.420, 3.046), (10, 250): (2.063, 2.706, 2.484, 3.102),
         (5, 250): (2.114, 2.749, 2.528, 3.134), (10, 500): (2.114, 2.755, 2.554, 3.162)}
from scipy import optimize
rep("(c) critical values, 4e6 draws (dimmer) / 2e6 draws (switch); bootstrap se of quantiles in brackets")
for lo, hi in rows:
    nn = np.arange(lo, hi + 1, dtype=float); Rho = ema_corr(nn)
    L = 0.5 * log(hi / lo)
    g = lambda u, a: Phibar(u) + L * np.exp(-u * u / 2) / (2 * pi) - a
    f5 = optimize.brentq(g, 0.5, 6, args=(0.05,)); f1 = optimize.brentq(g, 0.5, 6, args=(0.01,))
    out = []
    for nm, nd in (("linear", 4_000_000), ("sign", 2_000_000)):
        K = KER[nm](Rho); np.fill_diagonal(K, 1.0)
        mx = sim_max_mc(K, nd, rng)
        q5, q1 = np.quantile(mx, [0.95, 0.99])
        # se via batches
        B = mx.reshape(20, -1); qs = np.quantile(B, [0.95, 0.99], axis=1)
        se5, se1 = qs[0].std() / sqrt(20), qs[1].std() / sqrt(20)
        out.append((q5, se5, q1, se1))
    p = paper[(lo, hi)]
    flag = "" if (out[0][0] <= f5 + 2 * out[0][1] and out[0][2] <= f1 + 2 * out[0][3]) else "  <-- exact > bound"
    rep(f"   {lo}-{hi}: dimmer 5% formula {f5:.3f} exact {out[0][0]:.3f}[{out[0][1]:.3f}] (paper {p[0]}) | 1% formula {f1:.3f} exact {out[0][2]:.3f}[{out[0][3]:.3f}] (paper {p[1]})"
        f" | switch 5% {out[1][0]:.3f}[{out[1][1]:.3f}] (paper {p[2]}) 1% {out[1][2]:.3f}[{out[1][3]:.3f}] (paper {p[3]}){flag}")
rep(f"   [{time.time()-t0:.0f}s]")

# (d) N_eff
nn = np.arange(5, 251, dtype=float); Rho = ema_corr(nn)
for nm in ("linear", "sign"):
    K = KER[nm](Rho); np.fill_diagonal(K, 1.0); A = sqrt_factor(K)
    row = []
    for u in (2.0, 2.5, 3.0, 3.5):
        p, se = p_max_is(K, u, 150_000, rng, A=A)
        row.append(f"u={u}: N_eff={p/Phibar(u):.2f}+-{se/Phibar(u):.2f}")
    rep(f"(d) N_eff {nm:6s} integer 5..250: " + "  ".join(row))
pathlib.Path(__file__).with_suffix(".log").write_text("\n".join(res) + "\n", encoding="utf8")
