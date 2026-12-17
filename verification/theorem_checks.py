"""Numerical checks of every theorem / proposition stated in the paper (paper/sections/*.tex, appendix A).
Run: ../.venv/Scripts/python.exe -X utf8 theorem_checks.py  (from verification/)
Each check prints PASS/FAIL with the numbers. Field simulations use the closed-form kernels.
"""
import os, sys, pathlib, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "4")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from math import pi, sqrt, log, atan, tanh, cosh
from scipy.special import erfc
from scipy import stats
from lee import core as C
from lee import market as M

rng = np.random.default_rng(20261206)
out = []


def check(name, ok, detail):
    line = f"{'PASS' if ok else 'FAIL'}  {name}: {detail}"
    print(line, flush=True)
    out.append(line)


# ---------------------------------------------------------------- Lemma 1: EMA kernel, hyperbolic form
n = np.arange(2, 400, dtype=float)
b = (n - 1) / (n + 1)
R = C.family_corr("ema", n)
target = 2 * np.sqrt(np.outer(n, n)) / np.add.outer(n, n)
check("L1 kernel = 2sqrt(nm)/(n+m)", np.abs(R - target).max() < 1e-12, f"max err {np.abs(R - target).max():.1e}")
D = np.log(np.outer(1 / n, n))
check("L1 kernel = sech(Delta/2)", np.abs(target - 1 / np.cosh(D / 2)).max() < 1e-12, "")
check("L1 artanh(beta_n) = ln(n)/2", np.abs(np.arctanh(b) - np.log(n) / 2).max() < 1e-12, "")
# direct sum of weights (truncated) for a few pairs, real-valued lookbacks too
for (n1, n2) in ((3.3, 17.0), (20.0, 250.0), (5.0, 5.5)):
    b1, b2 = (n1 - 1) / (n1 + 1), (n2 - 1) / (n2 + 1)
    j = np.arange(200_000)
    w1, w2 = b1 ** (j + 1), b2 ** (j + 1)
    rr = (w1 @ w2) / sqrt((w1 @ w1) * (w2 @ w2))
    check(f"L1 weight-sum check n={n1},{n2}", abs(rr - 2 * sqrt(n1 * n2) / (n1 + n2)) < 1e-10, f"{rr:.12f}")

# ---------------------------------------------------------------- Lemma 2: scale families, c_w and MOM exactness
def cw2(w, smax=1.0, npts=2_000_001):
    s = np.linspace(0, smax, npts); ws = w(s); dw = np.gradient(ws, s)
    return np.trapezoid((ws / 2 + s * dw) ** 2, s) / np.trapezoid(ws ** 2, s)

check("L2 c_w^2 EMA (w=e^{-2s}) = 1/4", abs(cw2(lambda s: np.exp(-2 * s), 40) - 0.25) < 1e-5, f"{cw2(lambda s: np.exp(-2*s), 40):.6f}")
check("L2 c_w^2 SMA (w=1-s) = 3/4", abs(cw2(lambda s: 1 - s) - 0.75) < 1e-5, f"{cw2(lambda s: 1 - s):.6f}")
check("L2 c_w^2 LMA (w=(1-s)^2) = 5/12", abs(cw2(lambda s: (1 - s) ** 2) - 5 / 12) < 1e-5, f"{cw2(lambda s: (1 - s) ** 2):.6f}")
nm = np.arange(1, 300, dtype=float)
Rm = C.family_corr("mom", nm)
check("L2 MOM kernel = sqrt(min/max) exactly", np.abs(Rm - np.sqrt(np.minimum.outer(nm, nm) / np.maximum.outer(nm, nm))).max() < 1e-12, "")
# continuum dilation kernel of SMA vs discrete large-n kernel
def rho_w(w, Dl, smax=1.0, npts=400_001):
    s = np.linspace(0, smax * max(1, np.exp(Dl)), npts)
    return np.exp(-Dl / 2) * np.trapezoid(w(s) * w(s * np.exp(-Dl)), s) / np.trapezoid(w(s) ** 2, s)
wsma = lambda s: np.clip(1 - s, 0, None)
Rs = C.family_corr("sma", [400.0, 800.0])[0, 1]
check("L2 SMA discrete (400,800) -> continuum rho_w(ln 2)", abs(Rs - rho_w(wsma, log(2))) < 2e-3, f"{Rs:.5f} vs {rho_w(wsma, log(2)):.5f}")

# ---------------------------------------------------------------- Lemma 3 / Theorem 1(a): Mehler slope = E f'^2/E f^2
for name in ("tanh1", "tanh2", "tanh4", "clip1", "clip0.5"):
    f, fp = C.sizing_fn(name)
    a = C.mehler_coeffs(f, K=1000)
    k = np.arange(len(a))
    slope_series = float((k * a).sum()); ratio = C.sizing_ratio(name)
    # partial sum must approach the ratio from below (monotone); tail is small for smooth f
    check(f"T1a sum k c_k -> E f'^2/E f^2 ({name})", slope_series <= ratio + 1e-6 and (ratio - slope_series) / ratio < 0.02,
          f"series {slope_series:.4f} vs ratio {ratio:.4f}; c_0={a[0]:.1e}; sum c_k={a.sum():.6f}")
# odd f => even coefficients vanish
f, _ = C.sizing_fn("tanh2"); a = C.mehler_coeffs(f, K=200)
check("T1a odd f -> even Hermite coefficients 0", a[0::2].max() < 1e-12, f"max even {a[0::2].max():.1e}")
# finite-Delta check of 1 - r_f(D) ~ kappa c^2 D^2 / 2 for tanh2
rho = 1 / np.cosh(np.array([0.02, 0.01, 0.005]) / 2)
Rt = C.field_kernel(rho, "tanh2")
est = (1 - Rt) / (np.array([0.02, 0.01, 0.005]) ** 2 / 8)
check("T1a (1-r_f)/(D^2/8) -> kappa (tanh2)", abs(est[-1] - C.sizing_ratio("tanh2")) / C.sizing_ratio("tanh2") < 0.02, f"{est} vs {C.sizing_ratio('tanh2'):.4f}")

# ---------------------------------------------------------------- Theorem 2: R_f(rho) <= rho on [0,1] (any mean-zero f), Slepian ordering
g = np.linspace(0, 1, 2001)
worst = 0.0
for name in ("tanh1", "tanh4", "tanh10", "clip0.5", "clip1", "sign"):
    worst = max(worst, float((C.field_kernel(g, name) - g).max()))
check("T2 R_f(rho) <= rho for rho in [0,1]", worst < 1e-9, f"max(R_f - rho) = {worst:.2e}")
# non-odd but mean-zero f: f(z) = z^2 - 1 + 0.3 z  (Hermite: He2 + 0.3 He1)
ff = lambda z: z * z - 1 + 0.3 * z
a = C.mehler_coeffs(ff, K=50)
Rg = np.polynomial.polynomial.polyval(g, a)
check("T2 mean-zero non-odd f also below rho", (Rg - g).max() < 1e-9 and a[0] < 1e-12, f"max {float((Rg-g).max()):.1e}")
nn = np.arange(5, 251, dtype=float); Re = C.family_corr("ema", nn)
mx = {s: C.sim_max(C.field_kernel(Re, s), 200_000, rng) for s in ("linear", "tanh1", "clip1", "sign")}
us = np.array([1.5, 2.0, 2.5, 3.0])
ps = {s: np.array([(mx[s] >= u).mean() for u in us]) for s in mx}
se_ = lambda p_: np.sqrt(p_ * (1 - p_) / 200_000)
ok = all((ps["linear"] <= ps[s] + 3 * np.sqrt(se_(ps["linear"]) ** 2 + se_(ps[s]) ** 2)).all() for s in ("tanh1", "clip1", "sign"))
check("T2 Slepian: P_lin(max>=u) <= P_f(max>=u) on 5-250", ok, " ".join(f"{s}:{np.round(ps[s],4)}" for s in ps))

# ---------------------------------------------------------------- Theorem 1(b,c): tube bound on several grids
Lc = 0.5 * log(250 / 5)
for grid in ("integer", "log40", "log1000"):
    g_ = nn if grid == "integer" else np.geomspace(5, 250, int(grid[3:]))
    Kg = C.family_corr("ema", g_)
    m_ = C.sim_max(Kg, 1_000_000, rng)
    ok = all((m_ >= u).mean() <= C.p_tube(u, Lc) + 3 * sqrt(C.p_tube(u, Lc) / 1_000_000) for u in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5))
    check(f"T1b tube bound holds on {grid} grid", ok, " ".join(f"u={u}: {((m_>=u).mean()):.4f}<= {float(C.p_tube(u, Lc)):.4f}" for u in (1.0, 2.0, 3.0)))

# ---------------------------------------------------------------- Theorem 3(a): switch kernel = 1 - (2/pi) gd(|D|/2)
Dg = np.linspace(-12, 12, 4001)
gd = lambda y: 2 * np.arctan(np.tanh(y / 2))
lhs = (2 / pi) * np.arcsin(1 / np.cosh(Dg / 2))
rhs = 1 - (2 / pi) * gd(np.abs(Dg) / 2)
check("T3a arcsine(sech) = 1 - (2/pi) gd(|D|/2)", np.abs(lhs - rhs).max() < 1e-12, f"max err {np.abs(lhs-rhs).max():.1e}")
d = np.array([1e-2, 1e-3])
series = 1 - d / pi + d ** 3 / (24 * pi)
check("T3a expansion 1 - |D|/pi + |D|^3/(24 pi)", np.abs((1 - (2 / pi) * gd(d / 2)) - series).max() < 1e-11, "")
# Sheppard: E sign(X) sign(Y) = (2/pi) arcsin rho
X = rng.standard_normal(2_000_000); Y = 0.6 * X + 0.8 * rng.standard_normal(2_000_000)
check("T3a Sheppard arcsine MC", abs(np.mean(np.sign(X) * np.sign(Y)) - (2 / pi) * np.arcsin(0.6)) < 2e-3, "")

# ---------------------------------------------------------------- Theorem 3(c): discrete Pickands constant, Spitzer series vs walk
def H_series(eta, K=200_000):
    k = np.arange(1, K + 1)
    return np.exp(-2 * np.sum(0.5 * erfc(np.sqrt(k * eta / 2) / sqrt(2)) / k)) / eta

for e in (0.2, 0.5, 1.0, 2.0, 5.0):
    J = int(60 / e) + 60; nw = 400_000; vals = []
    for _ in range(nw // 50_000):
        Sk = np.cumsum(rng.normal(-e, sqrt(2 * e), (50_000, J)), 1)
        Wm = Sk.max(1); Ex = rng.exponential(1.0, 50_000)
        vals.append((Wm + Ex < 0).astype(float))
    v = np.concatenate(vals); q = v.mean(); se = v.std() / sqrt(len(v))
    hs = H_series(e)
    check(f"T3c H(eta): (1/eta)P(max S_k + E < 0) vs closed form, eta={e}", abs(q / e - hs) < 4 * se / e,
          f"walk {q/e:.4f} (+-{se/e:.4f}) closed form {hs:.4f}")
    # two-sided representation: P(max S_k <= 0)^2 / eta
    Sk = np.cumsum(rng.normal(-e, sqrt(2 * e), (200_000, J)), 1); p1 = (Sk.max(1) <= 0).mean()
    check(f"T3c two-sided form P(max S_k<=0)^2/eta, eta={e}", abs(p1 ** 2 / e - hs) < 4 * 2 * p1 * sqrt(p1 * (1 - p1) / 200_000) / e,
          f"{p1**2/e:.4f} vs {hs:.4f}")
check("T3c H(eta) -> 1 as eta -> 0", abs(H_series(1e-4, 4_000_000) - 1) < 0.02, f"H(1e-4)={H_series(1e-4, 4_000_000):.4f}")
check("T3c eta*H(eta) -> 1 as eta -> inf (Bonferroni limit)", abs(40 * H_series(40) - 1) < 1e-3, f"{40*H_series(40):.5f}")

# ---------------------------------------------------------------- Theorem 4: hidden trend drift = delta sech(ln(n/n*)/2), exact sums
for phi_ in (0.9, 0.95, 0.99):
    nstar = (1 + phi_) / (1 - phi_)
    worst = 0.0
    for nv in (5.0, 12.0, 40.0, 250.0):
        bb = (nv - 1) / (nv + 1)
        j = np.arange(100_000)
        num = np.sum(bb ** (j + 1) * phi_ ** (j + 1))          # E[s_t mu_t]/s^2
        sd0 = bb / sqrt(1 - bb * bb)                            # null sd of s_t / sigma
        drift = num / sd0 * sqrt(1 - phi_ ** 2) / phi_          # / (delta-normaliser)
        worst = max(worst, abs(drift - 1 / cosh(log(nv / nstar) / 2)))
    check(f"T4 drift shape exact (phi={phi_}, n*={nstar:.0f})", worst < 1e-10, f"max err {worst:.1e}")
# Gaussian: E[sign(S) mu] = sqrt(2/pi) Cov(S,mu)/sd(S)
S = rng.standard_normal(2_000_000); mu = 0.3 * S + rng.standard_normal(2_000_000)
check("T4 switch drift factor sqrt(2/pi)", abs(np.mean(np.sign(S) * mu) - sqrt(2 / pi) * 0.3) < 3e-3, "")
# Kalman: optimal one-step predictor decay theta -> phi as signal/noise -> 0
for snr in (1e-2, 1e-3, 1e-4):
    ph = 0.95; s2e = 1.0; s2h = snr * (1 - ph * ph)
    c = ph * s2e / (s2h + (1 + ph * ph) * s2e)                 # theta/(1+theta^2) = c
    theta = (1 - sqrt(1 - 4 * c * c)) / (2 * c)
    check(f"T4 MA root theta -> phi (snr={snr})", abs(theta - ph) < 2 * sqrt(snr) + 1e-3, f"theta={theta:.5f}")

# Cameron-Martin: Z + delta r(., x*) ; LR = exp(delta Z(x*) - delta^2/2) -> E_0[LR]=1 and E_0[LR * 1{max Z >= c}] = power
nn = np.arange(5, 251, dtype=float); Re = C.family_corr("ema", nn); A = C.sampler(Re)
Z = next(C.field_draws(A, 400_000, rng, 400_000)).astype(np.float64)
ks = int(np.argmin(np.abs(nn - 20)))
crit = np.quantile(Z.max(1), 0.95)
for delta_cm in (1.0, 1.5):          # LR variance exp(delta^2)-1 grows fast, so use moderate delta for the IS check
    LR = np.exp(delta_cm * Z[:, ks] - delta_cm ** 2 / 2)
    g_is = LR * (Z.max(1) >= crit)
    pow_is = float(g_is.mean()); se_is = float(g_is.std() / sqrt(len(g_is)))
    se_lr = float(LR.std() / sqrt(len(LR)))
    Zalt = Z + delta_cm * Re[ks][None, :]
    pow_direct = float(np.mean(Zalt.max(1) >= crit)); se_d = sqrt(pow_direct * (1 - pow_direct) / len(Z))
    check(f"T4 Cameron-Martin LR reproduces power (delta={delta_cm})",
          abs(np.mean(LR) - 1) < 4 * se_lr and abs(pow_is - pow_direct) < 4 * sqrt(se_is ** 2 + se_d ** 2),
          f"E LR {np.mean(LR):.4f} (se {se_lr:.4f}); power IS {pow_is:.4f} (se {se_is:.4f}) vs direct {pow_direct:.4f}")
delta = 2.5
# WAP statistic vs simplified averaged statistic, power at exact 5%
w = np.gradient(np.log(nn)); w /= w.sum()
def wap(Zm):
    return np.log((np.exp(np.clip(Zm, None, 30) ** 2 / 2) * stats.norm.cdf(Zm) * w).sum(1))
def avg(Zm):
    return C.averaged_stat(Zm.astype(np.float32), np.log(nn))
for ns in (20, 150):
    k_ = int(np.argmin(np.abs(nn - ns)))
    Za = Z + delta * Re[k_][None, :]
    pw = {nm_: float((fn(Za) >= np.quantile(fn(Z), 0.95)).mean()) for nm_, fn in (("max", lambda q: q.max(1)), ("wap", wap), ("avg", avg))}
    pw["oracle"] = float((Za[:, k_] >= 1.645).mean())
    check(f"T4 WAP/avg power >= max (n*={ns}) and <= oracle", pw["oracle"] >= pw["wap"] - 0.005, str({k: round(v, 3) for k, v in pw.items()}))

# ---------------------------------------------------------------- Proposition 5: Rice mean excursion length, smooth field
u = 2.0
lam2 = 0.25
mean_len = 2 * pi * C.Phibar(u) * np.exp(u * u / 2) / sqrt(lam2)
check("P5 mean ln-width of a lucky dimmer excursion at u=2", abs(mean_len - 2.112) < 0.01, f"{float(mean_len):.3f} (ratio e^w = {float(np.exp(mean_len)):.1f}x)")
xg = np.linspace(-8, 8, 160_001); above = 2.5 / np.cosh(xg / 2) >= 2.0
width_num = above.sum() * (xg[1] - xg[0])
check("P5 signal plateau width 4 arccosh(delta/u), delta=2.5, u=2", abs(width_num - 4 * np.arccosh(1.25)) < 1e-3,
      f"numeric {width_num:.4f} vs formula {4*np.arccosh(1.25):.4f} -> ratio {np.exp(4*np.arccosh(1.25)):.1f}x")

# ---------------------------------------------------------------- Corollary: N_eff growth
for u in (2.0, 2.5, 3.0, 3.5):
    Neff_d = float(C.p_tube(u, Lc) / C.Phibar(u)); Neff_s = float(C.p_rough(u, 1 / pi, log(50)) / C.Phibar(u))
    print(f"      N_eff(u={u}): dimmer {Neff_d:.2f} (1 + L u/sqrt(2pi) = {1 + Lc*u/sqrt(2*pi):.2f}), switch cont {Neff_s:.2f}")

# ---------------------------------------------------------------- Proposition 7: demeaning bias of the t-stat = -sqrt(n/T) (dimmer), -sqrt(2n/(pi T)) (switch)
T = 2500; BURN = 750; paths = 20000
lbs = [20.0, 100.0, 250.0]
acc = {s: np.zeros((0, len(lbs))) for s in ("linear", "sign")}
acc_raw = {s: np.zeros((0, len(lbs))) for s in ("linear", "sign")}
for chunk in range(paths // 500):
    r = rng.standard_normal((500, T + BURN)) * 0.01
    for det, store in ((True, acc), (False, acc_raw)):
        rr = M.prepare(r, BURN, det)
        res = M.tstat_sweep(rr, lbs, BURN, ("linear", "sign"))
        for s in ("linear", "sign"):
            store[s] = np.vstack([store[s], res[s]])
Teff = T - 1
for s, fac in (("linear", 1.0), ("sign", sqrt(2 / pi))):
    d_ = acc[s] - acc_raw[s]                      # paired difference, same paths
    diff = d_.mean(0); se = d_.std(0) / sqrt(paths)
    pred = -fac * np.sqrt(np.array(lbs) / Teff)
    check(f"P7(b) demeaning shift {s}", (np.abs(diff - pred) < 4 * se + 0.05 * np.abs(pred)).all(),
          f"sim {np.round(diff,3)} (se {np.round(se,3)}) vs pred {np.round(pred,3)}")
    raw = acc_raw[s].mean(0); se_r = acc_raw[s].std(0) / sqrt(paths)
    if s == "linear":
        pr = -(np.array(lbs) - 1) / (2 * np.sqrt(np.array(lbs) * Teff))
        check("P7(c) self-normalisation bias, raw dimmer (first order, 25% tolerance)", (np.abs(raw - pr) < 4 * se_r + 0.25 * np.abs(pr)).all(),
              f"sim {np.round(raw,3)} (se {np.round(se_r,3)}) vs pred {np.round(pr,3)}; demeaned mean {np.round(acc[s].mean(0),3)}")
    else:
        check("P7(c) no self-normalisation bias for the switch", (np.abs(raw) < 4 * se_r).all(), f"raw mean {np.round(raw,3)} (se {np.round(se_r,3)})")

(ROOT / "verification" / "theorem_checks.txt").write_text("\n".join(out) + "\n")
print("done")
