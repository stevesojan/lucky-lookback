"""Second check v01: closed-form identities and constants (high precision / quadrature, no simulation).
Run: ../../.venv/Scripts/python.exe -X utf8 v01_identities.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from decimal import Decimal as Dm, getcontext
getcontext().prec = 40
from math import pi, sqrt, log
from scipy import integrate, optimize
from scipy.stats import norm
from vcommon import Phibar, phi, kappa_quad, ema_corr, gd, sizing, moments_1d

res = []


def rep(name, ok, detail=""):
    s = f"{'OK  ' if ok else 'FAIL'} {name}: {detail}"
    print(s, flush=True); res.append(s)


# ---------------- Lemma lem:ema in 40-digit decimal arithmetic at random real lookbacks
rng = np.random.default_rng(777)
def dsech(x):
    return 2 / (x.exp() + (-x).exp())
def datanh(b):
    return ((1 + b) / (1 - b)).ln() / 2
worst = Dm(0)
for _ in range(200):
    n, m = [Dm(repr(float(x))) for x in 1.0001 + rng.random(2) * 2000]
    bn, bm = (n - 1) / (n + 1), (m - 1) / (m + 1)
    r1 = ((1 - bn ** 2) * (1 - bm ** 2)).sqrt() / (1 - bn * bm)
    r2 = 2 * (n * m).sqrt() / (n + m)
    r3 = dsech((m / n).ln() / 2)
    r4 = dsech(datanh(bm) - datanh(bn))
    r5 = (bn * bm / (1 - bn * bm)) / (bn ** 2 / (1 - bn ** 2) * bm ** 2 / (1 - bm ** 2)).sqrt()
    worst = max(worst, abs(r1 - r2), abs(r2 - r3), abs(r3 - r4), abs(r5 - r1), abs(datanh(bn) - n.ln() / 2))
rep("lem:ema all four forms agree (200 random real n,m in (1,2001], 40 digits)", worst < Dm(10) ** -30, f"max diff {float(worst):.1e}")

# ---------------- Lemma lem:scale (a): c_w by adaptive quadrature with analytic derivatives
def cw2(w, dw, a, b, pts=None):
    num = integrate.quad(lambda s: (w(s) / 2 + s * dw(s)) ** 2, a, b, points=pts, limit=400, epsabs=1e-14, epsrel=1e-13)[0]
    den = integrate.quad(lambda s: w(s) ** 2, a, b, points=pts, limit=400, epsabs=1e-14, epsrel=1e-13)[0]
    return num / den
c_ema = cw2(lambda s: np.exp(-2 * s), lambda s: -2 * np.exp(-2 * s), 0, np.inf)
c_sma = cw2(lambda s: 1 - s, lambda s: -1.0, 0, 1)
c_lma = cw2(lambda s: (1 - s) ** 2, lambda s: -2 * (1 - s), 0, 1)
rep("lem:scale c_w^2 EMA = 1/4", abs(c_ema - 0.25) < 1e-12, f"{c_ema:.14f}")
rep("lem:scale c_w^2 SMA = 3/4 (c = sqrt3/2 = 0.866)", abs(c_sma - 0.75) < 1e-12, f"{c_sma:.14f}")
rep("lem:scale c_w^2 LMA = 5/12 (c = 0.6455)", abs(c_lma - 5 / 12) < 1e-12, f"{c_lma:.14f} c={sqrt(c_lma):.4f}")

def rho_w(w, D, upper, pts=None):
    e = np.exp(-D)
    num = integrate.quad(lambda s: w(s) * w(s * e), 0, upper, points=pts, limit=400, epsabs=1e-15, epsrel=1e-13)[0]
    den = integrate.quad(lambda s: w(s) ** 2, 0, upper, points=pts, limit=400, epsabs=1e-15, epsrel=1e-13)[0]
    return np.exp(-D / 2) * num / den

# small-Delta check of (a) for SMA, LMA, EMA
for nm, w, up, c2 in (("SMA", lambda s: np.where(s < 1, 1 - s, 0.0), 3.0, 0.75),
                      ("LMA", lambda s: np.where(s < 1, (1 - s) ** 2, 0.0), 3.0, 5 / 12),
                      ("EMA", lambda s: np.exp(-2 * s), 60.0, 0.25)):
    D = 1e-3
    est = (1 - rho_w(w, D, up, pts=[1.0, np.exp(D)] if up < 10 else None)) / (D * D / 2)
    rep(f"lem:scale(a) (1-rho_w(D))/(D^2/2) -> c_w^2 for {nm} at D=1e-3", abs(est - c2) / c2 < 2e-3, f"{est:.6f} vs {c2:.6f}")

# EMA continuum kernel equals sech(D/2)
D = 0.7
rep("lem:scale EMA profile gives sech(D/2)", abs(rho_w(lambda s: np.exp(-2 * s), D, 80.0) - 1 / np.cosh(D / 2)) < 1e-10, "")

# discrete SMA kernel at large n vs continuum (finite n convergence claim 'by n ~ 20')
def sma_w(n):
    j = np.arange(n - 1); return (n - 1 - j) / n
def lma_w(n):
    j = np.arange(n - 1); return (n - 1 - j) * (n - j) / (n * (n + 1))
for fam, wf, wc in (("SMA", sma_w, lambda s: np.where(s < 1, 1 - s, 0.0)), ("LMA", lma_w, lambda s: np.where(s < 1, (1 - s) ** 2, 0.0))):
    out = []
    for n in (5, 10, 20, 50, 200):
        a, b = wf(n), wf(2 * n)
        r = a @ b[:len(a)] / np.sqrt((a @ a) * (b @ b))
        out.append(f"n={n}: {r:.4f}")
    cont = rho_w(wc, log(2), 3.0, pts=[1.0, 2.0])
    rep(f"lem:scale discrete {fam} corr(n,2n) vs continuum {cont:.4f}", True, ", ".join(out))

# ---------------- Lemma lem:scale (b): jump formula on profiles other than momentum
# (i) w = (1 - s/2) on [0,1), 0 after: jump J = -1/2 at s0 = 1, int w^2 = 7/12 -> slope 3/14
w1 = lambda s: np.where(s < 1, 1 - s / 2, 0.0)
pred1 = (0.25 * 1.0) / (2 * 7 / 12)
for D in (1e-3, -1e-3, 1e-4):
    est = (1 - rho_w(w1, D, 3.0, pts=[1.0, np.exp(D)])) / abs(D)
    rep(f"lem:scale(b) w=(1-s/2)1[0,1): (1-rho)/|D| at D={D:g}", abs(est - pred1) < 2e-3, f"{est:.6f} vs J^2 s0/(2 int w^2) = {pred1:.6f} (=3/14)")
# closed form: rho = e^{-D/2}(9/7 - (2/7) e^{-D}) for D > 0 (derived by hand)
D = 0.3
rep("lem:scale(b) exact closed form e^{-D/2}(9/7-(2/7)e^{-D})", abs(rho_w(w1, D, 3.0, pts=[1.0, np.exp(D)]) - np.exp(-D / 2) * (9 / 7 - 2 / 7 * np.exp(-D))) < 1e-10, "")
# (ii) upward jump, infinite support: w = e^{-s} (s<1), 2 e^{-s} (s>=1): J = e^{-1}, s0 = 1
w2 = lambda s: np.where(s < 1, np.exp(-s), 2 * np.exp(-s))
iw2 = integrate.quad(lambda s: np.exp(-2 * s), 0, 1)[0] + 4 * integrate.quad(lambda s: np.exp(-2 * s), 1, np.inf)[0]
pred2 = np.exp(-2) * 1.0 / (2 * iw2)
for D in (1e-4, -1e-4):
    est = (1 - rho_w(w2, D, 80.0, pts=[1.0, np.exp(D)])) / abs(D)
    rep(f"lem:scale(b) w=e^-s with jump x2 at s0=1: slope at D={D:g}", abs(est - pred2) / pred2 < 5e-3, f"{est:.6f} vs {pred2:.6f}")
# (iii) two jumps: w = 1[0,1) + 1[0,2) (jumps -1 at 1 and -1 at 2): additive prediction (1*1 + 1*2)/(2*int w^2)
w3 = lambda s: np.where(s < 1, 1.0, 0.0) + np.where(s < 2, 1.0, 0.0)
iw3 = 4 * 1 + 1 * 1
pred3 = (1 + 2) / (2 * iw3)
est = (1 - rho_w(w3, 1e-4, 4.0, pts=[1.0, 2.0, np.exp(1e-4), 2 * np.exp(1e-4)])) / 1e-4
rep("lem:scale(b) extension to 2 jumps is additive (sum J_i^2 s_i)", abs(est - pred3) / pred3 < 5e-3, f"{est:.6f} vs {pred3:.6f}")
# MOM exactness
nn = np.arange(1, 200, dtype=float)
G = np.minimum.outer(nn, nn); Rm = G / np.sqrt(np.outer(nn, nn))
rep("lem:scale MOM kernel = sqrt(min/max) = e^{-|D|/2} exactly", np.abs(Rm - np.exp(-np.abs(np.log(np.outer(1 / nn, nn))) / 2)).max() < 1e-12, "")

# ---------------- kappa_f table (tab:sizing) by independent quadrature + closed forms for clip
tab = {"tanh1": 1.178, "tanh2": 1.612, "tanh4": 2.616, "tanh10": 5.769, "clip1": 1.323, "clip0.5": 2.068}
Lr = 0.5 * log(50)
for k, v in tab.items():
    kap = kappa_quad(k)
    rep(f"tab:sizing kappa {k}", abs(kap - v) < 6e-4, f"{kap:.4f} (paper {v}); L_f = {Lr*sqrt(kap):.3f}")
for c in (1.0, 0.5):
    P = 2 * norm.cdf(c) - 1; Ef2 = P - 2 * c * norm.pdf(c) + 2 * c * c * norm.sf(c)
    rep(f"closed form kappa clip{c}", True, f"{P/Ef2:.5f}")
rep("tab:sizing L (5-250) dimmer = 0.5 ln 50", abs(Lr - 1.956) < 5e-4, f"{Lr:.5f}; doubling adds 0.5 ln2 = {0.5*log(2):.4f}")

# ---------------- thm:switch (a) Gudermannian identities and series
y = np.linspace(0, 20, 20001)
rep("gd(y) = 2 arctan tanh(y/2) = arctan sinh y = arccos sech y", max(np.abs(gd(y) - np.arctan(np.sinh(y))).max(), np.abs(gd(y) - np.arccos(1 / np.cosh(y))).max()) < 1e-7, "")
for d in (1e-1, 3e-2):
    exact = 1 - (2 / pi) * float(gd(d / 2))
    ser = 1 - d / pi + d ** 3 / (24 * pi)
    rep(f"(2/pi)arcsin sech(D/2) series error at D={d}", abs(exact - ser) < 0.02 * d ** 5, f"err {exact-ser:.2e}, D^5/(240 pi)*? ~ {d**5:.1e}")
# exact fifth-order coefficient: gd(y) = y - y^3/6 + y^5/24 - ...
dd = np.array([0.2, 0.1, 0.05]); resid = (1 - (2 / pi) * gd(dd / 2)) - (1 - dd / pi + dd ** 3 / (24 * pi))
rep("next term of r_sgn series is -D^5/(384 pi) (gd y^5/24 term, y=D/2)", np.allclose(resid / dd ** 5, -1 / (384 * pi), rtol=2e-2), f"resid/D^5 = {resid/dd**5}, -1/(384pi) = {-1/(384*pi):.3e}")
# C = 2 c_w / pi for SMA (scale family, not EMA)
wS = lambda s: np.where(s < 1, 1 - s, 0.0)
for D in (1e-2, 1e-3):
    est = (2 / pi) * np.arccos(rho_w(wS, D, 3.0, pts=[1.0, np.exp(D)])) / D
    rep(f"C = 2 c_w/pi for SMA at D={D}", abs(est - 2 * sqrt(0.75) / pi) < 3e-3, f"{est:.5f} vs {2*sqrt(.75)/pi:.5f}")

# ---------------- Pickands alpha=2 <-> Rice consistency (normalisations)
lam2 = 0.37; u = 5.0; Lam = 2.0
pick = Lam * sqrt(lam2 / 2) * (1 / sqrt(pi)) * u * Phibar(u)
rice = Lam * sqrt(lam2) * np.exp(-u * u / 2) / (2 * pi)
rep("Pickands(alpha=2, C=lam2/2, H2=1/sqrt(pi)) ~ Rice  (ratio at u=5)", abs(pick / rice - 1) < 0.05, f"ratio {pick/rice:.4f} (-> 1 as u->inf: u Phibar/phi = {u*Phibar(u)/phi(u):.4f})")

# ---------------- prop:plateau (a), (c)
u = 2.0
l = 2 * pi * Phibar(u) * np.exp(u * u / 2) / 0.5
rep("prop:plateau(a) EMA dimmer mean excursion length at u=2", abs(l - 2.11) < 0.005, f"{l:.4f}, exp = {np.exp(l):.2f}")
for m0, uu in ((2.5, 2.0), (3.0, 2.0), (4.0, 3.0)):
    x = np.linspace(-20, 20, 4_000_001); mx = m0 / np.cosh(x / 2)
    width = x[mx >= uu].ptp() if hasattr(x, 'ptp') else np.ptp(x[mx >= uu])
    rep(f"prop:plateau(c) width 4 arccosh(m/u), m={m0}, u={uu}", abs(width - 4 * np.arccosh(m0 / uu)) < 1e-4, f"{width:.5f} vs {4*np.arccosh(m0/uu):.5f} (ratio n_end/n_start = {np.exp(width):.1f}x)")
rep("NOTE main check P5 prints 2 arccosh (half-width) = 1.386 -> 4.0x; full width is 2.773 -> 16x", True, "")

# ---------------- cor:neff Mills ratio expansion
for u in (2.0, 3.0, 5.0, 10.0):
    mills = phi(u) / Phibar(u)
    rep(f"Mills phi/Phibar vs u + 1/u at u={u}", True, f"{mills:.5f} vs {u + 1/u:.5f} (diff {mills-u-1/u:+.2e}, u^-3 = {u**-3:.1e})")

# ---------------- thm:trend (b): Cameron-Martin density on a grid that misses x*
nn = np.arange(5, 251, 10, dtype=float); x = np.log(nn)
K = ema_corr(nn)
xs = 0.5 * (x[7] + x[8])                      # x* between grid points
k = 2 * np.sqrt(nn * np.exp(xs)) / (nn + np.exp(xs))
Kinv_k = np.linalg.solve(K + 1e-12 * np.eye(len(nn)), k)
varhat = float(k @ Kinv_k)
delta = 2.5
rep("thm:trend(b) x* between integer-step-10 grid points: E_0 exp(d Zhat - d^2/2) = exp(d^2 (Var Zhat - 1)/2)", True,
    f"Var Zhat = {varhat:.8f}, factor {np.exp(delta**2*(varhat-1)/2):.6f} (analytic; plain MC is useless here)")
# coarser grid makes it visible
nn2 = np.array([5., 20., 80., 250.]); K2 = ema_corr(nn2); xs2 = log(40.)
k2 = 2 * np.sqrt(nn2 * 40.) / (nn2 + 40.); v2 = float(k2 @ np.linalg.solve(K2, k2))
rep("thm:trend(b) coarse grid {5,20,80,250}, x*=ln 40", True, f"Var Zhat = {v2:.4f}; wrong normaliser off by factor exp(d^2(1-Var)/2) = {np.exp(delta**2*(1-v2)/2):.3f} at delta=2.5")

# ---------------- thm:trend (c) one-sided WAP identity
for z in (-1.0, 0.5, 2.0):
    lhs = integrate.quad(lambda d: np.exp(d * z - d * d / 2), 0, np.inf)[0]
    rhs = sqrt(2 * pi) * np.exp(z * z / 2) * norm.cdf(z)
    rep(f"int_0^inf e^(dz-d^2/2) dd = sqrt(2pi) e^(z^2/2) Phi(z) at z={z}", abs(lhs - rhs) < 1e-9, "")
# Andrews-Ploberger: centred Gaussian weight N(0,c) on delta gives (1+c)^-1/2 exp(c z^2 / (2(1+c)))
c = 3.0
for z in (0.3, 2.2):
    lhs = integrate.quad(lambda d: np.exp(d * z - d * d / 2) * norm.pdf(d, scale=sqrt(c)), -np.inf, np.inf)[0]
    rep(f"Exp-LM form with N(0,c) weight at z={z}", abs(lhs - (1 + c) ** -0.5 * np.exp(c * z * z / (2 * (1 + c)))) < 1e-9, "")
# (d) relative efficiency
rep("thm:trend(d) E|Z| = sqrt(2/pi); (dimmer/switch drift)^2 = pi/2", True, f"{(1/sqrt(2/pi))**2:.5f} = {pi/2:.5f}")

# ---------------- prop:drift (b) constants
for n in (5, 20, 250):
    b = (n - 1) / (n + 1); j = np.arange(200000)
    l1 = (b ** (j + 1)).sum(); l2 = sqrt((b ** (2 * j + 2)).sum())
    rep(f"prop:drift EMA ||theta||_1/||theta||_2 = sqrt(n) at n={n}", abs(l1 / l2 - sqrt(n)) < 1e-8 and abs(l1 - (n - 1) / 2) < 1e-8, f"{l1/l2:.10f}")
for nm in ("tanh1", "tanh2", "clip1"):
    f = sizing(nm); z = np.linspace(-12, 12, 2_400_001); w = phi(z) * (z[1] - z[0])
    fp = (np.gradient(f(z), z))
    efp = float(np.sum(fp * w)); ef2 = float(np.sum(f(z) ** 2 * w))
    rep(f"prop:drift bias factor E f'/sqrt(E f^2) for {nm}", True, f"{efp/np.sqrt(ef2):.5f}")
rep("prop:drift bias factor sign: 2 phi(0) = sqrt(2/pi)", abs(2 * phi(0) - sqrt(2 / pi)) < 1e-15, f"{2*phi(0):.6f}")

# ---------------- tab:crit formula column = tube bound solved for u
for lo, hi, f5, f1 in ((5, 50, 1.977, 2.631), (5, 100, 2.044, 2.689), (20, 250, 2.000, 2.651), (5, 250, 2.119, 2.753)):
    L = 0.5 * log(hi / lo)
    g = lambda u, a: Phibar(u) + L * np.exp(-u * u / 2) / (2 * pi) - a
    u5 = optimize.brentq(g, 0.5, 6, args=(0.05,)); u1 = optimize.brentq(g, 0.5, 6, args=(0.01,))
    rep(f"tab:crit formula {lo}-{hi}", abs(u5 - f5) < 6e-4 and abs(u1 - f1) < 6e-4, f"L={L:.3f} u5={u5:.4f} u1={u1:.4f} (paper {f5}, {f1})")

# ---------------- cor:grid L_grid for the integer grid
for lo, hi in ((5, 250), (5, 50), (10, 500)):
    nn = np.arange(lo, hi + 1, dtype=float); K = ema_corr(nn)
    Lg = np.arccos(np.clip(np.diag(K, 1), -1, 1)).sum()
    Ks = (2 / pi) * np.arcsin(K); Lgs = np.arccos(np.clip(np.diag(Ks, 1), -1, 1)).sum()
    rep(f"cor:grid L_grid {lo}-{hi}: dimmer vs L, switch", Lg <= 0.5 * log(hi / lo), f"dimmer {Lg:.5f} vs L {0.5*log(hi/lo):.5f}; switch L_grid {Lgs:.3f}")

pathlib.Path(__file__).with_suffix(".log").write_text("\n".join(res) + "\n", encoding="utf8")
