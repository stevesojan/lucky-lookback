"""Second check v03: brute-force tests of thm:switch (c)-(d) on actual Gaussian processes.

(1) Cluster (extremal-index) rate at finite u, computed exactly by conditional simulation:
    theta_u(delta) = P(max_{1<=k<=K} X(k delta) <= u | X(0) > u), so that the grid-exceedance cluster rate per unit x is
    Phibar(u) theta_u / delta. Theory: Phibar(u) theta_u / delta ~ C u^2 Phibar(u) H(eta), i.e. theta_u -> eta H(eta).
    Kernels: switch kernel r(D) = 1 - (2/pi) gd(|D|/2) (C = 1/pi) and Ornstein-Uhlenbeck e^{-|D|} (C = 1).
(2) Full-window maximum of the switch field on a uniform grid over Lambda = ln 50, by importance sampling,
    vs C Lambda u^2 Phibar(u) H(eta) (thm:switch(d)) and vs the continuum C Lambda u^2 Phibar(u) (thm:switch(c)).
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from math import sqrt, pi, log
from scipy.special import ndtri
from vcommon import Phibar, gd, H_series, p_max_is, sqrt_factor

rng = np.random.default_rng(31337)
res = []


def rep(s):
    print(s, flush=True); res.append(s)


def theta_u(kern, C, u, eta, paths=400_000):
    delta = eta / (C * u * u)
    K = int(np.ceil(60 / eta)) + 5                # covers 60 units of the u^2-scaled time
    t = np.arange(0, K + 1) * delta
    R = kern(np.abs(t[:, None] - t[None, :]))
    r0 = R[0, 1:]
    S = R[1:, 1:] - np.outer(r0, r0)
    w, V = np.linalg.eigh((S + S.T) / 2)
    A = V * np.sqrt(np.clip(w, 0, None))
    ok = 0.0; done = 0; chunk = max(2000, int(3e7 // K))
    while done < paths:
        m = min(chunk, paths - done)
        z0 = -ndtri(rng.random(m) * Phibar(u))
        X = z0[:, None] * r0[None, :] + rng.standard_normal((m, A.shape[1])) @ A.T
        ok += float((X.max(1) <= u).sum()); done += m
    th = ok / paths
    return th, sqrt(th * (1 - th) / paths)


kern_sgn = lambda D: 1 - (2 / pi) * gd(D / 2)
kern_ou = lambda D: np.exp(-D)
rep("(1) cluster rate: theta_u(delta)/(eta H(eta)) -> 1 as u -> inf  (eta = C u^2 delta)")
t0 = time.time()
for name, kern, C in (("OU", kern_ou, 1.0), ("switch-gd", kern_sgn, 1 / pi)):
    for eta in (0.1, 0.5, 2.0):
        row = []
        for u in (3.0, 4.0, 6.0, 9.0):
            th, se = theta_u(kern, C, u, eta, paths=200_000 if eta < 0.3 else 400_000)
            row.append(f"u={u}: {th/(eta*H_series(eta)):.4f}+-{se/(eta*H_series(eta)):.4f}")
        rep(f"  {name:9s} eta={eta:<4} eta*H={eta*H_series(eta):.4f}  " + "  ".join(row))
rep(f"  [{time.time()-t0:.0f}s]")

rep("(2) full window Lambda = ln 50, switch kernel, uniform grid: P(max >= u) by importance sampling")
Lam = log(50.0); C = 1 / pi
for eta in (0.5, 2.0):
    for u in (3.0, 4.0, 5.5, 7.0):
        delta = eta / (C * u * u)
        m = int(np.floor(Lam / delta)) + 1
        x = np.arange(m) * delta
        K = kern_sgn(np.abs(x[:, None] - x[None, :]))
        A = sqrt_factor(K)
        p, se = p_max_is(K, u, 200_000, rng, A=A)
        Lam_eff = (m - 1) * delta
        pred_d = C * Lam_eff * u * u * Phibar(u) * H_series(eta)
        pred_c = C * Lam_eff * u * u * Phibar(u)
        rep(f"  eta={eta} u={u} m={m:4d}: P={p:.4e}+-{se:.1e}  P/[thm d]={p/pred_d:.4f}  (P-Phibar)/[thm d]={(p-Phibar(u))/pred_d:.4f}  P/[continuum c]={p/pred_c:.4f}  H(eta)={H_series(eta):.4f}")
pathlib.Path(__file__).with_suffix(".log").write_text("\n".join(res) + "\n", encoding="utf8")
