"""Second check v06b: first-order finite-T correction for thm:trend (dimmer), compared with v06 simulation means.
Correction: the hidden trend adds Var(s^mu)/Var(s^eps) = s_T^2 (1+beta phi)/(1-beta phi) to the signal variance and
s_T^2 to the return variance, and the t-ratio has the self-normalisation bias -0.5 sqrt(n/T) (EMA dimmer).
m_T(n) ~ delta rho(n,n*) / sqrt((1 + s2 (1+b phi)/(1-b phi)) (1 + s2)) - 0.5 sqrt(n/T)."""
import re, pathlib
import numpy as np
from math import sqrt
phi_, delta = 0.95, 2.5; nstar = (1 + phi_) / (1 - phi_)
txt = pathlib.Path(__file__).with_name("v06_trend.log").read_text(encoding="utf8").splitlines()
out = []
for i, line in enumerate(txt):
    m = re.match(r"-- generator=(\w+) T=(\d+)", line)
    if not m:
        continue
    gen, T = m.group(1), int(m.group(2))
    lin = txt[i + 1]
    pairs = re.findall(r"n=(\d+):([\d.]+)/([\d.]+)", lin)
    n = np.array([float(p[0]) for p in pairs]); sim = np.array([float(p[1]) for p in pairs])
    s2 = delta * sqrt(1 - phi_ ** 2) / (phi_ * sqrt(T))
    b = (n - 1) / (n + 1)
    rho = 2 * np.sqrt(n * nstar) / (n + nstar)
    corr = delta * rho / np.sqrt((1 + s2 * (1 + b * phi_) / (1 - b * phi_)) * (1 + s2)) - 0.5 * np.sqrt(n / T)
    out.append(f"{gen:5s} T={T}: max|sim - delta*sech| = {np.abs(sim - delta*rho).max():.3f};  max|sim - corrected| = {np.abs(sim - corr).max():.3f}; at n*: sim {sim[5]:.3f}, limit {delta:.3f}, corrected {corr[5]:.3f}")
for T in (2500, 10000):
    for ns in (20, 39, 150):
        ph = (ns - 1) / (ns + 1); s2 = delta * sqrt(1 - ph ** 2) / (ph * sqrt(T))
        fac = 1 / sqrt((1 + s2 * (1 + ph * ph) / (1 - ph * ph)) * (1 + s2))
        out.append(f"attenuation at n=n*={ns}, T={T}, delta=2.5: factor {fac:.3f} -> mean t at n* ~ {delta*fac - 0.5*sqrt(ns/T):.2f} (limit 2.50)")
print("\n".join(out)); pathlib.Path(__file__).with_suffix(".log").write_text("\n".join(out) + "\n", encoding="utf8")
