"""Second check v08: prop:plateau (a) mean excursion length of the stationary null field in x = ln n.
Long uniform grid (spacing 0.01) via circulant embedding (not the main code's eigen-sampler on the integer grid).
Claim: l_f(u) = 2 pi Phibar(u) e^{u^2/2} / (c sqrt(kappa_f)), c = 1/2 for EMA.
Also: switch field (kappa = inf): mean run length on grids of spacing h shrinks with h (no continuum limit), while the
cluster width stays of order 1/(C u^2).
"""
import sys, pathlib, time, pickle
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from math import sqrt, pi
from vcommon import circulant_sampler, Phibar, kappa_quad, gd

rng = np.random.default_rng(1234567)
res = []


def rep(s):
    print(s, flush=True); res.append(s)


KER = pickle.loads(pathlib.Path(__file__).with_name("kernels.pkl").read_bytes())


def excursions(draw, ndraw, us, h):
    above = {u: 0 for u in us}; ups = {u: 0 for u in us}
    for _ in range(ndraw):
        for X in draw(rng):
            for u in us:
                a = X >= u
                above[u] += int(a.sum())
                ups[u] += int((~a[:-1] & a[1:]).sum())
    return {u: (above[u] * h / max(ups[u], 1), ups[u]) for u in us}


h = 0.01; N = 2 ** 17
for nm, kap in (("linear", 1.0), ("tanh2", kappa_quad("tanh2")), ("tanh4", kappa_quad("tanh4"))):
    cov = (lambda D: 1 / np.cosh(D / 2)) if nm == "linear" else (lambda D, nm=nm: KER[nm](1 / np.cosh(D / 2)))
    draw = circulant_sampler(cov, N, h)
    t0 = time.time()
    out = excursions(draw, 150, (1.5, 2.0, 2.5), h)
    for u, (l, n_up) in out.items():
        pred = 2 * pi * Phibar(u) * np.exp(u * u / 2) / (0.5 * sqrt(kap))
        se = l / sqrt(n_up)  # rough (geometric-like spread)
        rep(f"{nm:7s} u={u}: mean excursion length {l:.4f} (~se {se:.3f}, {n_up} upcrossings) vs Rice {pred:.4f}  ratio {l/pred:.3f} [{time.time()-t0:.0f}s]")

# switch: run length depends on the grid
for hh in (0.05, 0.01, 0.002):
    draw = circulant_sampler(lambda D: 1 - (2 / pi) * gd(D / 2), 2 ** 16, hh)
    out = excursions(draw, 60, (2.0,), hh)
    l, n_up = out[2.0]
    rep(f"switch u=2 grid spacing {hh}: mean run length {l:.4f} ({n_up} runs); 1/(C u^2) = {pi/4:.3f}; runs per unit x = {n_up/(60*2*(2**16)*hh):.3f}")
pathlib.Path(__file__).with_suffix(".log").write_text("\n".join(res) + "\n", encoding="utf8")
