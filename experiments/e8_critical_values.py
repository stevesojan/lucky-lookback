"""E8: corrected 5% and 1% critical t-values for common EMA lookback ranges (integer grids).
Dimmer: closed form (tube, solved for u) and exact simulation; switch: exact simulation and grid-aware formula.
Also the polygonal sweep length L_grid = sum arccos K_(i,i+1) (a valid bound on any grid, Corollary in Sec. 4).
"""
from common import RES
import sys, time
import numpy as np
from math import log, pi
from scipy.optimize import brentq
from lee import core as C

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 4_000_000          # dimmer draws
REPS_SGN = int(sys.argv[2]) if len(sys.argv) > 2 else 2_000_000      # switch draws
rng = np.random.default_rng(8008)
RANGES = [(5, 50), (10, 100), (20, 200), (5, 100), (5, 250), (10, 250), (20, 250), (10, 500)]

if __name__ == "__main__":
    t0 = time.time()
    lines = ["E8 corrected critical t-values, EMA, integer grid, one-sided (exact = simulation of the closed-form kernel)",
             f"{'range':>8} {'m':>4} | dimmer 5%: formula  exact | 1%: formula exact | switch 5%: grid-formula exact | 1%: exact | Bonf 5%"]
    rows = []
    for lo, hi in RANGES:
        n = np.arange(lo, hi + 1, dtype=float); x = np.log(n)
        R = C.family_corr("ema", n)
        L = 0.5 * log(hi / lo)
        out = {}
        for a in (0.05, 0.01):
            out[("lin_f", a)] = brentq(lambda u: float(C.p_tube(u, L)) - a, 0.5, 6)
            out[("sgn_g", a)] = brentq(lambda u: float(C.p_rough_grid(u, x, 1 / pi)) - a, 1.0, 6)
        for sz in ("linear", "sign"):
            mx = C.sim_max(C.field_kernel(R, sz), REPS if sz == "linear" else REPS_SGN, rng)
            for a in (0.05, 0.01):
                out[(sz, a)] = float(np.quantile(mx, 1 - a))
        bonf = float(-np.asarray(__import__("scipy").stats.norm.ppf(0.05 / len(n))))
        Lg_lin = C.L_grid(R); Lg_sgn = C.L_grid(C.field_kernel(R, "sign"))
        line = (f"{lo:>3}-{hi:<4} {len(n):>4} | {out[('lin_f',0.05)]:.3f} {out[('linear',0.05)]:.3f} | "
                f"{out[('lin_f',0.01)]:.3f} {out[('linear',0.01)]:.3f} | {out[('sgn_g',0.05)]:.3f} {out[('sign',0.05)]:.3f} | "
                f"{out[('sign',0.01)]:.3f} | {bonf:.3f}   L={L:.3f} L_grid(lin)={Lg_lin:.3f} L_grid(sign)={Lg_sgn:.1f}")
        print(line, flush=True); lines.append(line)
    lines.append(f"E8 done in {time.time()-t0:.0f}s")
    (RES / "E8_critical_values.txt").write_text("\n".join(lines) + "\n")
