"""E3: beyond EMA. Rule families as scale families of return weights w(j/n):
  ema (w = e^{-2x}), sma (price - SMA: w = 1-x), lma (price - LMA: w = (1-x)^2), mom (P_t - P_{t-n}: w = 1 on [0,1]).
Claim: the sweep is stationary in ln n, with speed c_w = sqrt(int (w/2 + x w')^2 / int w^2).
  smooth weights (ema, sma, lma): linear sizing -> tube formula with L = c_w ln(nmax/nmin);
                                   sign sizing -> Pickands with C = (2/pi) c_w.
  box weights (mom): kernel sqrt(min/max) = exp(-|D|/2) (Ornstein-Uhlenbeck in ln n) -> rough even for linear
                     sizing (C = 1/2); sign sizing is rougher still (alpha = 1/2) -> simulation only.
"""
from common import RES, CACHE
import sys, time, csv
import numpy as np
from math import log, pi
from concurrent.futures import ProcessPoolExecutor
from lee import core as C

FAMILIES = ["ema", "sma", "lma", "mom"]
RANGES = [(5, 250), (10, 100)]
US = [2.0, 2.5, 3.0, 3.5]
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000


def task(args):
    fam, lo, hi, sz, seed = args
    rng = np.random.default_rng(seed)
    n = np.arange(lo, hi + 1).astype(float)
    R = C.family_corr(fam, n)
    K = C.field_kernel(R, sz)
    mx = C.sim_max(K, REPS, rng)
    c = C.FAMILY_SPEED[fam]
    rows = []
    for u in US:
        p = float((mx >= u).mean()); ci = C.wilson(int((mx >= u).sum()), REPS)
        f_cont = float(C.p_formula(u, fam, lo, hi, sz))
        if sz == "linear" and np.isfinite(c):
            f_grid = float(C.p_tube(u, C.L_grid(K)))
        elif sz == "sign" and np.isfinite(c):
            f_grid = float(C.p_rough_grid(u, np.log(n), (2 / pi) * c))
        elif fam == "mom" and sz == "linear":
            f_grid = float(C.p_rough_grid(u, np.log(n), 0.5))
        else:
            f_grid = np.nan
        rows.append(dict(family=fam, range=f"{lo}-{hi}", sizing=sz, u=u, sim=p, ci_lo=ci[0], ci_hi=ci[1],
                         formula_continuum=f_cont, err_cont=f_cont / p - 1, formula_grid=f_grid,
                         err_grid=f_grid / p - 1, speed_cont=c,
                         speed_grid=C.L_grid(R) / log(hi / lo)))
    return rows


def stationarity_rows():
    out = []
    for fam in FAMILIES:
        for n0 in (5, 10, 20, 50, 100, 125):
            R = C.family_corr(fam, np.array([n0, 2 * n0], float))
            out.append(dict(family=fam, n=n0, corr_n_2n=float(R[0, 1])))
    return out


if __name__ == "__main__":
    t0 = time.time()
    C._walk_tables()
    jobs = [(f, lo, hi, s, 300 + i) for i, (f, (lo, hi), s) in
            enumerate([(f, r, s) for f in FAMILIES for r in RANGES for s in ("linear", "sign")])]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(task, jobs):
            rows += r; print(r[0]["family"], r[0]["range"], r[0]["sizing"], flush=True)
    st = stationarity_rows()
    with open(RES / "E3_families.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(RES / "E3_summary.txt", "w") as fh:
        fh.write("E3 rule families. Continuum speeds c_w: " +
                 ", ".join(f"{f}={C.FAMILY_SPEED[f]:.4f}" for f in FAMILIES) + "\n")
        fh.write("Log-stationarity check: corr(n, 2n) should not depend on n\n")
        for s in st:
            fh.write(f"  {s['family']:4} n={s['n']:4d} corr(n,2n)={s['corr_n_2n']:.4f}\n")
        fh.write(f"\nP(max t >= u), {REPS:,} field draws; continuum formula and grid-aware version\n")
        for r in rows:
            fh.write(f"{r['family']:4} {r['range']:7} {r['sizing']:6} u={r['u']:.1f} sim {r['sim']:.5f} "
                     f"[{r['ci_lo']:.5f},{r['ci_hi']:.5f}] cont {r['formula_continuum']:.5f} ({r['err_cont']*100:+.1f}%) "
                     f"grid {r['formula_grid']:.5f} ({r['err_grid']*100:+.1f}%)  speed grid/cont "
                     f"{r['speed_grid']:.3f}/{r['speed_cont']:.3f}\n")
    print(f"E3 done in {time.time()-t0:.0f}s")
