"""E1: accuracy of the closed-form p-values on the null Gaussian field.
(a) 6 lookback ranges x 8 sizings x u in {2,...,4}, 1M reps, Wilson 95% intervals.
(b) grid density on 5-250 (log-spaced grids) for linear, sign, tanh4.
Also saves sorted null maxima for the 5-250 integer grid (used for exact p-values in E4/E6).
"""
from common import ROOT, RES, CACHE
import sys, time, csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from math import log
from lee import core as C

RANGES = [(5, 250), (10, 100), (2, 500), (20, 200), (50, 250), (3, 30)]
SIZINGS = ["linear", "sign", "tanh1", "tanh2", "tanh4", "tanh10", "clip0.5", "clip1"]
US = [2.0, 2.5, 3.0, 3.5, 4.0]
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000


def task_range(args):
    lo, hi, sz, seed = args
    rng = np.random.default_rng(seed)
    n = np.arange(lo, hi + 1).astype(float)
    K = C.field_kernel(C.family_corr("ema", n), sz)
    t0 = time.time()
    mx = C.sim_max(K, REPS, rng)
    rows = []
    for u in US:
        k = int((mx >= u).sum()); p = k / REPS; ci = C.wilson(k, REPS)
        f = float(C.p_formula(u, "ema", lo, hi, sz))
        fg = float(C.p_rough_grid(u, np.log(n), 1 / np.pi)) if sz == "sign" else np.nan
        tube_grid = float(C.p_tube(u, C.L_grid(K))) if sz != "sign" else np.nan
        rows.append(dict(range=f"{lo}-{hi}", sizing=sz, u=u, sim=p, ci_lo=ci[0], ci_hi=ci[1], formula=f,
                         formula_err=f / p - 1 if p > 0 else np.nan, grid_aware=fg,
                         grid_aware_err=fg / p - 1 if p > 0 and np.isfinite(fg) else np.nan, tube_Lgrid=tube_grid,
                         ratio=C.sizing_ratio(sz), L_cont=C.L_smooth("ema", lo, hi, sz) if sz != "sign" else np.nan,
                         L_grid=C.L_grid(K)))
    if (lo, hi) == (5, 250):
        np.save(CACHE / f"nullmax_ema_5_250_{sz}.npy", np.sort(mx))
    return rows, f"{lo}-{hi} {sz} {time.time()-t0:.0f}s"


def task_grid(args):
    npts, sz, seed = args
    rng = np.random.default_rng(seed)
    n = np.arange(5, 251).astype(float) if npts == 246 else np.unique(np.geomspace(5, 250, npts))
    K = C.field_kernel(C.family_corr("ema", n), sz)
    mx = C.sim_max(K, REPS // 2, rng)
    rows = []
    for u in (2.0, 2.5, 3.0):
        p = float((mx >= u).mean())
        rows.append(dict(npts=len(n), grid="integer" if npts == 246 else "log", sizing=sz, u=u, sim=p,
                         formula=float(C.p_formula(u, "ema", 5, 250, sz)),
                         grid_aware=float(C.p_rough_grid(u, np.log(n), 1 / np.pi)) if sz == "sign" else np.nan))
    return rows, f"grid {npts} {sz}"


def write(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    t0 = time.time()
    C._walk_tables()
    jobs_a = [(lo, hi, sz, 1000 + i) for i, ((lo, hi), sz) in enumerate([(r, s) for r in RANGES for s in SIZINGS])]
    jobs_b = [(p, sz, 5000 + i) for i, (p, sz) in enumerate([(p, s) for p in (5, 10, 25, 50, 100, 246, 1000)
                                                              for s in ("linear", "sign", "tanh4")])]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    ra, rb = [], []
    with ProcessPoolExecutor(workers) as ex:
        for rows, msg in ex.map(task_range, jobs_a):
            ra += rows; print(msg, flush=True)
        for rows, msg in ex.map(task_grid, jobs_b):
            rb += rows; print(msg, flush=True)
    write(ra, RES / "E1_accuracy.csv"); write(rb, RES / "E1_grid_density.csv")
    with open(RES / "E1_summary.txt", "w") as fh:
        fh.write(f"E1 null accuracy, {REPS:,} reps per cell; error = formula/sim - 1\n")
        for r in ra:
            ga = f" grid-aware {r['grid_aware']:.5f} ({r['grid_aware_err']*100:+.1f}%)" if r["sizing"] == "sign" else ""
            fh.write(f"{r['range']:>7} {r['sizing']:8} u={r['u']:.1f} sim {r['sim']:.5f} [{r['ci_lo']:.5f},"
                     f"{r['ci_hi']:.5f}] formula {r['formula']:.5f} ({r['formula_err']*100:+.1f}%){ga}\n")
        fh.write("\nE1b grid density on 5-250\n")
        for r in rb:
            fh.write(f"{r['sizing']:7} {r['grid']:7} pts={r['npts']:5d} u={r['u']} sim {r['sim']:.4f} formula "
                     f"{r['formula']:.4f}" + (f" grid-aware {r['grid_aware']:.4f}" if r['sizing'] == 'sign' else "")
                     + "\n")
    print(f"E1 done in {time.time()-t0:.0f}s")
