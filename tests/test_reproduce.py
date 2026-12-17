"""E0 regression checks: the package reproduces reference values of the paper."""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from lee import core as C
from lee import market as M
from lee import benchmarks as B

rng = np.random.default_rng(1)
n = np.arange(5, 251).astype(float)
ok = True


def check(name, val, lo, hi):
    global ok
    good = lo <= val <= hi
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  {name}: {val:.5f}  (expected {lo:.5f} .. {hi:.5f})")


R = C.family_corr("ema", n)
check("EMA kernel vs 2sqrt(nm)/(n+m)", float(np.abs(R - 2 * np.sqrt(np.outer(n, n)) / (n[:, None] + n[None, :])).max()), 0, 1e-9)
for s, v in {"tanh1": 1.178, "tanh2": 1.612, "tanh4": 2.616, "tanh10": 5.769, "clip1": 1.323, "clip0.5": 2.068}.items():
    check(f"sizing ratio {s}", C.sizing_ratio(s), v - 0.002, v + 0.002)
check("EMA L_grid (5-250) vs 0.5 ln 50 = 1.956", C.L_grid(R), 1.90, 1.96)
check("LMA continuum speed", C.FAMILY_SPEED["lma"], 0.3, 2.0)
t0 = time.time()
for sz, ref in (("linear", 0.06418), ("sign", 0.14872)):
    mx = C.sim_max(C.field_kernel(R, sz), 400_000, rng)
    check(f"field P(max>=2) {sz}", float((mx >= 2).mean()), ref - 0.0025, ref + 0.0025)
print(f"  field sims {time.time()-t0:.1f}s")
check("tube formula u=2", float(C.p_tube(2.0, 0.5 * np.log(50))), 0.0648, 0.0650)
check("switch formula u=2", float(C.p_formula(2.0, "ema", 5, 250, "sign")), 0.1571, 0.1573)
check("grid-aware switch u=3 (sim 0.0147)", float(C.p_rough_grid(3.0, np.log(n), 1 / np.pi)), 0.0125, 0.0150)
t0 = time.time()
r = M.simulate_returns("gauss", 2000, 2500 + 750 + 1, rng)
ts = M.tstat_sweep(r, n.astype(int), 750)
check("market gauss P(max>=2) dimmer (prev 0.0536)", float((ts["linear"].max(1) >= 2).mean()), 0.040, 0.068)
check("market gauss P(max>=2) switch (prev 0.1387)", float((ts["sign"].max(1) >= 2).mean()), 0.115, 0.165)
print(f"  market sims {time.time()-t0:.1f}s")
cnt = B.stationary_bootstrap_counts(2500, 200, 10.0, rng)
check("bootstrap counts sum", float(cnt.sum(1).min()), 2500, 2500)
print("ALL PASS" if ok else "SOME CHECKS FAILED")
