"""E4: benchmarks. Which correction keeps the false-alarm rate at its nominal level, and which finds real trends?
Tests: naive, Bonferroni, Sidak with Li-Ji M_eff, DSR (N = 246 and N = M_eff), White Reality Check, Hansen SPA_c
(stationary bootstrap, mean block 10, B = 1000), ours (closed form; grid-aware for sign), ours exact (field table),
averaged statistic (Andrews-Ploberger-style exponential average, exact field table).
(a) size on simulated null markets (T = 2500): gauss, garch, drift raw, drift + detrend, garch + detrend
(b) power on simulated markets with a hidden AR(1) trend (detrended, the recommended procedure)
(c) power in the field model (local alternatives) for the tests computable from the t-curve alone
"""
from common import RES, CACHE, GRID
import sys, time, csv
import numpy as np
from math import pi, sqrt, log
from concurrent.futures import ProcessPoolExecutor
from lee import core as C
from lee import market as M
from lee import benchmarks as BM

BURN, T = 750, 2500
n = np.array(GRID, float)
x = np.log(n)
LAM = log(250 / 5)
TESTS = ["naive", "bonferroni", "sidak_meff", "dsr_N", "dsr_meff", "rc", "spa", "ours_formula", "ours_grid",
         "ours_exact", "averaged", "robust"]
ROBUST_B = 10_000          # Gaussian-limit draws per sweep for the heteroskedasticity-robust calibration
SIZINGS = ("linear", "sign")


def null_tables():
    tabs = {}
    rng = np.random.default_rng(4040)
    R = C.family_corr("ema", n)
    for s in SIZINGS:
        f_max = CACHE / f"nullmax_ema_5_250_{s}.npy"
        f_avg = CACHE / f"e4_null_avg_ema_5_250_{s}.npy"
        if not f_avg.exists():
            A = C.sampler(C.field_kernel(R, s))
            av = np.concatenate([C.averaged_stat(Z, x) for Z in C.field_draws(A, 400_000, rng, 50_000)])
            np.save(f_avg, np.sort(av).astype(np.float32))
        tabs[s] = (np.load(f_max), np.load(f_avg))
    return tabs


def ours_formula(s):
    if s == "linear":
        return lambda m: min(1.0, float(C.p_tube(m, 0.5 * LAM)))
    return lambda m: min(1.0, float(C.p_rough(m, 1 / pi, LAM)))


def ours_grid(s):
    if s == "linear":
        return ours_formula(s)
    return lambda m: min(1.0, float(C.p_rough_grid(max(m, 0.5), x, 1 / pi)))


def run_paths(args):
    kind, detrend, trend, npaths, seed = args
    rng = np.random.default_rng(seed)                  # seed is a tuple (block, config, job): streams never overlap
    rng_rob = np.random.default_rng(list(seed) + [1])
    tabs = null_tables()
    C._walk_tables()
    out = {s: [] for s in SIZINGS}
    tb = []
    for c in range(0, npaths, 20):
        m = min(20, npaths - c)
        r = M.prepare(M.simulate_returns(kind, m, BURN + 1 + T, rng, trend=trend), BURN, detrend)
        _, pnl = M.tstat_sweep(r, GRID, BURN, SIZINGS, keep_pnl=True)
        for i in range(m):
            counts = BM.stationary_bootstrap_counts(T, 1000, 10.0, rng)
            for s in SIZINGS:
                t0 = time.time()
                res, _ = BM.all_tests(pnl[s][i].astype(np.float64), ours_formula(s),
                                      lambda mm, s=s: C.exact_p(tabs[s][0], mm), tabs[s][1], x, counts=counts,
                                      robust_B=ROBUST_B, robust_rng=rng_rob)
                res["ours_grid"] = ours_grid(s)(res["max_t"])
                tb.append(time.time() - t0)
                out[s].append(res)
    return kind, detrend, trend, out


def summarise(results, alphas=(0.05, 0.01)):
    rows = []
    for s in SIZINGS:
        rs = results[s]
        row = dict(sizing=s, paths=len(rs), mean_max_t=float(np.mean([r["max_t"] for r in rs])),
                   mean_meff=float(np.mean([r["meff"] for r in rs])))
        for a in alphas:
            for t in TESTS:
                row[f"{t}@{a}"] = float(np.mean([r[t] <= a for r in rs]))
        rows.append(row)
    return rows


def field_power(reps=200_000):
    """Local alternatives in the field model: tests computable from the t-curve only."""
    rng = np.random.default_rng(777)
    R = C.family_corr("ema", n)
    rows = []
    for s in SIZINGS:
        K = C.field_kernel(R, s)
        A = C.sampler(K)
        meff = BM.li_ji_meff(K)
        null = np.concatenate([Z.max(1) for Z in C.field_draws(A, 1_000_000, rng)])
        crit = float(np.quantile(null, 0.95))
        EN, EM = BM.expected_max_iid(len(n)), BM.expected_max_iid(meff)
        # null size of the field-DSR rules
        size = {"dsr_N": [], "dsr_meff": []}
        for Z in C.field_draws(A, reps, rng):
            sd = Z.std(1, ddof=1); mx = Z.max(1)
            size["dsr_N"].append(C.Phibar(mx - sd * EN) <= 0.05)
            size["dsr_meff"].append(C.Phibar(mx - sd * EM) <= 0.05)
        rows.append(dict(sizing=s, nstar=0, delta=0.0, ours_exact=0.05,
                         bonferroni=float((null >= 3.5355).mean()),
                         sidak_meff=float((C.Phibar(null) <= 1 - 0.95 ** (1 / meff)).mean()),
                         dsr_N=float(np.mean(np.concatenate(size["dsr_N"]))),
                         dsr_meff=float(np.mean(np.concatenate(size["dsr_meff"]))), meff=meff))
        scale = 1.0 if s == "linear" else sqrt(2 / pi)
        for nstar in (20, 60, 150):
            for delta in (2.5, 3.0):
                mu = (scale * delta / np.cosh(np.log(n / nstar) / 2)).astype(np.float32)
                acc = {k: [] for k in ("ours_exact", "bonferroni", "sidak_meff", "dsr_N", "dsr_meff")}
                for Z in C.field_draws(A, reps, rng):
                    Z = Z + mu; mx = Z.max(1); sd = Z.std(1, ddof=1)
                    acc["ours_exact"].append(mx >= crit)
                    acc["bonferroni"].append(mx >= 3.5355)
                    acc["sidak_meff"].append(C.Phibar(mx) <= 1 - 0.95 ** (1 / meff))
                    acc["dsr_N"].append(C.Phibar(mx - sd * EN) <= 0.05)
                    acc["dsr_meff"].append(C.Phibar(mx - sd * EM) <= 0.05)
                rows.append(dict(sizing=s, nstar=nstar, delta=delta,
                                 **{k: float(np.mean(np.concatenate(v))) for k, v in acc.items()}, meff=meff))
    return rows


def write(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    t0 = time.time()
    NP = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    NPOW = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 14
    null_tables()
    size_cfg = [("gauss", False, None), ("garch", False, None), ("drift", False, None), ("drift", True, None),
                ("garch", True, None)]
    pow_cfg = []
    for nstar in (20, 60, 150):
        ph = (nstar - 1) / (nstar + 1)
        for delta in (2.5, 3.0):
            s2 = delta * sqrt(1 - ph ** 2) / (ph * sqrt(T))          # Var(mu) giving expected best dimmer t ~ delta
            pow_cfg.append(("trend", True, (ph, s2), nstar, delta))
    per = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    part = sys.argv[6] if len(sys.argv) > 6 else "all"
    jobs = []
    if part in ("all", "size"):
        for i, (k, d, tr) in enumerate(size_cfg):
            jobs += [(k, d, tr, per, (1, i, j)) for j in range(NP // per)]
    if part in ("all", "power"):
        for i, (k, d, tr, ns, de) in enumerate(pow_cfg):
            jobs += [(k, d, tr, per, (2, i, j)) for j in range(NPOW // per)]
    agg = {}
    with ProcessPoolExecutor(workers) as ex:
        for kind, detrend, trend, out in ex.map(run_paths, jobs):
            key = (kind, detrend, trend)
            a = agg.setdefault(key, {s: [] for s in SIZINGS})
            for s in SIZINGS:
                a[s] += out[s]
    size_rows, pow_rows = [], []
    # per-market p-values, kept for confidence intervals, paired power differences and size-adjusted power
    for (k, d, tr), res in agg.items():
        tag = k + ("+detrend" if d else "")
        if tr is not None:
            tag += f"_n{int(round((1 + tr[0]) / (1 - tr[0])))}_d{[c[4] for c in pow_cfg if c[2] == tr][0]}"
        for s in SIZINGS:
            np.savez_compressed(CACHE / f"E4_pvals_{tag}_{s}.npz", max_t=np.array([r["max_t"] for r in res[s]]),
                                **{t: np.array([r[t] for r in res[s]], np.float32) for t in TESTS})
    for (k, d, tr), res in agg.items():
        for row in summarise(res):
            label = dict(model=k + ("+detrend" if d else ""))
            if tr is None:
                size_rows.append({**label, **row})
            else:
                ns = int(round((1 + tr[0]) / (1 - tr[0])))
                de = [c[4] for c in pow_cfg if c[2] == tr][0]
                pow_rows.append({**label, "nstar": ns, "delta": de, **row})
    import json as _json
    if size_rows:
        write(size_rows, RES / "E4_size_market.csv"); (CACHE / "E4_size_rows.json").write_text(_json.dumps(size_rows))
    if pow_rows:
        write(pow_rows, RES / "E4_power_market.csv"); (CACHE / "E4_pow_rows.json").write_text(_json.dumps(pow_rows))
    if part in ("all", "power") and not (len(sys.argv) > 5 and sys.argv[5] == "nofield"):
        fp = field_power(); write(fp, RES / "E4_power_field.csv"); (CACHE / "E4_field_rows.json").write_text(_json.dumps(fp))
    ld = lambda f: _json.loads((CACHE / f).read_text()) if (CACHE / f).exists() else []
    size_rows, pow_rows, fp = ld("E4_size_rows.json"), ld("E4_pow_rows.json"), ld("E4_field_rows.json")
    with open(RES / "E4_summary.txt", "w") as fh:
        fh.write("E4a FALSE-ALARM RATE at nominal 5% (simulated null markets, T=2500, EMA 5-250)\n")
        for r in size_rows:
            fh.write(f"  {r['model']:15} {r['sizing']:6} " + "  ".join(f"{t} {r[t + '@0.05']:.3f}" for t in TESTS)
                     + f"  (M_eff {r['mean_meff']:.1f})\n")
        fh.write("\nE4b DETECTION RATE at nominal 5% (hidden AR(1) trend, detrended)\n")
        for r in sorted(pow_rows, key=lambda r: (r["sizing"], r["nstar"], r["delta"])):
            fh.write(f"  {r['sizing']:6} n*={r['nstar']:3d} delta={r['delta']} (mean max t {r['mean_max_t']:.2f}) " +
                     "  ".join(f"{t} {r[t + '@0.05']:.3f}" for t in TESTS) + "\n")
        fh.write("\nE4c FIELD MODEL (n*=0: null size; else power) at 5%\n")
        for r in fp:
            fh.write(f"  {r['sizing']:6} n*={r['nstar']:3d} delta={r['delta']}: ours {r['ours_exact']:.3f} "
                     f"bonf {r['bonferroni']:.3f} sidak_meff {r['sidak_meff']:.3f} dsr_N {r['dsr_N']:.3f} "
                     f"dsr_meff {r['dsr_meff']:.3f} (M_eff {r['meff']:.1f})\n")
    print(f"E4 done in {time.time()-t0:.0f}s")
