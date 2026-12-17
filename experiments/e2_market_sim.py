"""E2: validity on simulated markets at realistic sample sizes (EMA 5-250, dimmer + switch).
Return models: gauss, t4, garch(1,1)-t5, drift (daily Sharpe 0.05, raw), gauss+detrend, garch+detrend.
T in {1250, 2500, 5000, 10000} evaluation days after a 750-day burn-in; 20k paths per config.
Detrending removes the evaluation-window mean return before building signals and PnL (invariant to the drift).
"""
from common import ROOT, RES, CACHE, GRID
import sys, time, csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from lee import core as C
from lee import market as M

BURN = 750
KINDS = {"gauss": ("gauss", False), "t4": ("t4", False), "garch": ("garch", False), "drift_raw": ("drift", False),
         "gauss_detrend": ("gauss", True), "garch_detrend": ("garch", True)}
TS = [1250, 2500, 5000, 10000]
PATHS = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
US = (2.0, 2.5, 3.0)
FIELD = {"linear": {2.0: 0.06418, 2.5: 0.01993, 3.0: 0.00484}, "sign": {2.0: 0.14872, 2.5: 0.05353, 3.0: 0.01470}}


def task(args):
    name, T, seed = args
    kind, detrend = KINDS[name]
    rng = np.random.default_rng(seed)
    chunk = 1000 if T <= 2500 else 400
    n = np.array(GRID)
    mx = {s: [] for s in ("linear", "sign")}; plat = {s: [] for s in mx}; t250 = {s: [] for s in mx}
    t5 = {s: [] for s in mx}; arg = {s: [] for s in mx}
    t0 = time.time()
    for c in range(0, PATHS, chunk):
        m = min(chunk, PATHS - c)
        r = M.prepare(M.simulate_returns(kind, m, BURN + 1 + T, rng), BURN, detrend)
        ts = M.tstat_sweep(r, GRID, BURN)
        for s in mx:
            mx[s].append(ts[s].max(1)); arg[s].append(ts[s].argmax(1))
            plat[s].append(C.widest_plateau_ratio(ts[s], n, 2.0))
            t250[s].append(ts[s][:, -1]); t5[s].append(ts[s][:, 0])
    out = []
    for s in mx:
        a = np.concatenate(mx[s]); pl = np.concatenate(plat[s])
        np.save(CACHE / f"E2_max_{name}_T{T}_{s}.npy", a.astype(np.float32))
        row = dict(model=name, T=T, sizing=s, paths=len(a), q95=float(np.quantile(a, 0.95)),
                   mean_t250=float(np.concatenate(t250[s]).mean()), mean_t5=float(np.concatenate(t5[s]).mean()),
                   plateau_ge2x_given_hit=float((pl[a >= 2] >= 2).mean()) if (a >= 2).any() else np.nan,
                   plateau_ge3x_given_hit=float((pl[a >= 2] >= 3).mean()) if (a >= 2).any() else np.nan,
                   secs=round(time.time() - t0))
        for u in US:
            k = int((a >= u).sum()); ci = C.wilson(k, len(a))
            row[f"p{u}"] = k / len(a); row[f"p{u}_lo"] = ci[0]; row[f"p{u}_hi"] = ci[1]
            row[f"field{u}"] = FIELD[s][u]
        out.append(row)
    return out, f"{name} T={T} {time.time()-t0:.0f}s"


if __name__ == "__main__":
    t0 = time.time()
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    jobs = [(k, T, 100 + 10 * i + j) for i, k in enumerate(KINDS) for j, T in enumerate(TS)]
    jobs.sort(key=lambda j: -j[1])                         # longest first
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for r, msg in ex.map(task, jobs):
            rows += r; print(msg, flush=True)
    rows.sort(key=lambda r: (r["model"], r["T"], r["sizing"]))
    with open(RES / "E2_market.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(RES / "E2_summary.txt", "w") as fh:
        fh.write(f"E2 simulated markets, EMA 5-250, {PATHS:,} paths/config; P(max t >= u) [95% CI] vs field limit\n")
        for r in rows:
            fh.write(f"{r['model']:14} T={r['T']:5d} {r['sizing']:6} " + "  ".join(
                f"u={u}: {r[f'p{u}']:.4f} [{r[f'p{u}_lo']:.4f},{r[f'p{u}_hi']:.4f}] (field {r[f'field{u}']:.4f})"
                for u in US) + f"  q95={r['q95']:.3f} mean_t(250)={r['mean_t250']:+.3f}"
                f" plateau>=3x|hit={r['plateau_ge3x_given_hit']:.3f}\n")
    print(f"E2 done in {time.time()-t0:.0f}s")
