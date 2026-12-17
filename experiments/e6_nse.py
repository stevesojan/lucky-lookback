"""E6: NSE application. EMA lookbacks 5-250, dimmer (linear) and switch (sign) sizing.
Series: NIFTY 50 index (2007-2026), Sensex (1997-2026), and the 200 current NSE-200 constituents (2014-2026).
In-sample: from series start + 500-day burn-in to 31 Dec 2022; out-of-sample: 2023 onwards.
Drift: in-sample mean return removed before building signals and PnL (no look-ahead into the out-of-sample period).
Every correction from E4 is applied to the in-sample sweep; the selected lookback is then traded out-of-sample with
10 and 20 bps cost per unit of turnover.
Execution: the position set at the close of day t earns the close-to-close return of day t+1 (trading at the close);
the "lag1" variants execute one day later and earn the return of day t+2.
"Robust" is the heteroskedasticity-robust Gaussian-limit calibration (estimated correlation, 100,000 draws).
"plateau_p_cond" is P(widest run of t >= 2 at least as wide | best t >= 2) under the null field.
Investable Sharpe ratios ("gross", "net") use the original returns; "timing" uses demeaned returns.
"""
from common import ROOT, RES, CACHE, GRID
import sys, time, csv, json
import numpy as np
from math import pi, sqrt, log
from concurrent.futures import ProcessPoolExecutor
from lee import core as C
from lee import market as M
from lee import benchmarks as BM
from lee import data as D

BURN = 500
IS_END = np.datetime64("2022-12-31")
SIZINGS = ("linear", "sign")
n = np.array(GRID, float)
x = np.log(n)
LAM = log(250 / 5)
COSTS = (0.0010, 0.0020)
ROBUST_B = 100_000


def tables():
    t = {}
    for s in SIZINGS:
        t[s] = dict(max=np.load(CACHE / f"nullmax_ema_5_250_{s}.npy"),
                    avg=np.load(CACHE / f"null_avg_ema_5_250_{s}.npy"),
                    plat2=np.load(CACHE / f"null_plat2_ema_5_250_{s}.npy"),
                    mass=np.load(CACHE / f"null_mass_ema_5_250_{s}.npy"))
    return t


def ann_sharpe(p):
    return float(p.mean() / p.std(ddof=1) * sqrt(252)) if p.std() > 0 else 0.0


def analyse(args):
    name, dates, close, seed = args
    rng = np.random.default_rng(seed)
    rng_rob = np.random.default_rng([seed, 1])          # separate stream: bootstrap draws are unchanged
    tab = tables()
    C._walk_tables()
    r = np.diff(np.log(close)); d = dates[1:]
    i_end = int(np.searchsorted(d, IS_END, side="right")) - 1          # last in-sample return index
    if i_end - BURN < 750 or len(r) - i_end < 250:
        return None
    is_slice = slice(BURN + 1, i_end + 1)                                  # in-sample returns earned
    mu = r[is_slice].mean()
    rd = r - mu
    sd_r = rd[is_slice].std()
    gaps = np.diff(dates).astype(int)
    out = dict(series=name, start=str(d[0]), is_days=i_end - BURN, oos_days=len(r) - 1 - i_end,
               drift_ann=float(mu * 252), first_close=str(dates[0]), last_close=str(dates[-1]),
               n_closes=int(len(dates)), is_first_return=str(d[BURN + 1]), is_last_return=str(d[i_end]),
               max_gap_days=int(gaps.max()), gaps_over_5_days=int(np.sum(gaps > 5)))
    for s in SIZINGS:
        P = np.empty((len(r), len(n)))
        for k, nn in enumerate(n):
            sig = M.ema_signal(rd[None, :], nn)[0]
            b = float(C.ema_beta(nn)); sd = sd_r * b / sqrt(1 - b * b)
            P[:, k] = sig / sd if s == "linear" else np.sign(sig)
        Dis = P[BURN:i_end, :] * rd[BURN + 1:i_end + 1, None]             # pos_t * r_(t+1), in-sample
        counts = BM.stationary_bootstrap_counts(Dis.shape[0], 1000, 10.0, rng)
        fml = (lambda m: min(1.0, float(C.p_tube(m, 0.5 * LAM)))) if s == "linear" else \
              (lambda m: min(1.0, float(C.p_rough(m, 1 / pi, LAM))))
        res, t = BM.all_tests(Dis, fml, lambda m, s=s: C.exact_p(tab[s]["max"], m), tab[s]["avg"], x, counts=counts,
                              robust_B=ROBUST_B, robust_rng=rng_rob)
        res["ours_grid"] = res["ours_formula"] if s == "linear" else min(1.0, float(C.p_rough_grid(max(res["max_t"], .5), x, 1 / pi)))
        w = float(C.widest_plateau_ratio(t[None, :], n, 2.0)[0])
        res["plateau_width"] = w
        res["plateau_p"] = float(C.exact_p(tab[s]["plat2"], w)) if w > 0 else 1.0
        pl = tab[s]["plat2"]; n_hit = int(np.sum(pl > 0))           # widest run > 0 exactly when best t >= 2
        res["plateau_p_cond"] = float(np.sum(pl >= w) / n_hit) if w > 0 else 1.0
        res["mass_p"] = float(C.exact_p(tab[s]["mass"], float(C.cluster_mass(t[None, :].astype(np.float32), x, 1.5)[0])))
        k = res["argmax"]
        res["best_lookback"] = int(n[k])
        pos = P[:, k]
        turn = np.abs(np.diff(pos, prepend=0.0))
        for label, sl in (("is", slice(BURN, i_end)), ("oos", slice(i_end, len(r) - 1))):
            idx = np.arange(sl.start, sl.stop)
            gross = pos[idx] * r[idx + 1]
            timing = pos[idx] * rd[idx + 1]
            res[f"{label}_sharpe_gross"] = ann_sharpe(gross)
            res[f"{label}_t_timing"] = float(timing.mean() / timing.std(ddof=1) * sqrt(len(idx)))
            for c in COSTS:
                res[f"{label}_sharpe_net{int(c * 1e4)}"] = ann_sharpe(gross - c * turn[idx])
            idx1 = idx[idx + 2 < len(r)]                                 # one-day execution lag
            g1 = pos[idx1] * r[idx1 + 2]
            res[f"{label}_sharpe_gross_lag1"] = ann_sharpe(g1)
            for c in COSTS:
                res[f"{label}_sharpe_net{int(c * 1e4)}_lag1"] = ann_sharpe(g1 - c * turn[idx1])
        res["turnover_daily"] = float(turn[BURN:i_end].mean())
        res["tcurve"] = [round(float(v), 3) for v in t]
        out[s] = res
    return out


def bh(p, q=0.10, by=False):
    """Benjamini-Hochberg step-up; by=True gives the Benjamini-Yekutieli version (valid under any dependence)."""
    p = np.asarray(p); m = len(p); o = np.argsort(p)
    if by:
        q = q / np.sum(1.0 / np.arange(1, m + 1))
    thr = q * np.arange(1, m + 1) / m
    ok = p[o] <= thr
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    rej = np.zeros(m, bool); rej[o[:k]] = True
    return rej


if __name__ == "__main__":
    t0 = time.time()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    series = []
    for nm, path in (("NIFTY50", ROOT / "data/nifty50/nsei_yahoo.json"), ("SENSEX", ROOT / "data/sensex/bsesn_yahoo.json")):
        dts, cl = D.load_yahoo(path); series.append((nm, dts, cl))
    panel = D.load_nse_panel()
    for sym, (dts, cl) in sorted(panel.items()):
        series.append((sym, dts, cl))
    # one seed per series, tied to its place in the symbol list, so a missing download does not change the others
    order = ["NIFTY50", "SENSEX"] + D.nifty200_symbols()
    jobs = [(nm, dts, cl, 900 + order.index(nm)) for nm, dts, cl in series]
    results = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(analyse, jobs):
            if r is not None:
                results.append(r)
    (RES / "E6_nse_full.json").write_text(json.dumps(results))
    tests = ["naive", "bonferroni", "sidak_meff", "dsr_N", "dsr_meff", "rc", "spa", "ours_formula", "ours_grid",
             "ours_exact", "averaged", "robust", "plateau_p", "plateau_p_cond", "mass_p"]
    rows = []
    for r in results:
        for s in SIZINGS:
            q = r[s]
            rows.append(dict(series=r["series"], sizing=s, is_days=r["is_days"], oos_days=r["oos_days"],
                             drift_ann=r["drift_ann"], best_lookback=q["best_lookback"], max_t=q["max_t"],
                             plateau_width=q["plateau_width"], meff=q["meff"],
                             first_close=r["first_close"], last_close=r["last_close"], n_closes=r["n_closes"],
                             is_first_return=r["is_first_return"], is_last_return=r["is_last_return"],
                             max_gap_days=r["max_gap_days"], gaps_over_5_days=r["gaps_over_5_days"],
                             **{t: q[t] for t in tests},
                             **{k: q[k] for k in q if k.startswith(("is_", "oos_"))}, turnover=q["turnover_daily"]))
    with open(RES / "E6_nse.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(RES / "E6_summary.txt", "w") as fh:
        fh.write("E6 NSE application (EMA 5-250; in-sample to 2022, out-of-sample 2023+; drift removed)\n\nINDICES\n")
        for row in rows:
            if row["series"] in ("NIFTY50", "SENSEX"):
                fh.write(f"  {row['series']:8} {row['sizing']:6} IS days {row['is_days']} best n={row['best_lookback']} "
                         f"max t={row['max_t']:.2f} | " + " ".join(f"{t}={row[t]:.3f}" for t in tests) +
                         f" | IS Sharpe net10 {row['is_sharpe_net10']:.2f} OOS gross {row['oos_sharpe_gross']:.2f} "
                         f"net10 {row['oos_sharpe_net10']:.2f} net20 {row['oos_sharpe_net20']:.2f} OOS timing t "
                         f"{row['oos_t_timing']:.2f}\n")
        fh.write("\nSTOCKS (NSE-200 current members; survivorship caveat)\n")
        for s in SIZINGS:
            st = [row for row in rows if row["sizing"] == s and row["series"] not in ("NIFTY50", "SENSEX")]
            fh.write(f"  {s}: {len(st)} stocks, mean max t {np.mean([r['max_t'] for r in st]):.2f}\n")
            for t in tests:
                sig = np.array([r[t] <= 0.05 for r in st])
                bhr = bh([r[t] for r in st])
                oos_sig = np.mean([r["oos_sharpe_net10"] for r, g in zip(st, sig) if g]) if sig.any() else np.nan
                oos_non = np.mean([r["oos_sharpe_net10"] for r, g in zip(st, sig) if not g]) if (~sig).any() else np.nan
                byr = bh([r[t] for r in st], by=True)
                fh.write(f"    {t:14} share p<=5%: {sig.mean():.3f}  BH-10%: {bhr.sum():3d}  BY-10%: {byr.sum():3d}  "
                         f"OOS net10 Sharpe | significant {oos_sig:+.3f}  | not {oos_non:+.3f}\n")
            mt = np.array([r["max_t"] for r in st]); oo = np.array([r["oos_sharpe_net10"] for r in st])
            rk = lambda v: np.argsort(np.argsort(v))
            fh.write(f"    Spearman(IS max t, OOS net10 Sharpe) = {np.corrcoef(rk(mt), rk(oo))[0, 1]:+.3f}\n")
            for lab in ("oos_sharpe_gross", "oos_sharpe_net10", "oos_sharpe_net20", "oos_sharpe_gross_lag1",
                        "oos_sharpe_net10_lag1", "oos_sharpe_net20_lag1", "oos_t_timing"):
                v = np.array([r[lab] for r in st]); g = np.array([r["ours_exact"] <= 0.05 for r in st])
                fh.write(f"    {lab:22} mean all {v.mean():+.3f} | flagged (ours_exact) {v[g].mean():+.3f}"
                         f" | rest {v[~g].mean():+.3f} | share > 0: {np.mean(v > 0):.3f}\n")
            ps = np.array([r["ours_exact"] for r in st])
            fh.write("    ours_exact p-value histogram (10 bins): " +
                     " ".join(str(int(c)) for c in np.histogram(ps, bins=10, range=(0, 1))[0]) + "\n")
        # both sizings as one family of 2 x 162 tests
        st2 = [row for row in rows if row["series"] not in ("NIFTY50", "SENSEX")]
        fh.write("\nJOINT FAMILY (dimmer and switch together, 2 x 162 tests)\n")
        for t in ("naive", "ours_exact", "robust", "averaged"):
            ps2 = [r[t] for r in st2]
            fh.write(f"    {t:14} BH-10%: {bh(ps2).sum():3d}  BY-10%: {bh(ps2, by=True).sum():3d}\n")
    man = ["series", "first_close", "last_close", "n_closes", "is_first_return", "is_last_return", "is_days",
           "oos_days", "max_gap_days", "gaps_over_5_days"]
    with open(RES / "E6_manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=man); w.writeheader()
        for row in rows:
            if row["sizing"] == "linear":
                w.writerow({k: row[k] for k in man})
    print(f"E6 done in {time.time()-t0:.0f}s, {len(results)} series")
