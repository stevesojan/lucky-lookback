"""E5: plateaus (connected runs of lookbacks with t >= u) under the null and under a hidden AR(1) trend.
Field model, EMA 5-250 integer grid. Local alternative: mean t-curve = delta * sech(ln(n/n*)/2) for linear sizing,
sqrt(2/pi) * delta * sech(...) for sign sizing, R_f-weighted analogue for tanh4 (computed exactly via Hermite map).
Outputs: lucky vs real plateau widths, and power of max / cluster mass / smoothed max / averaged statistic at exact 5%.
Also saves null tables (sorted) for the averaged statistic, cluster mass and widest plateau (used by E4/E6).
"""
from common import RES, CACHE
import sys, time, csv
import numpy as np
from math import pi, sqrt, log
from lee import core as C

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
ALT = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
rng = np.random.default_rng(55)
n = np.arange(5, 251).astype(float)
x = np.log(n)
R = C.family_corr("ema", n)
U0 = 1.5


def alt_mean(sizing, delta, nstar):
    s = 1 / np.cosh(np.log(n / nstar) / 2)
    if sizing == "linear":
        return delta * s
    if sizing == "sign":
        return sqrt(2 / pi) * delta * s
    # general odd f: E[f(X) Y]/sd(f) with corr(X,Y)=rho -> rho * E[X f(X)] / sqrt(E f^2)
    f, _ = C.sizing_fn(sizing)
    z = np.linspace(-10, 10, 200_001); pz = np.exp(-z * z / 2) / sqrt(2 * pi)
    e_xf = np.trapezoid(z * f(z) * pz, z); e_f2 = np.trapezoid(f(z) ** 2 * pz, z)
    return delta * s * e_xf / sqrt(e_f2)


def smooth_operator(K):
    W = (1 / np.cosh((x[:, None] - x[None, :]) / 2)) * np.gradient(x)[None, :]
    W /= W.sum(1, keepdims=True)
    Cs = W @ K @ W.T
    sd = np.sqrt(np.diag(Cs))
    return W, sd, Cs / np.outer(sd, sd)


def stats(Z, Wsm=None, sdsm=None):
    out = {"max": Z.max(1), "mass": C.cluster_mass(Z, x, U0), "avg": C.averaged_stat(Z, x),
           "plat2": C.widest_plateau_ratio(Z, n, 2.0)}
    if Wsm is not None:
        out["smooth"] = ((Z @ Wsm.T) / sdsm).max(1)
    return out


if __name__ == "__main__":
    t0 = time.time()
    rows_null, rows_alt, rows_pow = [], [], []
    for sz in ("linear", "sign", "tanh4"):
        K = C.field_kernel(R, sz)
        A = C.sampler(K)
        Wsm, sdsm, _ = smooth_operator(K)
        acc = {k: [] for k in ("max", "mass", "avg", "plat2", "smooth")}
        for Z in C.field_draws(A, REPS, rng, 50_000):
            for k, v in stats(Z, Wsm, sdsm).items():
                acc[k].append(v)
        null = {k: np.concatenate(v) for k, v in acc.items()}
        for k in ("mass", "avg", "plat2", "smooth"):
            np.save(CACHE / f"null_{k}_ema_5_250_{sz}.npy", np.sort(null[k]).astype(np.float32))
        crit = {k: float(np.quantile(null[k], 0.95)) for k in ("max", "mass", "avg", "smooth")}
        hit = null["max"] >= 2
        for r in (1.5, 2, 3, 5):
            rows_null.append(dict(sizing=sz, ratio=r, p_uncond=float((null["plat2"] >= r).mean()),
                                  p_given_hit=float((null["plat2"][hit] >= r).mean()),
                                  median_width_given_hit=float(np.median(null["plat2"][hit]))))
        # real plateaus and power
        for nstar in (20, 60, 150):
            for delta in (2.5, 3.0, 3.5):
                mu = alt_mean(sz, delta, nstar).astype(np.float32)
                accA = {k: [] for k in acc}
                for Z in C.field_draws(A, ALT, rng, 50_000):
                    for k, v in stats(Z + mu, Wsm, sdsm).items():
                        accA[k].append(v)
                alt = {k: np.concatenate(v) for k, v in accA.items()}
                h = alt["max"] >= 2
                rows_alt.append(dict(sizing=sz, nstar=nstar, delta=delta,
                                     median_width_given_hit=float(np.median(alt["plat2"][h])),
                                     p_width_ge3_given_hit=float((alt["plat2"][h] >= 3).mean())))
                rows_pow.append(dict(sizing=sz, nstar=nstar, delta=delta,
                                     **{f"power_{k}": float((alt[k] >= crit[k]).mean()) for k in crit},
                                     power_bonferroni=float((alt["max"] >= 3.5355).mean())))
        print(sz, f"{time.time()-t0:.0f}s", flush=True)
    for name, rows in (("E5_null_plateaus", rows_null), ("E5_real_plateaus", rows_alt), ("E5_power", rows_pow)):
        with open(RES / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(RES / "E5_summary.txt", "w") as fh:
        fh.write(f"E5 plateaus, EMA 5-250, {REPS:,} null / {ALT:,} alternative draws. Plateau = run with t >= 2;"
                 " width = n_end/n_start\n\nLUCK (null)\n")
        for r in rows_null:
            fh.write(f"  {r['sizing']:6} width>={r['ratio']}: P={r['p_uncond']:.4f}  P(.|max>=2)={r['p_given_hit']:.3f}"
                     f"  median width|hit={r['median_width_given_hit']:.2f}\n")
        fh.write("\nREAL TREND (local alternative), plateau containing hits\n")
        for r in rows_alt:
            fh.write(f"  {r['sizing']:6} n*={r['nstar']:3d} delta={r['delta']}: median width|hit="
                     f"{r['median_width_given_hit']:.2f}  P(width>=3|hit)={r['p_width_ge3_given_hit']:.3f}\n")
        fh.write("\nPOWER at exact 5% (max = corrected best-lookback test)\n")
        for r in rows_pow:
            fh.write(f"  {r['sizing']:6} n*={r['nstar']:3d} delta={r['delta']}: " + "  ".join(
                f"{k[6:]} {v:.3f}" for k, v in r.items() if k.startswith("power_")) + "\n")
    print(f"E5 done in {time.time()-t0:.0f}s")
