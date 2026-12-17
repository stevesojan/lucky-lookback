"""E4 analysis: uncertainty for the benchmark tables, from the per-market p-values saved by e4_benchmarks.py.
(a) false-alarm rates with Wilson 95% intervals;
(b) power with paired differences (proposed minus each method) and 95% intervals from the same simulated markets;
(c) size-adjusted power: each method's p-value cut-off is set so that its empirical false-alarm rate in the matching
    null markets (Gaussian noise, demeaned: the "drift+detrend" rows) is at most 5%; paired differences again.
"""
from common import RES, CACHE
import csv, glob, re
import numpy as np
from lee import core as C

TESTS = ["naive", "bonferroni", "sidak_meff", "dsr_N", "dsr_meff", "rc", "spa", "ours_formula", "ours_grid",
         "ours_exact", "averaged", "robust"]
SIZE_TAGS = ["gauss", "garch", "drift+detrend", "garch+detrend", "drift"]
REF = "ours_exact"
A = 0.05


def load(tag, s):
    z = np.load(CACHE / f"E4_pvals_{tag}_{s}.npz")
    return {t: z[t].astype(np.float64) for t in TESTS}


def paired(a, b):
    """mean(a - b) and its 95% half-width, for 0/1 arrays from the same markets."""
    d = a.astype(float) - b.astype(float)
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def cutoff(p0, a=A):
    """Largest attainable p-value cut-off with empirical null rejection rate <= a."""
    u = np.unique(p0)
    rate = np.searchsorted(np.sort(p0), u, side="right") / len(p0)
    ok = u[rate <= a]
    return float(ok.max()) if len(ok) else -1.0


if __name__ == "__main__":
    out = []
    size_rows, pow_rows = [], []
    out.append("E4 ANALYSIS (per-market p-values; 95% intervals)\n\n(a) FALSE-ALARM RATE at 5%, Wilson 95% interval")
    for tag in SIZE_TAGS:
        for s in ("linear", "sign"):
            P = load(tag, s); n = len(P[REF])
            row = dict(model=tag, sizing=s, markets=n)
            parts = []
            for t in TESTS:
                k = int(np.sum(P[t] <= A)); lo, hi = C.wilson(k, n)
                row[t] = k / n; row[t + "_lo"] = lo; row[t + "_hi"] = hi
                parts.append(f"{t} {k/n:.4f} [{lo:.4f},{hi:.4f}]")
            size_rows.append(row)
            out.append(f"  {tag:14} {s:6} n={n}: " + "  ".join(parts))
    null = {s: load("drift+detrend", s) for s in ("linear", "sign")}
    cut = {s: {t: cutoff(null[s][t]) for t in TESTS} for s in null}
    out.append("\nsize-adjusted cut-offs (Gaussian demeaned null): " +
               "; ".join(f"{s}: " + ", ".join(f"{t} {cut[s][t]:.4f}" for t in TESTS) for s in cut))
    out.append("\n(b) POWER at nominal 5% and (c) SIZE-ADJUSTED POWER; paired differences = proposed minus method")
    files = sorted(glob.glob(str(CACHE / "E4_pvals_trend+detrend_n*_d*_*.npz")))
    keys = sorted({re.search(r"_n(\d+)_d([\d.]+)_(linear|sign)\.npz$", f).groups() for f in files},
                  key=lambda k: (k[2], int(k[0]), float(k[1])))
    for ns, de, s in keys:
        P = load(f"trend+detrend_n{ns}_d{de}", s); n = len(P[REF])
        rej = {t: P[t] <= A for t in TESTS}
        adj = {t: P[t] <= cut[s][t] for t in TESTS}
        row = dict(sizing=s, nstar=int(ns), delta=float(de), markets=n)
        lines = [f"  {s:6} n*={ns:>3} delta={de} n={n}"]
        for t in TESTS:
            d, h = paired(rej[REF], rej[t]); da, ha = paired(adj[REF], adj[t])
            row.update({t: rej[t].mean(), t + "_diff": d, t + "_diff_hw": h,
                        t + "_adj": adj[t].mean(), t + "_adj_diff": da, t + "_adj_diff_hw": ha})
            lines.append(f"      {t:12} power {rej[t].mean():.3f}  diff {d:+.3f}+-{h:.3f}   "
                         f"size-adj power {adj[t].mean():.3f}  diff {da:+.3f}+-{ha:.3f}")
        pow_rows.append(row)
        out += lines
    for name, rows in (("E4_size_ci", size_rows), ("E4_power_paired", pow_rows)):
        with open(RES / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (RES / "E4_analysis.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
