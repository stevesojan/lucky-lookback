"""Paper figures from results/*.csv / *.json (run after E1-E6)."""
from common import RES, ROOT
import csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lee import core as C

FIG = ROOT / "results" / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
COL = {"linear": "#1f5a96", "sign": "#c0504d", "tanh4": "#5b9b4a"}
NAME = {"linear": "dimmer (linear)", "sign": "switch (sign)", "tanh4": "tanh(4z)"}
TITLE = {"linear": "Dimmer (linear sizing)", "sign": "Switch (sign sizing)"}


def rows(name):
    with open(RES / name) as fh:
        return list(csv.DictReader(fh))


def fig_sample_paths():
    rng = np.random.default_rng(3)
    n = np.arange(5, 251).astype(float)
    R = C.family_corr("ema", n)
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
    for a, sz, title in ((ax[0], "linear", "Dimmer (linear sizing)"), (ax[1], "sign", "Switch (sign sizing)")):
        A = C.sampler(C.field_kernel(R, sz))
        Z = next(C.field_draws(A, 3, rng))
        for z in Z:
            a.plot(n, z, lw=0.9)
        a.set_xscale("log"); a.set_title(title); a.set_xlabel("EMA lookback (days, log scale)")
        a.axhline(0, color="grey", lw=0.5)
    ax[0].set_ylabel("t-stat under no predictability")
    fig.tight_layout(); fig.savefig(FIG / "fig1_sample_paths.pdf"); plt.close(fig)


def fig_grid_density():
    rs = [r for r in rows("E1_grid_density.csv") if r["grid"] == "log" and float(r["u"]) == 2.0]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for sz in ("linear", "tanh4", "sign"):
        pts = [(int(r["npts"]), float(r["sim"])) for r in rs if r["sizing"] == sz]
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=COL[sz], ms=3, label=NAME[sz])
        f = float([r for r in rs if r["sizing"] == sz][0]["formula"])
        ax.axhline(f, color=COL[sz], ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("lookbacks tested in 5-250 (log-spaced)")
    ax.set_ylabel("P(lucky best t $\\geq$ 2)"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig2_grid_density.pdf"); plt.close(fig)


def fig_plateaus(alt_reps=100_000, delta=2.5, nstar=20.0):
    """Survival curve of the widest run of t >= 2 (width n_end/n_start), given best t >= 2:
    luck (cached 1M null draws, E5) vs a hidden AR(1) trend (local alternative, Theorem 'shape of a real trend')."""
    from math import sqrt, pi
    rng = np.random.default_rng(303)
    n = np.arange(5, 251).astype(float)
    R = C.family_corr("ema", n)
    widths = np.geomspace(1.0, 50.0, 60)
    fig, ax = plt.subplots(figsize=(3.8, 2.7))
    for sz, lab in (("linear", "dimmer"), ("sign", "switch")):
        null = np.load(RES / f"cache/null_plat2_ema_5_250_{sz}.npy")
        hit = null[null > 0]
        ax.plot(widths, [(hit >= w).mean() for w in widths], "-", color=COL[sz], label=f"{lab}: luck")
        drift = delta * (1 / np.cosh(np.log(n / nstar) / 2)) * (1.0 if sz == "linear" else sqrt(2 / pi))
        A = C.sampler(C.field_kernel(R, sz))
        Z = next(C.field_draws(A, alt_reps, rng, alt_reps)) + drift[None, :].astype(np.float32)
        w_alt = C.widest_plateau_ratio(Z, n, 2.0)
        w_alt = w_alt[w_alt > 0]
        ax.plot(widths, [(w_alt >= w).mean() for w in widths], "--", color=COL[sz], label=f"{lab}: real trend")
    ax.axvline(3, color="grey", lw=0.5, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("plateau width (n_end / n_start)")
    ax.set_xticks([1, 2, 3, 5, 10, 20, 50]); ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "50"])
    ax.set_ylabel("P(widest plateau $\\geq$ width)")
    ax.legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(FIG / "fig3_plateaus.pdf"); plt.close(fig)


def fig_power():
    pw = rows("E5_power.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    for a, sz in zip(ax, ("linear", "sign")):
        sub = [r for r in pw if r["sizing"] == sz and int(r["nstar"]) == 20]
        d = [float(r["delta"]) for r in sub]
        for key, lab, st in (("power_max", "corrected max", "o-"), ("power_avg", "averaged", "s--"),
                             ("power_smooth", "smoothed max", "^:"), ("power_bonferroni", "Bonferroni", "x-")):
            a.plot(d, [float(r[key]) for r in sub], st, ms=3, label=lab)
        a.set_title(f"{TITLE[sz]}, n* = 20"); a.set_xlabel("trend strength $\\delta$")
    ax[0].set_ylabel("detection rate at 5% false alarms"); ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig4_power.pdf"); plt.close(fig)


def fig_nse():
    res = json.loads((RES / "E6_nse_full.json").read_text())
    n = np.arange(5, 251)
    idx = [r for r in res if r["series"] in ("NIFTY50", "SENSEX")]
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.0), sharey=True)
    crit = {"linear": float(np.quantile(np.load(RES / "cache/nullmax_ema_5_250_linear.npy"), 0.95)),
            "sign": float(np.quantile(np.load(RES / "cache/nullmax_ema_5_250_sign.npy"), 0.95))}
    for a, sz in zip(ax, ("linear", "sign")):
        for r in idx:
            a.plot(n, r[sz]["tcurve"], lw=1, label=r["series"])
        a.axhline(1.645, color="grey", ls=":", lw=0.8, label="naive 5%")
        a.axhline(crit[sz], color="black", ls="--", lw=0.8, label="corrected 5%")
        a.axhline(3.5355, color="grey", ls="-.", lw=0.8, label="Bonferroni 5%")
        a.set_xscale("log"); a.set_title(f"{TITLE[sz]}, in-sample to 2022"); a.set_xlabel("EMA lookback (days)")
    ax[0].set_ylabel("t-stat")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(FIG / "fig5_nse_indices.pdf"); plt.close(fig)
    st = [r for r in res if r["series"] not in ("NIFTY50", "SENSEX")]
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for sz in ("linear", "sign"):
        ax.hist([r[sz]["ours_exact"] for r in st], bins=20, range=(0, 1), histtype="step", color=COL[sz], label=NAME[sz])
    ax.set_xlabel("corrected p-value (best lookback)"); ax.set_ylabel("stocks"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fig6_nse_pvalues.pdf"); plt.close(fig)



def fig_finite_sample():
    rs = rows("E2_market.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.0), sharey=False)
    field = {"linear": 0.0642, "sign": 0.1487}
    ticks = [1250, 2500, 5000, 10000]
    for a, sz in zip(ax, ("linear", "sign")):
        for model, st, lab in (("gauss", "o-", "Gaussian"), ("garch", "s-", "GARCH-t5"),
                                ("gauss_detrend", "^--", "Gaussian, demeaned"), ("garch_detrend", "v--", "GARCH, demeaned")):
            sub = sorted([r for r in rs if r["model"] == model and r["sizing"] == sz], key=lambda r: int(r["T"]))
            a.plot([int(r["T"]) for r in sub], [float(r["p2.0"]) for r in sub], st, ms=3, label=lab)
        a.axhline(field[sz], color="black", lw=0.8, ls=":", label="theory (large T)")
        a.set_xscale("log"); a.set_xlabel("sample length T (days)"); a.set_title(TITLE[sz])
        a.set_xticks(ticks); a.set_xticklabels([f"{t:,}" for t in ticks]); a.minorticks_off()
    ax[0].set_ylabel("P(lucky best t $\\geq$ 2)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(FIG / "fig7_finite_sample.pdf"); plt.close(fig)



if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["paths", "grid", "plateaus", "power", "nse", "finite"]
    for w in which:
        {"paths": fig_sample_paths, "grid": fig_grid_density, "plateaus": fig_plateaus, "power": fig_power,
         "nse": fig_nse, "finite": fig_finite_sample}[w]()
        print("figure", w)
