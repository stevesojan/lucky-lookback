"""Simulated markets and backtest t-stats for EMA rule sweeps."""
import numpy as np
from scipy.signal import lfilter
from .core import ema_beta, sizing_fn


def simulate_returns(kind, m, n, rng, mu=0.05, trend=None):
    """m paths of n daily returns with unit unconditional variance (before drift).
    kind: gauss | t4 | garch (GARCH(1,1), t5 innovations, a=.08 b=.90) | drift (gauss + mu) | trend (hidden AR(1))
    trend = (phi, s2mu): r_(t+1) = mu_t + eps_(t+1), mu_t = phi mu_(t-1) + eta_t, Var(mu) = s2mu, Var(eps) = 1.
    """
    if kind in ("gauss", "drift"):
        r = rng.standard_normal((m, n))
        return r + mu if kind == "drift" else r
    if kind == "t4":
        return rng.standard_t(4, (m, n)) / np.sqrt(2.0)
    if kind == "garch":
        a, b = 0.08, 0.90
        w = 1 - a - b
        z = rng.standard_t(5, (m, n)) / np.sqrt(5 / 3)
        r = np.empty((m, n)); h = np.ones(m)
        for t in range(n):
            r[:, t] = np.sqrt(h) * z[:, t]
            h = w + a * r[:, t] ** 2 + b * h
        return r
    if kind == "trend":
        phi_, s2 = trend
        eta = rng.standard_normal((m, n)) * np.sqrt(s2 * (1 - phi_ ** 2))
        mu_ = lfilter([1.0], [1.0, -phi_], eta, axis=1)
        mu_[:, :] += 0.0
        # start from stationarity: add phi^t * mu_0 with mu_0 ~ N(0, s2)
        mu0 = rng.standard_normal((m, 1)) * np.sqrt(s2)
        mu_ += mu0 * phi_ ** np.arange(1, n + 1)[None, :]
        eps = rng.standard_normal((m, n))
        r = np.empty((m, n))
        r[:, 0] = eps[:, 0]
        r[:, 1:] = mu_[:, :-1] + eps[:, 1:]
        return r
    raise ValueError(kind)


def prepare(r, burn, detrend):
    """Optionally remove the evaluation-window mean (drift) from all returns."""
    if detrend:
        r = r - r[:, burn + 1:].mean(1, keepdims=True)
    return r


def ema_signal(r, n):
    b = float(ema_beta(n))
    return lfilter([b], [1.0, -b], r, axis=1)


def tstat_sweep(r, lookbacks, burn, sizings=("linear", "sign"), keep_pnl=False, sig_sd=None):
    """t-stats of PnL = f(signal_t / sd) * r_(t+1) over the evaluation window r[:, burn+1:].
    r: (m, burn+1+T). Returns {sizing: (m, K)} and optionally PnL arrays {sizing: (m, T, K)}.
    sd for non-linear sizings: theoretical signal sd = sigma_r * b / sqrt(1-b^2), sigma_r from the window."""
    m, ntot = r.shape
    T = ntot - burn - 1
    nxt = r[:, burn + 1:]
    sig_r = nxt.std(1, keepdims=True)
    K = len(lookbacks)
    out = {s: np.empty((m, K)) for s in sizings}
    pnl = {s: np.empty((m, T, K), np.float32) for s in sizings} if keep_pnl else None
    fns = {s: sizing_fn(s)[0] for s in sizings}
    for k, n in enumerate(lookbacks):
        s_all = ema_signal(r, n)[:, burn:burn + T]
        b = float(ema_beta(n))
        sd = sig_r * b / np.sqrt(1 - b * b)
        for s in sizings:
            pos = s_all if s == "linear" else (np.sign(s_all) if s == "sign" else fns[s](s_all / sd))
            p = pos * nxt
            out[s][:, k] = p.mean(1) / p.std(1, ddof=1) * np.sqrt(T)
            if keep_pnl:
                pnl[s][:, :, k] = p / (sd if s == "linear" else 1.0)
    return (out, pnl) if keep_pnl else out


def positions(r_full, lookbacks, sizing, sd_window):
    """Positions for real data (2-D: time x K). sd_window: slice used to estimate the return sd."""
    sig_r = r_full[sd_window].std()
    P = np.empty((len(r_full), len(lookbacks)))
    for k, n in enumerate(lookbacks):
        s = ema_signal(r_full[None, :], n)[0]
        b = float(ema_beta(n))
        sd = sig_r * b / np.sqrt(1 - b * b)
        x = s / sd
        P[:, k] = x if sizing == "linear" else (np.sign(x) if sizing == "sign" else sizing_fn(sizing)[0](x))
    return P
