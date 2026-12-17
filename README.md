# How lucky is the best lookback?

Code, results and LaTeX source for the paper

> Steve Sojan, *How Lucky Is the Best Lookback? Closed-Form Look-Elsewhere Corrections for Trading-Rule Parameter
> Sweeps*, December 2026 (submitted to QRD 2027).

Backtest a trend rule (for example, price minus its moving average) over many lookbacks and report the best one. The best
t-statistic looks good even if no lookback has any skill. This repository computes how much of it is luck.

## What is here

- **A closed-form bound** for smooth position sizing: `P(best t >= u) <= Phibar(u) + L exp(-u^2/2) / (2 pi)`.
  The sweep length `L` grows with the log of the lookback range. For linear sizing of an EMA rule,
  `L = 0.5 ln(n_max / n_min)`.
- **A field simulation** for any grid and any sizing: p-values from the Gaussian limit of the t-statistics, built from
  its closed-form kernel. It takes seconds and resamples no returns.
- **A robust variant** for volatility clustering, which estimates the correlations from the profits of the sweep.
- **Corrected bars** for common sweeps, plateau tests, and comparisons with Bonferroni, Sidak, the Deflated Sharpe Ratio,
  White's Reality Check and Hansen's SPA.

For EMA lookbacks 5 to 250, the corrected 5% bar for the best t-statistic is 2.11 with linear sizing. The naive bar is
1.64 and the Bonferroni bar is 3.54.

All p-values are asymptotic in the sample length, for a set of lookbacks fixed in advance. Remove the in-sample mean
return first: with drift left in, every method here raises too many false alarms.

## Quick start

Python 3.13; run from the repository root.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt            # Windows: .venv\Scripts\pip
.venv/bin/python tests/test_reproduce.py             # about 1 minute
```

Correct the best lookback of a sweep on your own daily returns:

```python
import numpy as np
from math import log
from lee import core, market, benchmarks

burn, lookbacks = 750, np.arange(5, 251)
r = np.random.default_rng(0).standard_normal((1, burn + 1 + 2500))   # your returns, shape (1, days)
r = market.prepare(r, burn, detrend=True)                            # remove the in-sample mean
t, pnl = market.tstat_sweep(r, lookbacks, burn, ("linear", "sign"), keep_pnl=True)

best = t["linear"][0].max()
p_bound = core.p_tube(best, 0.5 * log(250 / 5))                      # closed form (linear sizing)

K = core.field_kernel(core.family_corr("ema", lookbacks.astype(float)), "linear")     # or "sign"
null_max = core.sim_max(K, 1_000_000, np.random.default_rng(1))
p_field = (null_max >= best).mean()                                  # field simulation

p_robust = benchmarks.robust_p(pnl["linear"][0], best, 100_000, np.random.default_rng(2))
print(lookbacks[t["linear"][0].argmax()], best, p_bound, p_field, p_robust)
```

## Layout

| Path | Content |
|---|---|
| `lee/core.py` | kernels (EMA, SMA, LMA, momentum, MACD), sizing maps, closed forms, field sampler, plateau statistics |
| `lee/market.py` | simulated markets (Gaussian, t4, GARCH, drift, hidden AR(1) trend) and t-statistic sweeps |
| `lee/benchmarks.py` | robust variant, Bonferroni, Sidak with effective tests, Deflated Sharpe Ratio, Reality Check, SPA |
| `lee/data.py` | data loaders |
| `experiments/` | one script per experiment (`e1` to `e8`), `e4_analysis.py`, `download_data.py`, `figures.py` |
| `results/` | every number in the paper (CSV, JSON, TXT) and `figures/` |
| `verification/` | numerical checks of the theorems; `validator/` is a second set, written separately from `lee/` |
| `tests/` | regression checks |
| `paper/` | LaTeX source |

## Rebuilding the tables and figures

Run from `experiments/`, in this order, because later scripts use null tables saved by earlier ones:

```
python download_data.py                              # prices for e6 (Yahoo Finance)
python e1_null_accuracy.py
python e2_market_sim.py
python e3_families.py
python e4_benchmarks.py                              # 14 worker processes; the third argument changes this
python e4_analysis.py
python e5_plateaus.py
python e6_nse.py
python e7_macd.py
python e8_critical_values.py
python figures.py
```

Seeds are fixed. The full set takes about four hours on a 16-thread laptop, most of it in `e2` and `e4`. Appendix C of the
paper maps each script to its section and run time. In `verification/validator/`, run `v04` before `v05` and `v08`; it
builds the kernels they use.

## Data

All prices come from Yahoo Finance and are not redistributed here. `experiments/download_data.py` downloads them again.

- **Indices:** `^NSEI` (NIFTY 50) and `^BSESN` (Sensex), price indices without dividends, to 4 December 2026.
- **Stocks:** the NIFTY 200 members of October 2026 (`experiments/nifty200_symbols.txt`), 2014 to 9 October 2026, adjusted
  for splits and dividends. The paper uses the 162 with at least 750 in-sample days. Membership is current, so the stock
  results carry survivorship bias.

`results/E6_manifest.csv` lists every series with its dates and number of closes. Yahoo revises its adjustment factors, so
a fresh download can differ slightly.

## Citation

See `CITATION.cff`, or use GitHub's "Cite this repository" button.

## Licence

The code and numerical results are under the MIT License (`LICENSE`). The text of the paper (`paper/`) and its figures
(`results/figures/`) are not: copyright Steve Sojan, all rights reserved.

This is research code, not investment advice.
