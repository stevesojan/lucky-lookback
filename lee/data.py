"""Data loaders: index histories (Yahoo Finance chart API) and the NIFTY 200 stock panel (Yahoo Finance via yfinance).

experiments/download_data.py creates both. Prices are not part of the repository.
"""
import json
import os
import pathlib
import urllib.parse
import urllib.request
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
# long table with columns date, symbol, close (close adjusted for splits and dividends)
NSE_PANEL = pathlib.Path(os.environ.get("LUCKY_NSE_PANEL", ROOT / "data" / "nse" / "nse_daily.parquet"))


def fetch_yahoo(symbol, out_path, end=4102444800):
    """Save the daily history of one symbol up to `end` (Unix seconds, exclusive) as raw JSON."""
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/" + urllib.parse.quote(symbol) +
           f"?period1=0&period2={int(end)}&interval=1d")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=60).read()
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out_path).write_bytes(data)


def load_yahoo(path):
    """Returns (dates as numpy datetime64[D], close) with missing closes dropped."""
    d = json.loads(pathlib.Path(path).read_text())
    r = d["chart"]["result"][0]
    ts = np.array(r["timestamp"], dtype="int64")
    c = np.array([np.nan if x is None else x for x in r["indicators"]["quote"][0]["close"]], float)
    off = int(r["meta"].get("gmtoffset", 0))
    dates = ((ts + off) // 86400).astype("datetime64[D]")
    ok = np.isfinite(c) & (c > 0)
    dates, c = dates[ok], c[ok]
    _, idx = np.unique(dates, return_index=True)          # one close per day
    return dates[idx], c[idx]


def nifty200_symbols():
    """The 200 NIFTY 200 members of October 2026, sorted."""
    return (ROOT / "experiments" / "nifty200_symbols.txt").read_text().split()


def load_nse_panel():
    """NSE 200 current constituents: dict symbol -> (dates, adjusted close)."""
    import pandas as pd
    df = pd.read_parquet(NSE_PANEL, columns=["date", "symbol", "close"])
    df["date"] = pd.to_datetime(df["date"])
    out = {}
    for sym, g in df.sort_values("date").groupby("symbol"):
        g = g[np.isfinite(g["close"]) & (g["close"] > 0)]
        out[sym] = (g["date"].values.astype("datetime64[D]"), g["close"].values.astype(float))
    return out
