"""Download the price data used by e6_nse.py from Yahoo Finance into data/ (needs yfinance; run before e6_nse.py).

Indices: ^NSEI and ^BSESN, price indices, to 4 December 2026.
Stocks: the 200 symbols in nifty200_symbols.txt, 1 January 2014 to 9 October 2026, closes adjusted for splits
and dividends. Dates on which more than half of the stocks have zero volume are market holidays with stale prices; they
are removed. Yahoo revises its adjustment factors, so a fresh download can differ slightly from the one in the paper.
"""
from common import ROOT
import datetime as dt
from lee import data as D

INDICES = {"^NSEI": "data/nifty50/nsei_yahoo.json", "^BSESN": "data/sensex/bsesn_yahoo.json"}
INDEX_END = dt.datetime(2026, 12, 5, tzinfo=dt.timezone.utc)          # exclusive
STOCK_START, STOCK_END = "2014-01-01", "2026-10-10"                   # end exclusive
BATCH = 25


def download_stocks(symbols):
    """Long table (date, symbol, close, volume) with adjusted closes, and the list of symbols without data."""
    import pandas as pd
    import yfinance as yf
    frames, failed = [], []
    for i in range(0, len(symbols), BATCH):
        chunk = symbols[i:i + BATCH]
        raw = yf.download([f"{s}.NS" for s in chunk], start=STOCK_START, end=STOCK_END, auto_adjust=False,
                          group_by="ticker", threads=False, progress=False)
        for s in chunk:
            g = raw[f"{s}.NS"].dropna(how="all") if f"{s}.NS" in raw.columns.get_level_values(0) else pd.DataFrame()
            if g.empty:
                failed.append(s)
                continue
            frames.append(pd.DataFrame(dict(date=g.index.tz_localize(None), symbol=s, close=g["Adj Close"].to_numpy(),
                                            volume=g["Volume"].to_numpy())))
        print(f"  {min(i + BATCH, len(symbols))} of {len(symbols)} stocks")
    return pd.concat(frames, ignore_index=True), failed


if __name__ == "__main__":
    for sym, path in INDICES.items():
        D.fetch_yahoo(sym, ROOT / path, end=INDEX_END.timestamp())
        print(sym, "->", path)
    df, failed = download_stocks(D.nifty200_symbols())
    zero = (df["volume"] == 0).groupby(df["date"]).mean()
    holidays = zero[zero > 0.5].index
    df = df[~df["date"].isin(holidays)]
    D.NSE_PANEL.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(D.NSE_PANEL, index=False)
    print(f"{df['symbol'].nunique()} stocks, {len(df)} rows -> {D.NSE_PANEL}")
    print("holiday dates removed:", ", ".join(str(d.date()) for d in holidays))
    if failed:
        print("no data (renamed or delisted on Yahoo):", ", ".join(failed))
