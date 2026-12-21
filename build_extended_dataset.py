"""Build the extended weekly dataset (about 2000-2025) from Yahoo Finance and FRED.

Run from the repository folder:  python build_extended_dataset.py
Reuses data/raw/extended_daily_snapshot.csv if present; delete it to download again.

Before each ETF existed, its daily returns come from a proxy:
  TLT (from 2002-07) <- VUSTX, Vanguard Long-Term Treasury fund
  GLD (from 2004-11) <- GC=F, COMEX gold futures
FRED series are lagged by one trading day because they are published after the close.
"""
import json
from io import StringIO
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

RAW = Path("data/raw/extended_daily_snapshot.csv")
OUT = Path("data/processed/weekly_asset_classes_extended.csv")
YAHOO = ["SPY", "TLT", "GLD", "VUSTX", "GC=F", "^VIX"]
FRED = ["DGS10", "T10Y2Y", "BAA10Y"]
ASSETS = ["SPY", "TLT", "GLD"]


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
        return r.read().decode()


def yahoo(symbol):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}"
           "?period1=0&period2=1767312000&interval=1d")  # through 2026-01-01
    result = json.loads(fetch(url))["chart"]["result"][0]
    days = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    series = pd.Series(result["indicators"]["adjclose"][0]["adjclose"],
                       index=days.tz_localize(None).normalize(), dtype=float, name=symbol)
    return series.dropna().groupby(level=0).last()


def fred(series_id):
    text = fetch(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}")
    frame = pd.read_csv(StringIO(text), index_col=0, parse_dates=True)
    return pd.to_numeric(frame.iloc[:, 0], errors="coerce").dropna().rename(series_id)


def load_daily():
    if not RAW.exists():
        daily = pd.concat([yahoo(s) for s in YAHOO] + [fred(s) for s in FRED], axis=1, sort=True)
        daily = daily.sort_index().loc["2000-01-01":"2025-12-31"]
        daily[daily["SPY"].notna()].rename_axis("Date").to_csv(RAW)
    return pd.read_csv(RAW, index_col="Date", parse_dates=True)


def build(daily):
    filled = daily.ffill(limit=5)
    returns = filled.pct_change(fill_method=None)
    spliced = pd.DataFrame({
        "SPY": returns["SPY"],
        "TLT": returns["TLT"].fillna(returns["VUSTX"]),
        "GLD": returns["GLD"].fillna(returns["GC=F"]),
    }).loc[daily["GC=F"].first_valid_index():].iloc[1:]
    assert spliced.notna().all().all()
    price = (1 + spliced).cumprod()

    x = {}
    for a in ASSETS:
        for h in (5, 20, 60):
            x[f"{a}_ret_{h}d"] = price[a].pct_change(h)
        x[f"{a}_vol_20d"] = spliced[a].rolling(20).std()
    for a, b in (("SPY", "TLT"), ("SPY", "GLD"), ("TLT", "GLD")):
        x[f"corr_{a}_{b}_60d"] = spliced[a].rolling(60).corr(spliced[b])
    log_vix = np.log(filled["^VIX"])
    lagged = filled[FRED].shift(1)
    x["vix_log"] = log_vix
    x["vix_change_5d"] = log_vix.diff(5)
    x["rate10y_change_20d"] = lagged["DGS10"].diff(20)
    x["term_spread"] = lagged["T10Y2Y"]
    x["credit_spread"] = lagged["BAA10Y"]
    x["credit_spread_change_20d"] = lagged["BAA10Y"].diff(20)
    x = pd.DataFrame(x).reindex(price.index)

    days = pd.Series(price.index, index=price.index)
    closes = pd.DatetimeIndex(days.groupby(price.index.to_period("W-SUN")).last())
    closes = closes[closes <= "2025-12-26"]  # last complete week of 2025
    weekly = x.loc[closes].copy()
    forward = price.loc[closes].shift(-1) / price.loc[closes] - 1
    weekly["target_end_date"] = pd.Series(closes, index=closes).shift(-1)
    weekly = weekly[forward.notna().all(axis=1)]
    weekly["winner"] = forward.loc[weekly.index].idxmax(axis=1)
    weekly["uses_proxy"] = weekly.index < daily["GLD"].first_valid_index()
    return weekly.dropna().rename_axis("observation_date")


if __name__ == "__main__":
    weekly = build(load_daily())
    weekly.to_csv(OUT)
    print(f"{len(weekly)} weeks, {weekly.index.min().date()} to {weekly.index.max().date()}")
