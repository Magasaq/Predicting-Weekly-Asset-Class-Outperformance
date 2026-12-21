"""Build the long weekly dataset (1971-2025) with the 15 original features.

Run from the repository folder:  python build_long_dataset.py
Needs data/raw/extended_daily_snapshot.csv (see build_extended_dataset.py).
Reuses data/raw/long_daily_snapshot.csv if present; delete it to download again.

Daily returns come from the first available source:
  SPY: SPY (1993) <- Ken French US market return, dividends included (1926)
  TLT: TLT (2002) <- VUSTX fund (1986) <- 20-year par bond priced from FRED DGS20 (1962)
  GLD: GLD (2004) <- GC=F futures (2000) <- Bank of England, London USD price (1979)
       <- Bundesbank, Frankfurt DEM fixing converted with its USD/DEM rate (1971)
London and Frankfurt gold prices are set before the US close, so early gold labels
are less precise than later ones.
"""
import json
import time
import zipfile
from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

RECENT = Path("data/raw/extended_daily_snapshot.csv")
RAW = Path("data/raw/long_daily_snapshot.csv")
OUT = Path("data/processed/weekly_asset_classes_long.csv")
ASSETS = ["SPY", "TLT", "GLD"]
FRENCH = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
          "F-F_Research_Data_Factors_daily_CSV.zip")
BOE = ("https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes"
       "&Datefrom=01/Jan/1979&Dateto=31/Dec/2010&SeriesCodes=XUDLGPD&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N")
BUNDESBANK = "https://api.statistiken.bundesbank.de/rest/data/BBEX3/D."
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
YAHOO = ("https://query1.finance.yahoo.com/v8/finance/chart/{}"
         "?period1=0&period2=1767312000&interval=1d")


def fetch(url, accept="*/*"):
    request = Request(url, headers={"User-Agent": "weekly-dataset-script/1.0", "Accept": accept})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                return response.read()
        except OSError as error:
            print(f"Attempt {attempt + 1} failed for {url[:70]}: {error}")
            time.sleep(5)
    raise RuntimeError(f"Could not download {url}")


def yahoo(symbol):
    result = json.loads(fetch(YAHOO.format(symbol)))["chart"]["result"][0]
    days = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    series = pd.Series(result["indicators"]["adjclose"][0]["adjclose"],
                       index=days.tz_localize(None).normalize(), dtype=float)
    return series.dropna().groupby(level=0).last()


def fred(series_id):
    frame = pd.read_csv(BytesIO(fetch(FRED + series_id)), index_col=0, parse_dates=True)
    return pd.to_numeric(frame.iloc[:, 0], errors="coerce").dropna()


def french_market():
    archive = zipfile.ZipFile(BytesIO(fetch(FRENCH)))
    lines = archive.read(archive.namelist()[0]).decode("latin-1").splitlines()
    rows = [line.split(",") for line in lines if line[:8].isdigit()]
    return pd.Series([(float(r[1]) + float(r[4])) / 100 for r in rows],
                     index=pd.to_datetime([r[0] for r in rows], format="%Y%m%d"))


def boe_gold():
    frame = pd.read_csv(BytesIO(fetch(BOE)), skipinitialspace=True)
    return pd.Series(pd.to_numeric(frame.iloc[:, 1], errors="coerce").to_numpy(),
                     index=pd.to_datetime(frame.iloc[:, 0], format="%d %b %Y")).dropna()


def bundesbank(series):
    text = fetch(BUNDESBANK + series, "application/vnd.sdmx.data+csv").decode("utf-8-sig")
    frame = pd.read_csv(StringIO(text), sep=";", dtype=str)
    values = pd.to_numeric(frame["OBS_VALUE"].str.replace(",", "."), errors="coerce")
    return pd.Series(values.to_numpy(), index=pd.to_datetime(frame["TIME_PERIOD"])).dropna()


def par_bond_return(yield_percent, years=20):
    """Daily return of a par bond bought at yesterday's yield and repriced today."""
    coupon, y = yield_percent.shift(1) / 100, yield_percent / 100
    discount = (1 + y / 2) ** (-2 * years)
    elapsed = yield_percent.index.to_series().diff().dt.days / 365.25
    return coupon / y * (1 - discount) + discount - 1 + coupon * elapsed


def load_daily():
    if not RAW.exists():
        market = french_market().loc["1970-12-01":"2025-12-31"]
        daily = pd.DataFrame({
            "french_market_return": market,
            "DGS20": fred("DGS20"), "usd_dem": bundesbank("USD.DEM.AA.AC.000"),
            "VUSTX": yahoo("VUSTX"), "boe_gold_usd": boe_gold(),
            "frankfurt_gold_dem_kg": bundesbank("XAU.DEM.EA.AC.C01"),
        })
        # Keep early history plus a 2000s overlap for checking the proxies.
        daily.reindex(market.index).loc[:"2010-12-31"].rename_axis("Date").to_csv(RAW)
    return pd.read_csv(RAW, index_col="Date", parse_dates=True)


def daily_returns(old, recent):
    old_f = old.ffill(limit=5)
    # The limit spans the March 1973 closure; affected weeks are dropped in build().
    frankfurt_usd = (old["frankfurt_gold_dem_kg"] / old["usd_dem"]).ffill(limit=15)
    # SPY's first price is in 1993; the market return covers everything before 2000.
    stock = old["french_market_return"]
    bond = old_f["VUSTX"].pct_change(fill_method=None).fillna(par_bond_return(old_f["DGS20"]))
    gold = old_f["boe_gold_usd"].pct_change(fill_method=None).fillna(
        frankfurt_usd.pct_change(fill_method=None))
    early = pd.DataFrame({"SPY": stock, "TLT": bond, "GLD": gold})

    new_f = recent.ffill(limit=5).pct_change(fill_method=None)
    late = pd.DataFrame({"SPY": new_f["SPY"], "TLT": new_f["TLT"].fillna(new_f["VUSTX"]),
                         "GLD": new_f["GLD"].fillna(new_f["GC=F"])})
    late = late.loc[recent["GC=F"].first_valid_index():].iloc[1:]
    joined = pd.concat([early.loc["1971-01-01":late.index[0] - pd.Timedelta(days=1)], late])
    assert joined.notna().all().all() and joined.index.is_unique
    return joined


def build(returns, gld_start):
    price = (1 + returns).cumprod()
    x = {}
    for a in ASSETS:
        for h in (5, 20, 60):
            x[f"{a}_ret_{h}d"] = price[a].pct_change(h)
        x[f"{a}_vol_20d"] = returns[a].rolling(20).std()
    for a, b in (("SPY", "TLT"), ("SPY", "GLD"), ("TLT", "GLD")):
        x[f"corr_{a}_{b}_60d"] = returns[a].rolling(60).corr(returns[b])
    closes = pd.DatetimeIndex(pd.Series(price.index, index=price.index)
                              .groupby(price.index.to_period("W-SUN")).last())
    closes = closes[closes <= "2025-12-26"]
    forward = price.loc[closes].shift(-1) / price.loc[closes] - 1
    weekly = pd.DataFrame(x).loc[closes]
    weekly["target_end_date"] = pd.Series(closes, index=closes).shift(-1)
    weekly = weekly[forward.notna().all(axis=1)]
    # European currency markets closed in March 1973, so gold had no price.
    closed = (weekly.index <= "1973-03-18") & (weekly["target_end_date"] >= "1973-03-02")
    weekly = weekly[~closed]
    weekly["winner"] = forward.loc[weekly.index].idxmax(axis=1)
    weekly["uses_proxy"] = weekly.index < gld_start
    return weekly.dropna().rename_axis("observation_date")


if __name__ == "__main__":
    recent = pd.read_csv(RECENT, index_col="Date", parse_dates=True)
    weekly = build(daily_returns(load_daily(), recent), recent["GLD"].first_valid_index())
    weekly.to_csv(OUT)
    print(f"{len(weekly)} weeks, {weekly.index.min().date()} to {weekly.index.max().date()}")
