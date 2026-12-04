# marketdata — verified ETF daily adjusted closes

Static mirror of real market data, published so a sandboxed agent that cannot reach
Yahoo/Stooq/FRED/Nasdaq can still run **honest** backtests.

**There is no synthetic data in this repo and never will be.** If a consumer of this
file cannot fetch it, the correct behaviour is to FAIL LOUDLY, not to simulate prices.

## File

`daily_adjclose.csv` — 5,759 rows × 27 columns, 2004-01-02 → 2026-11-20.
Wide format, `Date` index (YYYY-MM-DD), one column per symbol, dividend/split
**adjusted closes** (yfinance `auto_adjust=True`), NYSE calendar.

Symbols: `SPY IEF GLD TLT SHY QQQ IWM EFA EEM VNQ LQD HYG TIP DBC UUP XLE XLK XLF XLV
XLP XLU XLI XLY XLB` plus `^VIX ^VIX3M ^IRX`.

`^IRX` is the 13-week T-bill discount rate **in percent** — divide by 100 for a decimal
annual rate, then by 252 for a daily risk-free rate.

## Load

```python
import pandas as pd
URL = "https://raw.githubusercontent.com/manisahni/marketdata/main/daily_adjclose.csv"
px = pd.read_csv(URL, index_col="Date", parse_dates=True)
```

## Integrity check — RUN THIS BEFORE TRUSTING THE DATA

These are real, published market facts. If any assertion fails, the data is wrong or
truncated: **stop and report a failure. Do not substitute generated data.**

```python
assert round(px.loc["2020-03-16", "^VIX"], 2) == 82.69   # all-time record VIX close
assert round(px.loc["2018-02-05", "^VIX"], 2) == 37.32   # Volmageddon
assert round(px.loc["2008-11-20", "^VIX"], 2) == 80.86   # GFC peak
r = px["SPY"].pct_change()
assert str(r.idxmin().date()) == "2020-03-16"            # SPY worst day, -10.94%
assert round(px.loc["2020-03-23","SPY"]/px.loc["2020-02-19","SPY"] - 1, 3) == -0.337  # COVID DD
assert "2011-09-05" not in px.index.astype(str)          # Labor Day — real NYSE calendar
assert 250 <= px.loc["2023"].shape[0] <= 253
```

## Known limits

- **Closes only.** No open/high/low/volume, so no intraday path, no true ATR, no
  gap-at-open rules. A strategy needing an opening price cannot be tested from this file.
- **Survivorship:** none of these ETFs died in the window, but they have differing
  inception dates — the latest is UUP (2007-02-20), so a common-calendar study should
  start 2007-03-01.
- Snapshot ends 2026-11-16; refreshed weekly (Sat) from yfinance by `refresh.py`, integrity + overlap checked before every push.

## Provenance

Exported from `strategy-arena/data/px_f61fd5b84a97.parquet`, itself a yfinance download
cache. Verified against the ground-truth facts above before publishing.

---

## `daily_adjclose_wide.csv` — widened universe (added 2026-08-20)

82 columns, same format, same adjusted-close basis, same integrity guarantees.
Adds currencies (FXE/FXY/FXB/FXF/FXA), disaggregated commodities (SLV/USO/UNG/DBA/
CPER/PPLT/GDX/GDXJ), the rate curve and international bonds (IEI/TLH/SHV/BIL/MBB/
AGG/BND/BNDX/EMB), credit (BKLN/JNK/CWB), single-country equity (EWJ/EWG/EWU/EWZ/
EWY/EWT/EWA/EWC/EWH/FXI/INDA/VGK/VPL/EWW/EZA), industry (RWX/XBI/IBB/ITA/KRE/XME/
XOP/IYT/SMH/SOXX/TAN/ICLN) and vol / managed futures (VIXY/VXZ/DBMF).

**Why: independent information, not instrument count.** Effective independent bets
(entropy of the correlation eigenvalue spectrum):

| universe | window | instruments | effective bets |
|---|---|---|---|
| core 24 | 2007-03-01+ | 24 | **6.64** |
| wide | 2007-03-01+ | 60 | **10.25** |
| wide | 2015-01-01+ | 77 | **13.84** |

2.5x the instruments buys 1.55x the independent information — real, but far less than
the raw count suggests. The 15 equity ETFs in the core average 0.71 pairwise correlation,
so they are close to one bet with fifteen labels.

**Use this as a REPLICATION axis, not a search axis.** Fit on the core, then require the
result to hold on instruments it was never fitted to. Count effective bets, never
instrument count, when reporting how many independent tests a result survived.

⚠️ Inception dates vary widely — see `INCEPTIONS.md`. A common-calendar study on the wide
universe starts 2007-03-01 (60 names) or 2015-01-01 (77 names).
