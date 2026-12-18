# Predicting Weekly Asset-Class Outperformance — and Risk

This project uses weekly data from 2010 to 2025 on three assets:

| Ticker | Asset |
|---|---|
| **SPY** | US stocks |
| **TLT** | long-term US Treasury bonds |
| **GLD** | gold |

It asks two connected questions.

1. **Which asset will earn the most next week?** (the original question)
2. **How volatile will each asset be next week?** (the question we solved)

## The story in short

**1. Winning is (almost) unpredictable.**
- We compared logistic regression, Random Forest, XGBoost and a neural network (MLP), all tuned honestly on chronological data.
- None beats simple baselines reliably.
- More data didn't change this: back to 1971, more than 1,000 features, option-market features, deep networks (CNN, LSTM, Transformer) and reinforcement learning.
- The winner depends on the *direction* of next week's moves, and direction is close to random.

**2. The size of next week's moves is predictable, and it is linked to the winner question.**
- The asset that moves the most next week is the winner or the loser in about 70% of weeks: the loser 43%, the winner 28%, against 33% by chance.
- Volatile weeks are also heavy-trading weeks: the correlation between volatility and trading volume is 0.5–0.6.
- So volatility shows **where the action and the risk are**, even though it does not give the direction.
- We therefore kept the same assets, weeks and evaluation, and changed the target from *return* to *risk*.

**3. Result: next week's volatility is forecast clearly better than with the standard model.**
- The benchmark is the HAR model (Corsi, 2009), the standard volatility forecast based on the last day, week and month of volatility.
- The final model averages two elastic-net regressions on 44 features. It was chosen on the validation period only.

| | SPY | TLT | GLD |
|---|---|---|---|
| Error reduction vs HAR, validation (2012–2022) | 27%* | 17%* | 14%* |
| Error reduction vs HAR, holdout (Oct 2022–2025) | **30%*** | 5% | 9% |
| R², HAR → final model, holdout | 0.19 → **0.43** | 0.23 → 0.27 | 0.14 → 0.21 |

\* 95% block-bootstrap interval excludes zero.

- **What drives it:** option prices. The most useful feature is a 7-day implied volatility built from every SPY option quote.
- **What did not help:** more complex models (Random Forest, XGBoost, MLP, GRU recurrent network) did worse than the regularized linear models. So did Fed-meeting and bond-auction calendars.
- **Turbulent weeks ahead** (volatility above the asset's usual 80th percentile) are predicted with AUC 0.75–0.89.

## How we evaluate

All notebooks use the same evaluation set-up.
- **Validation:** five expanding chronological folds before 14 October 2022.
- **Holdout:** 167 weeks after that date, never used for any choice.
- **No look-ahead:** training labels end before the next period starts.
- **Tuning:** hyperparameters are chosen inside each training window.
- **Uncertainty:** differences come with 95% moving-block bootstrap intervals.
- **Final test:** 2026 data has not been used anywhere. It is kept for a single final test.

## Files

**Main notebooks** (read these first)

| Notebook | What it does |
|---|---|
| `volatility_forecasting.ipynb` | **Main result.** Link from the winner question to risk; features (including SPY option chains); HAR baseline vs 35 model variants; derived questions; Value-at-Risk and volatility targeting; conclusions |
| `final_model_comparison.ipynb` | The original winner question: baselines, logistic regression, Random Forest, XGBoost and MLP, tuned by log loss, with confidence intervals |
| `weekly_asset_dataset.ipynb` | Builds and checks the weekly dataset used everywhere |

**Supporting experiments** (all on the winner question unless noted)

| Notebook | What it tries | Result |
|---|---|---|
| `option_implied_volatility.ipynb` | 19 features from implied-volatility indices (VIX, VXTLT, GVZ, …) | No help for the winner; a strong help for the most volatile asset, which led to the risk question |
| `high_dimensional_experiment.ipynb` | Up to 1,136 features with ridge, elastic net, PCA and random features | No gain from more features |
| `deep_learning_models.ipynb` | 1-D CNN, LSTM, Transformer, and a 2-D CNN on 72 assets × 60 days | No network beats logistic regression |
| `reinforcement_learning_allocation.ipynb` | Policy-gradient agent that chooses weekly portfolio weights | No edge over simple portfolios |

**Data**

```text
data/raw/daily_adjclose_snapshot.csv         Daily adjusted closes (original dataset)
data/raw/daily_ohlc_snapshot.csv             Daily open/high/low/close/volume for SPY, TLT, GLD, 2009–2025 (Yahoo Finance)
data/raw/option_indices_snapshot.csv         VIX, VIX3M, VIX6M, VXTLT, GVZ, SKEW, VVIX, COR1M/3M (Cboe), MOVE (Yahoo)
data/raw/fomc_decision_dates.csv             Federal Reserve decision dates 2009–2025 (federalreserve.gov)
data/raw/treasury_bond_auctions.csv          20- and 30-year Treasury bond auctions (fiscaldata.treasury.gov)
data/raw/extended_daily_snapshot.csv         Daily data from 2000 (used by the extended dataset)
data/raw/long_daily_snapshot.csv             Daily data from 1971 (used by the long dataset)
data/processed/weekly_asset_classes.csv      Weekly features and winner labels, 2010–2025
data/processed/weekly_asset_classes_extended.csv   Same from 2000
data/processed/weekly_asset_classes_long.csv       Same from 1971
data/processed/spy_option_chain_features.csv Features computed from the SPY option chains
build_extended_dataset.py, build_long_dataset.py   Scripts that rebuild the extended and long datasets
marketdata/                                  Source price files and documentation
```

The full SPY option chains (about 550 MB) are **not** in the repository. The volatility notebook uses the saved feature file `data/processed/spy_option_chain_features.csv`. To rebuild that file, download the chains into `data/raw/spy_options/` and delete the feature file.

## How to run

**On Colab.** Open `volatility_forecasting.ipynb` or `final_model_comparison.ipynb` from GitHub and run all cells. They fetch the data from this repository themselves. The volatility notebook takes about 25 minutes on a laptop CPU. The supporting notebooks are easiest to run from a local clone.

**Locally (Python 3.11).**

```bash
python -m pip install jupyter pandas numpy scipy matplotlib scikit-learn xgboost torch pyarrow
jupyter notebook volatility_forecasting.ipynb
```

Tested with:

| Package | Version |
|---|---|
| scikit-learn | 1.9.1 (1.8.0 for the winner notebooks) |
| XGBoost | 2.1.4 |
| PyTorch | 2.2.2 |
| pandas | 3.0 |

`pyarrow` is only needed to rebuild the option-chain features.

## Data sources and credits

- **Daily prices:** Yahoo Finance. The original snapshot comes from [manisahni/marketdata](https://github.com/manisahni/marketdata), pinned to revision `05fee83dc091e75cd27d03bd813432298246c4a9`.
- **Volatility indices:** Cboe daily index files. MOVE comes from Yahoo Finance.
- **SPY option chains:** dataset by Philipp D. Dubach (MIT licence), obtained from the mirror [anahatsingh-ui/options-dataset-hist](https://github.com/anahatsingh-ui/options-dataset-hist).
- **Fed decision dates:** Board of Governors of the Federal Reserve System.
- **Treasury auctions:** US Treasury, Fiscal Data API.
- **Long history (1971 onwards):** Kenneth French data library, FRED, Bank of England, Deutsche Bundesbank.

## Limitations

- **One sample:** one period (2010–2025), with a holdout of 167 weeks.
- **Many variants tried:** the final model was chosen by a validation rule, but holdout results of the variants were seen during development. The untouched 2026 data is the clean final test.
- **Approximation:** jobs-report weeks are approximated by the first Friday of the month.
