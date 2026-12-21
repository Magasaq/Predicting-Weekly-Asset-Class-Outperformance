# Predicting Weekly Asset-Class Outperformance — and Risk

**ENSAE Paris · Applied Statistical Learning · 2026–2027**
Borhen Dahouathi, Margarita Sakoyan, Nada Maslouhi

We use weekly data from 2010 to 2025 on three ETFs: **SPY** (US stocks), **TLT** (long-term US Treasury bonds) and **GLD** (gold). The project asks two connected questions:

1. **Which asset will earn the most next week?** (the original question)
2. **How volatile will each asset be next week?** (the question that turned out to be predictable)

## What we did, step by step

The steps follow the order of the written report. Each step points to the notebook where the work was done.

| Step | What we did | Notebook | Report |
|---|---|---|---|
| 1. Data | Daily price snapshot turned into weekly price-based features (past returns, volatility, correlations) and the next-week winner label; first holdout comparison of the majority rule, logistic regression and random forest | `weekly_asset_dataset.ipynb` | §2 |
| 2. Descriptive statistics | Class balance and its change over time (GLD wins 25% of weeks before 2023 and 43% after), persistence of the winner, feature distributions and correlations | `descriptive_stats.ipynb` | §2 |
| 3. Classifiers and walk-forward | XGBoost on the same holdout; **quarterly** walk-forward from 2013; four-week target; most volatile ETF as a target | `xgboost_walk_forward.ipynb` | §3–4 |
| 4. Annual walk-forward and extensions | Four classifiers with an **annual** walk-forward 2015–2025 (report Table 2); extra features, outside ETFs and PCA, risk-based ranking, longer horizons, implied volatility, extreme-rank decomposition, training history, other bond and equity ETFs | `01_feature_extension_ablation.ipynb` | §3–4 |
| 5. Optimized baskets | Fifteen ETFs grouped into equity, fixed-income and commodity baskets with Markowitz weights; the classifiers choose a basket; wealth, trading costs, block bootstrap and Holm correction | `02_portfolio_optimization_and_ml.ipynb` (exploration), `report.ipynb` (final results) | §5–7 |
| 6. Volatility forecasting | Option-chain features, HAR baseline against penalized, tree, neural and recurrent models; turbulent weeks; Value-at-Risk | `volatility_forecasting.ipynb`, `option_implied_volatility.ipynb` | §4, conclusion |
| 7. Robustness experiments | Final tuned comparison for the winner question, longer history back to 1971, more than 1,000 features, deep networks, reinforcement learning | `final_model_comparison.ipynb`, `high_dimensional_experiment.ipynb`, `deep_learning_models.ipynb`, `reinforcement_learning_allocation.ipynb` | supporting |

## Everything in one notebook

`asset_class_outperformance.ipynb` contains the code behind every table, figure and number of the report, in the order of the report. It contains only what the report uses: the further experiments listed above stay in their own notebooks. Each part comes from the notebook listed beside it:

| Part of the final notebook | Report | Taken from |
|---|---|---|
| 1. Data and weekly dataset, Table 1 | §2 | `weekly_asset_dataset.ipynb`, `descriptive_stats.ipynb` |
| 2. Annual walk-forward with four classifiers, Table 2 | §3, §4.1 | `01_feature_extension_ablation.ipynb` (Part I) |
| 3. Does additional information help? | §4.2 | `01_feature_extension_ablation.ipynb` (Parts I and IV) |
| 4. Decomposing the target | §4.3 | `01_feature_extension_ablation.ipynb` (Part VII) |
| 5. Quarterly refits: robustness check and volatility target | §3.2, §4.4 | `xgboost_walk_forward.ipynb` |
| 6. Optimized baskets, decision performance and inference | §5–7 | `report.ipynb` |

The separate notebooks stay in the repository and can still be run on their own.

## Main results

- **Winner of next week:** no classifier reliably beats the simple majority rule, whatever the evaluation (holdout, annual or quarterly walk-forward), horizon or feature set. The class frequencies change over time, which makes the task harder.
- **Baskets:** choosing an optimized basket grows wealth faster than buy-and-hold before costs, but no gain survives trading costs and Holm correction.
- **Volatility:** next week's volatility is forecast clearly better than with the standard HAR model , and the most volatile ETF is predicted well above the majority rule. The limitation lies in the return signal, not in the learners.

## How we evaluate

- **No look-ahead:** a training label always ends before the first forecast it is used for.
- **Chronological validation:** expanding folds, never random shuffling.
- **Walk-forward:** models are refitted on all past weeks, every year (2015–2025) or every quarter (2013–2025).
- **Holdout:** the 167 weeks after 14 October 2022, used for the single-split comparisons.
- **Uncertainty:** block-bootstrap intervals, with Holm correction for the basket tests.

## Files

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

**Everything at once.** Open `asset_class_outperformance.ipynb` from the repository root and run all cells in order. The first cell installs any missing packages. A full run takes a while, since several parts refit many models.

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
