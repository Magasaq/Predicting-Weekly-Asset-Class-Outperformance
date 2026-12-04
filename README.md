# Predicting Weekly Asset-Class Outperformance

This project explores whether statistical learning can predict which of three asset classes will earn the highest return over the following week: US equities (**SPY**), long-term US Treasury bonds (**TLT**), or gold (**GLD**).

The study covers 2010–2025 and frames the problem as multiclass classification. It uses 15 historical price-based features: trailing returns over 5, 20, and 60 trading days, 20-day volatility, and 60-day correlations between assets. Planned models include multinomial logistic regression, random forest, XGBoost, and a multilayer perceptron, evaluated using chronological splits, accuracy, macro-F1, and confusion matrices.

## Current progress

The notebook validates a fixed daily adjusted-close snapshot, constructs the historical features, labels each week with the following week's best-performing ETF, and exports the weekly dataset. Model training and evaluation are the next steps.

## Files

```text
weekly_asset_dataset.ipynb              Dataset preparation and validation
data/raw/daily_adjclose_snapshot.csv    Fixed daily price snapshot
data/processed/weekly_asset_classes.csv Weekly features and target labels
marketdata/                            Source CSV files and documentation
```

## Run the notebook

From the repository folder, install the notebook dependencies and launch Jupyter:

```bash
python -m pip install jupyter pandas numpy
jupyter notebook weekly_asset_dataset.ipynb
```

Run all cells in order. The notebook reads the included snapshot, verifies its checksum, and writes the processed dataset to `data/processed/weekly_asset_classes.csv`.

## Data source

Daily adjusted closing prices come from [manisahni/marketdata](https://github.com/manisahni/marketdata), a third-party mirror of data obtained with Yahoo Finance via `yfinance`. The notebook pins revision `05fee83dc091e75cd27d03bd813432298246c4a9` and checks the snapshot for reproducibility. See `marketdata/` for the upstream documentation.
