# Changelog

All notable changes to this project are documented in this file.

---

## [1.0.0] — 2025

### Initial release (dissertation submission)

#### Forecasting (`forecasting/`)
- TFT vs XGBoost vs LASSO comparison across all five NZ regions
- Quantile forecasting (q10, q50, q90) with pinball loss
- TFT achieves 47.2% lower MAE than LASSO, 35.2% lower than XGBoost
- Calibration analysis and per-region performance breakdown

#### RL Arbitrage (`rl_arbitrage/`)
- Distributional Soft Actor-Critic (DSAC) with 31-quantile critic
- Three risk levels: aggressive (λ=0.0), neutral (λ=0.5), conservative (λ=1.0)
- TFT quantile forecasts integrated as DSAC state inputs
- Location factor estimation for multi-region price normalization
- CVaR variant for tail-risk control

#### Results (2024 test, 150 MWh / 50 MW battery, CNI region)
- Neutral strategy: NZD $2,881,984 annual profit (Sharpe 0.73)
- Conservative strategy: NZD $2,767,612 annual profit (Sharpe 0.76, best risk-adjusted)
- All DSAC strategies outperform naive arbitrage by 15–20%
- Agent captures ~38% of perfect-foresight profits

#### Data pipeline (`data_collection/`, `preprocessing/`)
- Resilient downloader for EMI electricity market data (2014–2024)
- NASA POWER weather integration for all five NZ regions
- Half-hourly → hourly aggregation with gap-filling
- Lag, rolling statistics, and calendar feature engineering

#### Analysis & Visualisation (`analysis/`, `visualization/`)
- Benchmark comparison: Perfect Foresight vs DSAC vs Naive
- 4-panel operational analysis: price, actions, power, SOC
- Regional energy mix contribution charts
- Risk-return tradeoff plots
