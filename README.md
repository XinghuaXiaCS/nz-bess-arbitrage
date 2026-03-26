# Battery Energy Storage Arbitrage with Deep Distributional Reinforcement Learning

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Dissertation:** *Battery Energy Storage Arbitrage by Using Deep Distributional Reinforcement Learning in the New Zealand Electricity Market*  
> **Author:** Xinghua Xia — Master of Professional Studies in Data Science, University of Auckland, 2025  
> **Supervisor:** Professor Thomas Lumley

---

## Overview

This repository contains the full implementation of a two-stage framework for battery energy storage (BESS) arbitrage in the New Zealand electricity market:

1. **Stage 1 — Probabilistic Price Forecasting:** A [Temporal Fusion Transformer (TFT)](https://arxiv.org/abs/1912.09363) generates quantile forecasts (10th, 50th, 90th percentile) of hourly electricity prices across New Zealand's five regional markets (UNI, CNI, LNI, USI, LSI).

2. **Stage 2 — Risk-Sensitive Battery Control:** A [Distributional Soft Actor-Critic (DSAC)](https://arxiv.org/abs/2001.02811) agent uses the TFT quantile forecasts as state inputs to learn risk-aware charge/discharge policies for a 150 MWh / 50 MW battery system.

### Key Results (2024 test set)

| Strategy | Annual Profit (NZD) | Sharpe Ratio | vs. Naive Baseline |
|----------|--------------------:|-------------:|-------------------:|
| DSAC Neutral (λ=0.5) | **$2,881,984** | 0.73 | +17% |
| DSAC Aggressive (λ=0.0) | $2,841,590 | 0.71 | +15% |
| DSAC Conservative (λ=1.0) | $2,767,612 | **0.76** | +12% |
| Naive Arbitrage (baseline) | $2,458,465 | — | — |
| Perfect Foresight (upper bound) | $7,536,334 | — | — |

- TFT achieves **47.2% lower MAE** than LASSO and **35.2% lower MAE** than XGBoost
- DSAC captures **~38% of perfect-foresight profits**
- Agent learns to charge during overnight lows (2–5 AM) and discharge during evening peaks (6–9 PM) **without explicit rules**

---

## Repository Structure

```
.
├── data_collection/          # Download raw data from EMI & NASA POWER
│   ├── nz_data_downloader.py               # Main downloader (prices, generation, weather)
│   ├── emi_final_prices_downloader.py      # Final energy prices (nodal)
│   ├── emi_dispatch_prices_downloader.py   # RTP dispatch prices (5-min)
│   ├── nz_data_complement.py               # Fill gaps in downloaded data
│   ├── align_final_to_rtp_5min.py          # Upsample 30-min Final to 5-min
│   ├── convert_wide_to_long_format.py      # Wide-to-long CSV conversion
│   ├── tp_to_daily_prices.py               # Trading period → daily prices
│   ├── build_location_mapping_2024_from_single_table.py
│   ├── patch_add_price_and_clean_gen.py    # Patch generation data
│   ├── data_inspector.py                   # Diagnose data coverage issues
│   └── build_dataset.py                    # Assemble final dataset
│
├── preprocessing/            # Feature engineering
│   ├── nz_hourly_feature_builder.py        # Lag, rolling, calendar features
│   ├── nz_hourly_feature_builder_v2.py     # Enhanced feature builder
│   ├── nz_feature_engineering_and_baselines.py
│   ├── nz_merge_weather_hydro_and_concat.py
│   └── nz_merge_weather_hydro_and_concat_auto.py
│
├── forecasting/              # TFT, XGBoost, LASSO models
│   ├── nz_tft_vs_xgb_lasso_per_region.py  # ★ Main: train & compare all models
│   ├── nz_export_tft_forecasts.py          # Export TFT quantile forecasts
│   ├── merge_tft_preds_to_wide.py          # Merge predictions to wide format
│   ├── train_nz_models.py                  # Full model training pipeline
│   ├── calibration_analysis.py             # Quantile calibration checks
│   └── price_prediction_analysis.py        # Prediction error analysis
│
├── rl_arbitrage/             # DSAC battery control
│   ├── nz_dsac_arbitrage_tft_enhanced.py   # ★ Main: full TFT+DSAC pipeline
│   ├── nz_dsac_cni_single_battery_locfactor_quantiles.py  # CNI battery w/ location factors
│   ├── nz_dsac_cni_single_battery_locfactor_quantiles_cvar.py  # CVaR variant
│   ├── nz_dsac_cni_single_battery_locfactor_quantiles_fixed.py
│   ├── nz_dsac_cni_single_battery_multi_region_obs.py
│   ├── nz_dsac_arbitrage_tft.py            # TFT-integrated DSAC
│   ├── nz_dsac_arbitrage_clean.py          # Clean DSAC implementation
│   ├── nz_dsac_arbitrage.py                # Base DSAC arbitrage
│   ├── nz_dsac_run_all_regions.py          # Run DSAC across all regions
│   ├── nz_end_to_end_pipeline.py           # End-to-end execution script
│   ├── env.py                              # Battery MDP environment
│   ├── training.py                         # Training loop utilities
│   ├── main.py                             # Entry point
│   └── main_use_merged.py                  # Entry point (merged data)
│
├── analysis/                 # Post-training analysis
│   ├── battery_performance_analysis.py     # Financial & operational metrics
│   ├── benchmark_comparison.py             # vs. Perfect Foresight & Naive
│   ├── multi_risk_comparison.py            # Compare aggressive/neutral/conservative
│   ├── risk_reward_tradeoff.py             # Risk-return frontier
│   ├── roundtrip_efficiency_comparison.py  # Efficiency analysis
│   ├── daily_energy_throughtput.py         # Daily throughput analysis
│   ├── quick_verify.py                     # Quick sanity checks
│   ├── diagnose_battery_env.py             # Environment diagnostics
│   └── debug_nan.py                        # NaN debugging utilities
│
├── visualization/            # Plotting scripts
│   ├── plot_battery_visualization.py       # ★ 4-panel operational analysis (Fig 5.3)
│   ├── plot_energy_mix_with_values.py      # Regional energy mix (Fig 5.2)
│   ├── plot_energy_mix_real_data.py        # Energy mix with real data
│   ├── plot_dsac_policy_multibeta.py       # Multi-risk policy comparison
│   ├── plot_hydro_battery_weekly.py        # Weekly hydro + battery patterns
│   └── plot_2324.py                        # 2023–2024 price analysis
│
├── utils/                    # Shared utilities
│   ├── utils.py                            # ReplayBuffer, set_seed
│   ├── data.py                             # Data loading helpers
│   ├── settlement.py                       # Half-hour settlement logic
│   ├── nz_combined.py                      # Combined NZ data utilities
│   ├── nz_eps.py                           # Epsilon-greedy utilities
│   └── nz_epf_ssm_qr_qrdqn.py            # SSM/QR-DQN experiments
│
├── data/                     # Raw & processed data (not tracked by git)
├── outputs/                  # Model outputs, results (not tracked by git)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Methodology

### Stage 1: Temporal Fusion Transformer (TFT)

```
Historical prices (2014–2022) ──┐
Weather data (NASA POWER)       ├──► TFT ──► ŷ(q=0.1), ŷ(q=0.5), ŷ(q=0.9)
Generation output (EMI)         │           (price quantile forecasts, 1h ahead)
Calendar features ──────────────┘
```

- **Encoder horizon:** 168 hours (1 week lookback)
- **Quantiles:** {0.1, 0.5, 0.9} trained with pinball loss
- **Architecture:** 256-dim hidden, 4-head attention, LSTM encoder-decoder
- **Training:** 2014–2022 train | 2023 val | 2024 test

### Stage 2: Distributional Soft Actor-Critic (DSAC)

```
State: [SoC, price_t, ŷ_q10, ŷ_q50, ŷ_q90, loc_factors, hour, dow]
                              │
                           DSAC Agent
                              │
Action: {charge(+1), idle(0), discharge(-1)}
```

**Risk-sensitive policy** via quantile target:
```
τ_risk = 0.5 + 0.5 × (1 - 2λ)

λ = 0.0  →  τ_risk = 0.7  (aggressive, upper tail)
λ = 0.5  →  τ_risk = 0.5  (neutral, median)
λ = 1.0  →  τ_risk = 0.3  (conservative, lower tail)
```

**Battery MDP parameters:**
- Capacity: 150 MWh | Power: 50 MW | C-rate ≈ 0.33
- Round-trip efficiency: η_charge × η_discharge = 0.95 × 0.95 = 90.25%
- Episode length: 8,784 hours (1 year) | Training: 150 episodes

---

## Installation

### Requirements

- Python 3.9+
- CUDA-capable GPU recommended (NVIDIA, for TFT and DSAC training)

### Setup

```bash
git clone https://github.com/<your-username>/nz-bess-arbitrage.git
cd nz-bess-arbitrage

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Quick Start

### Step 1: Download Data

```bash
# Download all NZ electricity market data (2014–2024)
python data_collection/nz_data_downloader.py

# Build the unified hourly dataset
python data_collection/build_dataset.py --outdir data/processed/
```

### Step 2: Feature Engineering

```bash
python preprocessing/nz_hourly_feature_builder.py \
    --input data/processed/prices_hourly.csv \
    --output data/features/nz_features.csv
```

### Step 3: Train Forecasting Models

```bash
# Train TFT, XGBoost, and LASSO — compare all models per region
python forecasting/nz_tft_vs_xgb_lasso_per_region.py \
    --data_dir data/features/ \
    --output_dir outputs/forecasting/

# Export TFT quantile forecasts for use in DSAC
python forecasting/nz_export_tft_forecasts.py \
    --model_dir outputs/forecasting/tft/ \
    --output outputs/tft_forecasts.csv
```

### Step 4: Train DSAC Battery Agent

```bash
# Full TFT + DSAC integrated pipeline (recommended)
python rl_arbitrage/nz_dsac_arbitrage_tft_enhanced.py \
    --data outputs/tft_forecasts.csv \
    --risk_level 0.5 \
    --episodes 150 \
    --outdir outputs/dsac/

# Train all three risk levels
for risk in 0.0 0.5 1.0; do
    python rl_arbitrage/nz_dsac_arbitrage_tft_enhanced.py \
        --data outputs/tft_forecasts.csv \
        --risk_level $risk \
        --outdir outputs/dsac/risk_${risk}/
done
```

### Step 5: Evaluate & Visualize

```bash
# Compare all risk strategies vs. benchmarks
python analysis/benchmark_comparison.py \
    --results_dir outputs/dsac/ \
    --outdir outputs/analysis/

# Generate all figures
python visualization/plot_battery_visualization.py \
    --results outputs/dsac/risk_0.5/eval_hourly_neutral.csv \
    --outdir outputs/figures/

python visualization/plot_energy_mix_with_values.py \
    --outdir outputs/figures/
```

---

## Data Sources

| Dataset | Source | Description |
|---------|--------|-------------|
| Regional electricity prices | [EMI — Final Pricing](https://www.emi.ea.govt.nz/Wholesale/Datasets/FinalPricing) | Half-hourly wholesale prices, 5 regions |
| Reserve market prices | [EMI — Reserves](https://www.emi.ea.govt.nz/Wholesale/Datasets/Reserves) | FIR and SIR reserve prices |
| Generation output | [EMI — Generation MD](https://www.emi.ea.govt.nz/Wholesale/Datasets/Generation) | Half-hourly by plant, fuel type |
| Grid offtake | [EMI — Metered Data](https://www.emi.ea.govt.nz/Wholesale/Datasets/Metered_data) | Regional demand |
| HVDC flows | [Transpower](https://www.transpower.co.nz/power-system-live-data) | Inter-island transfer |
| Weather | [NASA POWER](https://power.larc.nasa.gov/) | Daily meteorological variables |

**Five NZ regional markets:**

| Code | Region | Characteristic |
|------|--------|----------------|
| UNI | Upper North Island (Auckland) | High demand, limited local generation |
| CNI | Central North Island (Hamilton/Taupo) | Geothermal + industrial demand |
| LNI | Lower North Island (Wellington) | Hydro + demand hub |
| USI | Upper South Island (Christchurch) | Major hydro generation |
| LSI | Lower South Island (Dunedin/Invercargill) | Hydro + wind |

---

## Model Hyperparameters

### TFT

| Parameter | Value |
|-----------|-------|
| Encoder horizon | 168 hours |
| Forecast horizon | 1 hour |
| Hidden dimension | 256 |
| Attention heads | 4 |
| Quantiles | {0.1, 0.5, 0.9} |
| Learning rate | 1e-3 (cosine annealing) |
| Batch size | 128 |
| Max epochs | 100 (early stopping: 5) |

### DSAC

| Parameter | Value |
|-----------|-------|
| Network architecture | [256, 256] (actor and critics) |
| Distributional quantiles | 31 |
| Discount factor γ | 0.99 |
| Learning rates | 3×10⁻⁴ (actor & critic) |
| Batch size | 512 |
| Replay buffer | 100,000 transitions |
| Soft update τ | 0.005 |
| Target entropy | −log(3) ≈ −1.1 |
| Training episodes | 150 |

### Battery Environment

| Parameter | Value |
|-----------|-------|
| Capacity | 150 MWh |
| Max power | 50 MW |
| C-rate | ~0.33 |
| Charge efficiency | 0.95 |
| Discharge efficiency | 0.95 |
| Round-trip efficiency | 90.25% |
| Time resolution | 1 hour |
| Episode length | 8,784 steps (1 year) |

---

## Citation

If you use this code or findings in your research, please cite:

```bibtex
@mastersthesis{xia2025bess,
  author    = {Xinghua Xia},
  title     = {Battery Energy Storage Arbitrage by Using Deep Distributional 
               Reinforcement Learning in the New Zealand Electricity Market},
  school    = {University of Auckland},
  year      = {2025},
  type      = {Master of Professional Studies in Data Science}
}
```

---

## License

This project is released under the [MIT License](LICENSE).

---

## Acknowledgements

- **Supervisor:** Professor Thomas Lumley, University of Auckland
- **Industry mentor:** Mr Andres Arguelles (Mercury NZ)
- Data provided by the New Zealand Electricity Authority (EMI platform) and NASA POWER
