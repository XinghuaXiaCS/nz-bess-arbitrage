# -*- coding: utf-8 -*-
# nz_dsac_location_factor_integrated.py
# Full integrated version: Location Factor + Enhanced Features + Attention + DSAC

import os, math, argparse, random, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from sklearn.linear_model import LinearRegression
from scipy import stats


# ========================================================================================
# PART 1: Location Factor Estimation
# ========================================================================================

class LocationFactorEstimator:
    """
    Estimate location factors for each region relative to the reference region (CNI)
    Using linear regression: target_price = location_factor x reference_price
    """

    def __init__(self, reference_region="CNI"):
        self.reference_region = reference_region
        self.location_factors = {}
        self.estimation_stats = {}

    def fit(self, df, regions, price_col="price_NZ$/MWh"):
        """
        Estimate location factors from historical data

        Args:
            df: DataFrame with columns [timestamp, region, price_col]
            regions: list of region names
            price_col: name of price column

        Returns:
            dict: {region: location_factor}
        """

        print(f"\n{'=' * 70}")
        print(f"Estimating Location Factors (Reference: {self.reference_region})")
        print(f"{'=' * 70}")

 # dataclass
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df[price_col] = pd.to_numeric(df[price_col], errors='coerce')

 # missingvalue
        df = df.dropna(subset=['timestamp', 'region', price_col])

        print(f"\nData preparation:")
        print(f"  Total rows: {len(df):,}")
        print(f"  Unique timestamps: {df['timestamp'].nunique():,}")
        print(f"  Unique regions: {df['region'].nunique()}")

 # duplicate (timestamp, region) 
        duplicates = df.duplicated(subset=['timestamp', 'region'], keep=False)
        n_duplicates = duplicates.sum()

        if n_duplicates > 0:
            print(f"\n⚠️  Found {n_duplicates} duplicate (timestamp, region) combinations")

 # duplicate
            dup_examples = df[duplicates].sort_values(['timestamp', 'region']).head(20)
            print(f"\nDuplicate examples (first 20 rows):")
            print(dup_examples[['timestamp', 'region', price_col]].to_string(index=False))

 # duplicate (timestamp, region)avg
            print(f"\nHandling strategy: average duplicate rows")
            df = df.groupby(['timestamp', 'region'], as_index=False)[price_col].mean()
            print(f"Data size after deduplication: {len(df):,} rows")

 # 
        final_duplicates = df.duplicated(subset=['timestamp', 'region']).sum()
        if final_duplicates > 0:
            print(f"\n❌ Error: still have {final_duplicates} duplicates after deduplication")
            raise ValueError(f"Cannot resolve duplicate (timestamp, region) combinations")

 # Pivotdata
        print(f"\nPerforming pivot operation...")
        try:
            df_pivot = df.pivot(index="timestamp", columns="region", values=price_col)
            print(f"  Pivot successful: {df_pivot.shape}")

 # hasmissingvalue rows
            before_dropna = len(df_pivot)
            df_pivot = df_pivot.dropna()
            after_dropna = len(df_pivot)

            if before_dropna != after_dropna:
                print(f"  Removed {before_dropna - after_dropna} rows with missing values")

 print(f" finaldata: {df_pivot.shape} ({len(df_pivot):,} )")

        except Exception as e:
 print(f"\n❌ Pivotfailed: {e}")
 print(f"\n:")
            print(f"  DataFrame shape: {df.shape}")
            print(f"  Columns: {df.columns.tolist()}")
 print(f" timestamp: {df['timestamp'].nunique()}")
 print(f" region: {df['region'].nunique()}")
 print(f" pivot shape: ({df['timestamp'].nunique()}, {df['region'].nunique()})")
            raise

        if self.reference_region not in df_pivot.columns:
            raise ValueError(f"Reference region {self.reference_region} not found in data")

        X_ref = df_pivot[self.reference_region].values.reshape(-1, 1)

 print(f"\nstartestimate:")
        for region in regions:
            if region == self.reference_region:
                self.location_factors[region] = 1.0
                self.estimation_stats[region] = {
                    'coefficient': 1.0,
                    'r_squared': 1.0,
                    'intercept': 0.0,
                    'n_samples': len(df_pivot)
                }
                continue

            if region not in df_pivot.columns:
                print(f"[WARN] Region {region} not found in data, skipping")
                continue

            y_target = df_pivot[region].values

 # 
            from sklearn.linear_model import LinearRegression
            model = LinearRegression()
            model.fit(X_ref, y_target)

            location_factor = float(model.coef_[0])
            intercept = float(model.intercept_)

 # computeR²
            y_pred = model.predict(X_ref)
            r_squared = 1 - (np.sum((y_target - y_pred) ** 2) / np.sum((y_target - y_target.mean()) ** 2))

 # 
            correlation = np.corrcoef(X_ref.flatten(), y_target)[0, 1]

            self.location_factors[region] = location_factor
            self.estimation_stats[region] = {
                'coefficient': location_factor,
                'intercept': intercept,
                'r_squared': float(r_squared),
                'correlation': float(correlation),
                'n_samples': len(df_pivot),
                'mean_price': float(y_target.mean()),
                'std_price': float(y_target.std())
            }

            print(f"  {region:5s}: LF={location_factor:.4f} | R²={r_squared:.4f} | "
                  f"Corr={correlation:.4f} | Intercept={intercept:.2f}")

        return self.location_factors

    def visualize(self, df, regions, price_col, out_dir):
 """canlocation factorsprice"""

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

 # data - duplicate
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
        df = df.dropna(subset=['timestamp', 'region', price_col])

 # duplicate (timestamp, region)
        duplicates = df.duplicated(subset=['timestamp', 'region'], keep=False)
        if duplicates.sum() > 0:
 print(f"\n[Visualize] {duplicates.sum()} rowsduplicatedata...")
            df = df.groupby(['timestamp', 'region'], as_index=False)[price_col].mean()

        # Pivot
        try:
            df_pivot = df.pivot(index="timestamp", columns="region", values=price_col)
            df_pivot = df_pivot.dropna()
        except Exception as e:
 print(f"\n[ERROR] Visualize pivotfailed: {e}")
            print(
 f": shape={df.shape}, unique_ts={df['timestamp'].nunique()}, unique_regions={df['region'].nunique()}")
 # pivotfailedcan
 print(f"can...")
            return

 # 
        n_targets = len(regions) - 1
        n_cols = 2
        n_rows = (n_targets + 1) // 2

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
        axes = axes.flatten() if n_targets > 1 else [axes]

        X_ref = df_pivot[self.reference_region].values

        idx = 0
        for region in regions:
            if region == self.reference_region:
                continue

            if region not in df_pivot.columns:
                continue

            ax = axes[idx]
            y_target = df_pivot[region].values

 # 
            ax.scatter(X_ref, y_target, alpha=0.3, s=10, label='Actual')

 # 
            lf = self.location_factors[region]
            intercept = self.estimation_stats[region]['intercept']
            r_squared = self.estimation_stats[region]['r_squared']

            x_line = np.array([X_ref.min(), X_ref.max()])
            y_line = lf * x_line + intercept
            ax.plot(x_line, y_line, 'r-', linewidth=2,
                    label=f'LF={lf:.4f}, R²={r_squared:.3f}')

 # 1:1
            ax.plot(x_line, x_line, 'k--', linewidth=1, alpha=0.5, label='1:1 Reference')

            ax.set_xlabel(f'{self.reference_region} Price (NZ$/MWh)', fontsize=10)
            ax.set_ylabel(f'{region} Price (NZ$/MWh)', fontsize=10)
            ax.set_title(f'{region} vs {self.reference_region}', fontsize=11)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

            idx += 1

 # 
        for i in range(idx, len(axes)):
            axes[i].axis('off')

        plt.tight_layout()
        plt.savefig(out_dir / "location_factors_regression.png", dpi=160)
        plt.close()
        print(f"\n[PLOT] location_factors_regression.png")

 # savestats
        stats_df = pd.DataFrame(self.estimation_stats).T
        stats_df.to_csv(out_dir / "location_factors_stats.csv")
        print(f"[SAVE] location_factors_stats.csv")

 # saveJSON
        with open(out_dir / "location_factors.json", 'w') as f:
            json.dump(self.location_factors, f, indent=2)
        print(f"[SAVE] location_factors.json")

 # canLocation Factors
        self._plot_location_factors_bar(out_dir)

    def _plot_location_factors_bar(self, out_dir):
 """location factors"""

        regions = list(self.location_factors.keys())
        factors = [self.location_factors[r] for r in regions]

        plt.figure(figsize=(10, 6))
        bars = plt.bar(regions, factors, color='steelblue', alpha=0.7, edgecolor='black')
        plt.axhline(y=1.0, color='red', linestyle='--', linewidth=1.5,
                    label=f'{self.reference_region} (Reference)')

        for bar, region in zip(bars, regions):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{self.location_factors[region]:.4f}',
                     ha='center', va='bottom', fontsize=10, fontweight='bold')

        plt.ylabel('Location Factor', fontsize=12)
        plt.xlabel('Region', fontsize=12)
        plt.title(f'Estimated Location Factors (Ref: {self.reference_region})', fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig(out_dir / "location_factors_bar.png", dpi=160)
        plt.close()
        print(f"[PLOT] location_factors_bar.png")


# ========================================================================================
# PART 2: Utils
# ========================================================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(x, device):
    return x.to(device) if torch.is_tensor(x) else torch.tensor(x, device=device)


# ========================================================================================
# PART 3: Data Preparation
# ========================================================================================

def load_and_prepare_data(
        csv_path,
        regions=["CNI", "UNI", "LNI", "USI", "LSI"],
        reference_region="CNI",
        target_col="price_NZ$/MWh",
        forecast_col="tft_pred",
        train_end="2022-12-31",
        val_end="2023-12-31",
        test_end="2024-12-31",
        estimate_location_factors=True,
        out_dir="./output"
):
    """
 data
    """

    print(f"\n{'=' * 70}")
    print("STEP 1: Loading and Preprocessing Data")
    print(f"{'=' * 70}")

    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    required = {"region", "timestamp", target_col}
    if not required.issubset(set(df.columns)):
        missing = required - set(df.columns)
        raise ValueError(f"Missing required columns: {missing}")

    df = df[df["region"].isin(regions)].copy()
    if df.empty:
        raise ValueError(f"No data for regions {regions}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values(["timestamp", "region"]).reset_index(drop=True)

    if (forecast_col is None) or (forecast_col not in df.columns):
 print(f"[WARN] forecast_col '{forecast_col}' notinto '{target_col}'")
        forecast_col = target_col

    df["price_forecast"] = pd.to_numeric(df[forecast_col], errors="coerce")
    df["price_real"] = pd.to_numeric(df[target_col], errors="coerce")

 # ismindatatohours
    if df["timestamp"].dt.minute.any():
        df["timestamp"] = df["timestamp"].dt.floor("h")
        df = df.groupby(["timestamp", "region"], as_index=False).agg({
            "price_forecast": "mean",
            "price_real": "mean"
        })

 # estimateLocation Factors
    location_factors = None
    if estimate_location_factors:
        print(f"\n{'=' * 70}")
        print("STEP 2: Estimating Location Factors")
        print(f"{'=' * 70}")

        estimator = LocationFactorEstimator(reference_region=reference_region)
        location_factors = estimator.fit(df, regions, price_col="price_real")

 # can
        estimator.visualize(df, regions, "price_real", out_dir)
    else:
 # valueas1.0
        location_factors = {r: 1.0 for r in regions}
        print(f"\n[INFO] Using default location factors (all 1.0)")

    # Pivot to wide format
    # Pivot to wide format
    print(f"\n{'=' * 70}")
    print("STEP 3: Creating Wide Format DataFrame")
    print(f"{'=' * 70}")

 # hasduplicateincan
    duplicates = df.duplicated(subset=['timestamp', 'region'], keep=False)
    if duplicates.sum() > 0:
 print(f"\n[WARN] Pivot {duplicates.sum()} rowsduplicate rowsfinal...")
        df = df.groupby(['timestamp', 'region'], as_index=False).agg({
            'price_forecast': 'mean',
            'price_real': 'mean'
        })
 print(f"finaldata: {len(df):,} rows")

    try:
        df_forecast = df.pivot(index="timestamp", columns="region", values="price_forecast")
        df_real = df.pivot(index="timestamp", columns="region", values="price_real")
    except Exception as e:
 print(f"\n[ERROR] Pivotfailed: {e}")
 print(f":")
        print(f"  shape: {df.shape}")
        print(f"  unique timestamp: {df['timestamp'].nunique()}")
        print(f"  unique region: {df['region'].nunique()}")
 print(f" hasduplicate: {df.duplicated(subset=['timestamp', 'region']).sum()}")
        raise

    df_forecast.columns = [f"{col}_forecast" for col in df_forecast.columns]
    df_real.columns = [f"{col}_real" for col in df_real.columns]

    df_wide = pd.concat([df_forecast, df_real], axis=1).reset_index()

 # value
    for col in df_wide.columns:
        if col != "timestamp":
            df_wide[col] = df_wide[col].interpolate(limit_direction="both").ffill().bfill()

    df_wide = df_wide.dropna()

 # avg
    for region in regions:
        col_real = f"{region}_real"
        if col_real in df_wide.columns:
            df_wide[f"{region}_ma24"] = df_wide[col_real].rolling(window=24, min_periods=1).mean()
            df_wide[f"{region}_change"] = df_wide[col_real].pct_change().fillna(0)

    # Data split
    train_end = pd.to_datetime(train_end)
    val_end = pd.to_datetime(val_end)
    test_end = pd.to_datetime(test_end)

    m_tr = df_wide["timestamp"] <= train_end
    m_va = (df_wide["timestamp"] > train_end) & (df_wide["timestamp"] <= val_end)
    m_te = (df_wide["timestamp"] > val_end) & (df_wide["timestamp"] <= test_end)

    df_tr = df_wide[m_tr].copy()
    df_va = df_wide[m_va].copy()
    df_te = df_wide[m_te].copy()

    print(f"\n[DATA SPLIT]")
    print(f"  Total:      {len(df_wide):,} hours")
    print(f"  Training:   {len(df_tr):,} hours ({len(df_tr) // 24:,} days)")
    print(f"  Validation: {len(df_va):,} hours ({len(df_va) // 24:,} days)")
    print(f"  Test:       {len(df_te):,} hours ({len(df_te) // 24:,} days)")

    return df_wide, df_tr, df_va, df_te, regions, location_factors


# ========================================================================================
# PART 4: Feature Engineering with Location Factors
# ========================================================================================

class FeatureEngineer:
 """featurelocation factors"""

    def __init__(self, regions, location_factors, control_region="CNI"):
        self.regions = regions
        self.location_factors = location_factors
        self.control_region = control_region
        self.price_history = {r: deque(maxlen=24) for r in regions}

    def reset_history(self):
        for r in self.regions:
            self.price_history[r].clear()

    def update_history(self, prices_dict):
        for r, p in prices_dict.items():
            self.price_history[r].append(p)

    def compute_price_diff_features(self, prices):
        """
 computefeaturelocation factor

 feature
        1. raw_diff = target_price - reference_price
 2. adjusted_price = target_price / location_factor (toreference)
        3. adjusted_diff = adjusted_price - reference_price
        4. arbitrage_signal = adjusted_diff / reference_price
        """
        features = []
        ref_price = prices[self.control_region]

        for region in self.regions:
            if region == self.control_region:
                continue

            target_price = prices[region]
            lf = self.location_factors.get(region, 1.0)

 # 1. raw
            raw_diff = target_price - ref_price

 # 2. Location factor pricenormalizetoreference
 # LF=0.95targetref5%
 # adjusted_price = target / LF canas"targettoref price"
            adjusted_price = target_price / (lf + 1e-8)

 # 3. 
            adjusted_diff = adjusted_price - ref_price

 # 4. arbitragenormalize
 # valuetargetnot
 # valuetargethasarbitrage
            arbitrage_signal = adjusted_diff / (ref_price + 1e-6)

            features.extend([raw_diff, adjusted_diff, arbitrage_signal])

        return features

    def compute_statistical_features(self, prices):
 """statsfeature"""
        price_values = [prices[r] for r in self.regions]

        features = [
            np.mean(price_values),
            np.std(price_values),
            np.max(price_values),
            np.min(price_values),
            np.max(price_values) - np.min(price_values),
            np.median(price_values),
        ]

 # regionprice 
        control_price = prices[self.control_region]
        percentile = sum(1 for p in price_values if p <= control_price) / len(price_values)
        features.append(percentile)

        return features

    def compute_temporal_features(self, prices, ma_prices=None, changes=None):
 """feature"""
        features = []

 # price
        if ma_prices is not None:
            for region in self.regions:
                trend = (prices[region] - ma_prices[region]) / (ma_prices[region] + 1e-6)
                features.append(trend)

 # price
        if changes is not None:
            for region in self.regions:
                features.append(changes[region])

 # stats
        for region in self.regions:
            if len(self.price_history[region]) > 0:
                hist = list(self.price_history[region])
                hist_mean = np.mean(hist)
                hist_std = np.std(hist) if len(hist) > 1 else 0
                current_z_score = (prices[region] - hist_mean) / (hist_std + 1e-6)
                features.append(current_z_score)
            else:
                features.append(0.0)

        return features


# ========================================================================================
# PART 5: Enhanced Environment
# ========================================================================================

class EnhancedBatteryEnv:
 """location factors """

    def __init__(self, df, regions, location_factors, control_region="CNI",
                 capacity_mwh=2.0, pmax_mw=1.0, eta_c=0.95, eta_d=0.95,
                 use_cycle_limit=False, max_daily_cycles=1.1,
                 use_enhanced_features=True):

        self.df = df.copy().sort_values("timestamp").reset_index(drop=True)
        self.regions = regions
        self.location_factors = location_factors
        self.control_region = control_region
        self.capacity = capacity_mwh
        self.pmax = pmax_mw
        self.eta_c = eta_c
        self.eta_d = eta_d
        self.use_cycle_limit = use_cycle_limit
        self.max_daily_cycles = max_daily_cycles
        self.use_enhanced_features = use_enhanced_features

 # feature
        self.feat_eng = FeatureEngineer(regions, location_factors, control_region)

 # cols
        self.price_forecast_cols = [f"{r}_forecast" for r in regions]
        self.price_real_cols = [f"{r}_real" for r in regions]
        self.ma_cols = [f"{r}_ma24" for r in regions]
        self.change_cols = [f"{r}_change" for r in regions]

 # val cols
        for col in self.price_forecast_cols + self.price_real_cols:
            if col not in self.df.columns:
                raise ValueError(f"Missing column: {col}")

 # 
        self.df["date"] = pd.to_datetime(self.df["timestamp"]).dt.date
        self.day_indices = {}
        total_days = self.df["date"].nunique()
        kept = 0

        for d, grp in self.df.groupby("date", sort=True):
            start = pd.Timestamp(d)
            expected = pd.date_range(start, start + pd.Timedelta(hours=23), freq="h")

            if not expected.isin(grp["timestamp"].values).all():
                continue

            g = grp[["timestamp"]].copy()
            g["pos"] = g.index
            pos_map = pd.Series(g["pos"].values, index=g["timestamp"].values)
            idxs = pos_map.loc[expected].tolist()

            if len(idxs) != 24 or not all(np.diff(idxs) > 0):
                continue

            day_slice = self.df.iloc[idxs]
            all_valid = all(np.isfinite(day_slice[col]).all()
                            for col in self.price_forecast_cols + self.price_real_cols)

            if not all_valid:
                continue

            self.day_indices[d] = idxs
            kept += 1

        self.valid_days = sorted(self.day_indices.keys())
        if not self.valid_days:
            raise ValueError(f"No valid days")

        print(f"\n[ENV] Enhanced Battery Environment")
        print(f"      Control Region: {control_region}")
        print(f"      Valid Days: {kept}/{total_days}")
        print(f"      Location Factors: {location_factors}")

        self.actions = np.array([-self.pmax, 0.0, +self.pmax], dtype=np.float32)

 # computedim
        self._compute_state_dim()
        self.reset()

    def _compute_state_dim(self):
 """computedim"""
        dim = 4  # hour, dow, month, soc
 dim += len(self.regions) # price

        if self.use_enhanced_features:
 dim += (len(self.regions) - 1) * 3 # feature
 dim += 7 # statsfeature
 dim += len(self.regions) * 3 # feature

        self.state_dim = dim
        print(f"[STATE] Dimension: {self.state_dim}")

    def reset(self, day=None):
        if day is None:
            self.cur_day = random.choice(self.valid_days)
        else:
            if day not in self.day_indices:
                raise ValueError(f"Day {day} not in valid_days")
            self.cur_day = day

        idxs = self.day_indices[self.cur_day]
        self.slice_df = self.df.iloc[idxs].reset_index(drop=True)
        self.soc = 0.5
        self.cycles = 0.0
        self.t = 0

        self.feat_eng.reset_history()
        return self._state()

    def _state(self):
 """vector"""
        row = self.slice_df.iloc[self.t]

        # Time features
        hour = int(pd.to_datetime(row["timestamp"]).hour)
        dow = int(pd.to_datetime(row["timestamp"]).dayofweek)
        month = int(pd.to_datetime(row["timestamp"]).month)

 # pricefeature
        prices = {}
        for i, col in enumerate(self.price_forecast_cols):
            region = self.regions[i]
            p = float(row[col])
            if not np.isfinite(p):
                p = float(self.slice_df[col].median())
            prices[region] = p

        state = [hour, dow, month, self.soc]
        state.extend([prices[r] for r in self.regions])

 # feature
        if self.use_enhanced_features:
            price_diff_feats = self.feat_eng.compute_price_diff_features(prices)
            state.extend(price_diff_feats)

            stat_feats = self.feat_eng.compute_statistical_features(prices)
            state.extend(stat_feats)

            ma_prices = {}
            changes = {}
            for i, region in enumerate(self.regions):
                ma_col = self.ma_cols[i]
                change_col = self.change_cols[i]
                ma_prices[region] = float(row.get(ma_col, prices[region]))
                changes[region] = float(row.get(change_col, 0.0))

            temporal_feats = self.feat_eng.compute_temporal_features(prices, ma_prices, changes)
            state.extend(temporal_feats)

            self.feat_eng.update_history(prices)

        return np.array(state, dtype=np.float32)

    def _clip_action(self, raw_power):
        if self.soc <= 0.0 and raw_power < 0:
            raw_power = 0.0
        if self.soc >= 1.0 and raw_power > 0:
            raw_power = 0.0
        if self.use_cycle_limit and (self.cycles >= self.max_daily_cycles) and (raw_power < 0):
            raw_power = 0.0
        return float(np.clip(raw_power, -self.pmax, self.pmax))

    def step(self, a_idx):
        raw_power = float(self.actions[int(a_idx)])
        power = self._clip_action(raw_power)

        if power >= 0:
            delta = (power * self.eta_c) / self.capacity
        else:
            delta = (power / self.eta_d) / self.capacity

        next_soc = np.clip(self.soc + delta, 0.0, 1.0)
        discharged_mwh = max(-power, 0.0) * 1.0
        self.cycles += discharged_mwh / self.capacity

 # regionprice
        control_price_col = f"{self.control_region}_real"
        pr = float(self.slice_df.iloc[self.t][control_price_col])
        if not np.isfinite(pr):
            pr = float(self.slice_df[control_price_col].median())

        reward = -(power * pr)

        self.soc = next_soc
        self.t += 1
        done = (self.t >= 24)

        info = {"power": power, "price": pr, "soc": self.soc}

        return (self._state() if not done else None), reward, done, info


# ========================================================================================
# PART 6: Replay Buffer
# ========================================================================================

class Replay:
    def __init__(self, capacity=int(1e6)):
        self.capacity = capacity
        self.buf = []
        self.pos = 0

    def push(self, s, a, r, ns, d):
        if len(self.buf) < self.capacity:
            self.buf.append(None)
        self.buf[self.pos] = (s, a, r, ns, d)
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch):
        idx = np.random.choice(len(self.buf), size=batch, replace=False)
        s, a, r, ns, d = zip(*[self.buf[i] for i in idx])
        return (np.stack(s).astype(np.float32),
                np.array(a, dtype=np.int64),
                np.array(r, dtype=np.float32),
                np.stack([x for x in ns]).astype(np.float32),
                np.array(d, dtype=np.float32))

    def __len__(self):
        return len(self.buf)


# ========================================================================================
# PART 7: Attention Mechanism
# ========================================================================================

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_linear = nn.Linear(embed_dim, embed_dim)
        self.k_linear = nn.Linear(embed_dim, embed_dim)
        self.v_linear = nn.Linear(embed_dim, embed_dim)
        self.out_linear = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        Q = self.q_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)

        out = self.out_linear(context)

        return out, attn_weights


class RegionPriceAttention(nn.Module):
    def __init__(self, num_regions, price_feat_dim, hidden_dim=64, num_heads=4):
        super().__init__()
        self.num_regions = num_regions
        self.price_feat_dim = price_feat_dim

        self.price_embedding = nn.Linear(price_feat_dim, hidden_dim)
        self.attention = MultiHeadAttention(hidden_dim, num_heads)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, price_features):
        embedded = self.price_embedding(price_features)
        attended, attn_weights = self.attention(embedded)
        attended = self.layer_norm(attended + embedded)
        pooled = torch.mean(attended, dim=1)
        out = self.output_proj(pooled)

        return out, attn_weights


# ========================================================================================
# PART 8: DSAC Networks
# ========================================================================================

class AttentionActor(nn.Module):
    def __init__(self, state_dim, num_regions=5, price_feat_dim=1,
                 hidden=(256, 128), n_actions=3, use_attention=True):
        super().__init__()
        self.state_dim = state_dim
        self.num_regions = num_regions
        self.use_attention = use_attention

        if use_attention:
            self.region_attention = RegionPriceAttention(num_regions, price_feat_dim, 64, 4)
            self.other_feat_dim = state_dim - 4 - num_regions
            combined_dim = 64 + 4 + self.other_feat_dim
            self.fc1 = nn.Linear(combined_dim, hidden[0])
        else:
            self.fc1 = nn.Linear(state_dim, hidden[0])

        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc3 = nn.Linear(hidden[1], n_actions)
        self.relu = nn.ReLU()

    def forward(self, s):
        attn_weights = None

        if self.use_attention:
            time_soc = s[:, :4]
            prices = s[:, 4:4 + self.num_regions]
            other_feats = s[:, 4 + self.num_regions:]

            price_features = prices.unsqueeze(-1)
            attended, attn_weights = self.region_attention(price_features)

            combined = torch.cat([time_soc, attended, other_feats], dim=1)
            x = self.relu(self.fc1(combined))
        else:
            x = self.relu(self.fc1(s))

        x = self.relu(self.fc2(x))
        logits = self.fc3(x)

        logp = F.log_softmax(logits, dim=-1)
        probs = torch.exp(logp)

        return probs, logp, attn_weights


class AttentionDistCritic(nn.Module):
    def __init__(self, state_dim, num_regions=5, price_feat_dim=1,
                 hidden=(256, 128), n_actions=3, n_atoms=11, use_attention=True):
        super().__init__()
        self.n_actions = n_actions
        self.n_atoms = n_atoms
        self.use_attention = use_attention
        self.num_regions = num_regions

        if use_attention:
            self.region_attention = RegionPriceAttention(num_regions, price_feat_dim, 64, 4)
            self.other_feat_dim = state_dim - 4 - num_regions
            combined_dim = 64 + 4 + self.other_feat_dim
            self.fc1 = nn.Linear(combined_dim, hidden[0])
        else:
            self.fc1 = nn.Linear(state_dim, hidden[0])

        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.head = nn.Linear(hidden[1], n_actions * n_atoms)
        self.relu = nn.ReLU()

    def forward(self, s):
        attn_weights = None

        if self.use_attention:
            time_soc = s[:, :4]
            prices = s[:, 4:4 + self.num_regions]
            other_feats = s[:, 4 + self.num_regions:]

            price_features = prices.unsqueeze(-1)
            attended, attn_weights = self.region_attention(price_features)

            combined = torch.cat([time_soc, attended, other_feats], dim=1)
            x = self.relu(self.fc1(combined))
        else:
            x = self.relu(self.fc1(s))

        x = self.relu(self.fc2(x))
        logits = self.head(x).view(-1, self.n_actions, self.n_atoms)

        logp = F.log_softmax(logits, dim=-1)
        probs = torch.exp(logp)

        return probs, logp, attn_weights


class DSACAgent:
    def __init__(self, state_dim, num_regions=5, n_actions=3, device="cpu",
                 Vmin=-5000.0, Vmax=5000.0, n_atoms=11,
                 gamma=0.9995, tau=0.1,
                 lr_actor=2e-5, lr_critic=1e-4,
                 lr_alpha=3e-4, init_alpha=1.0,
                 risk_beta=0.0, var_rho=0.1,
                 use_attention=True):

        self.device = device
        self.n_actions = n_actions
        self.n_atoms = n_atoms
        self.Vmin = Vmin
        self.Vmax = Vmax
        self.atoms = torch.linspace(Vmin, Vmax, n_atoms, device=device)
        self.delta_z = (Vmax - Vmin) / (n_atoms - 1)
        self.gamma = gamma
        self.tau = tau
        self.use_attention = use_attention

        self.actor = AttentionActor(state_dim, num_regions, n_actions=n_actions, use_attention=use_attention).to(device)
        self.critic = AttentionDistCritic(state_dim, num_regions, n_actions=n_actions, n_atoms=n_atoms,
                                          use_attention=use_attention).to(device)
        self.target_critic = AttentionDistCritic(state_dim, num_regions, n_actions=n_actions, n_atoms=n_atoms,
                                                 use_attention=use_attention).to(device)
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.log_alpha = torch.tensor(math.log(init_alpha), device=device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr_alpha)
        self.target_entropy = math.log(n_actions)

        self.risk_beta = risk_beta
        self.var_rho = var_rho

    @property
    def alpha(self):
        return torch.exp(self.log_alpha)

    def soft_update(self):
        with torch.no_grad():
            for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

    @torch.no_grad()
    def act(self, s, eps=0.0):
        s = to_device(s, self.device).unsqueeze(0).float()
        probs, _, _ = self.actor(s)
        probs = probs[0].detach().cpu().numpy()

        if (not np.isfinite(probs).all()) or (probs.sum() <= 0):
            probs = np.ones(self.n_actions, dtype=np.float32) / self.n_actions
        else:
            probs = np.clip(probs, 1e-8, 1.0)
            probs = probs / probs.sum()

        if np.random.rand() < eps:
            return np.random.randint(self.n_actions)
        return int(np.random.choice(self.n_actions, p=probs))

    def _project_distribution(self, target_atoms, target_probs):
        B, N = target_probs.shape
        Vmin, Vmax, dz = self.Vmin, self.Vmax, self.delta_z
        tz = target_atoms.clamp(Vmin, Vmax)
        b = (tz - Vmin) / dz
        l = b.floor().clamp(0, self.n_atoms - 1)
        u = b.ceil().clamp(0, self.n_atoms - 1)
        m = torch.zeros(B, self.n_atoms, device=self.device)
        for i in range(N):
            li = l[:, i].long()
            ui = u[:, i].long()
            p = target_probs[:, i]
            m.scatter_add_(1, li.unsqueeze(1), (p * (u[:, i] - b[:, i])).unsqueeze(1))
            m.scatter_add_(1, ui.unsqueeze(1), (p * (b[:, i] - l[:, i])).unsqueeze(1))
        return m + 1e-8

    def _dist_expectation(self, probs):
        return torch.sum(probs * self.atoms.view(1, 1, -1), dim=-1)

    def _dist_var_quantile(self, probs, rho):
        cdf = torch.cumsum(probs, dim=-1)
        mask = cdf >= rho
        idx = torch.argmax(mask.int(), dim=-1)
        atoms = self.atoms.view(1, 1, -1).expand_as(probs)
        var = torch.gather(atoms, -1, idx.unsqueeze(-1)).squeeze(-1)
        return var

    def update(self, batch):
        s, a, r, ns, d = batch
        s = to_device(s, self.device).float()
        a = to_device(a, self.device).long()
        r = to_device(r, self.device).float()
        ns = to_device(ns, self.device).float()
        d = to_device(d, self.device).float()

        mask = torch.isfinite(s).all(dim=1) & torch.isfinite(ns).all(dim=1) & torch.isfinite(r) & torch.isfinite(d)
        if mask.sum() == 0:
            return dict(critic_loss=0.0, actor_loss=0.0, alpha=float(self.alpha.item()))
        s, a, r, ns, d = s[mask], a[mask], r[mask], ns[mask], d[mask]

        dist_p, dist_logp, _ = self.critic(s)
        cur_probs_a = dist_p[torch.arange(s.size(0)), a]
        cur_logp_a = dist_logp[torch.arange(s.size(0)), a]

        with torch.no_grad():
            next_pi, next_logpi, _ = self.actor(ns)
            tgt_probs, _, _ = self.target_critic(ns)
            B, A, N = tgt_probs.shape
            atoms = self.atoms.view(1, 1, N).expand(B, A, N)
            a_ent = self.alpha.detach() * next_logpi.neg()
            shifted = r.view(B, 1, 1) + (1.0 - d.view(B, 1, 1)) * self.gamma * (atoms - a_ent.view(B, A, 1))

            proj_all = []
            for ai in range(A):
                proj = self._project_distribution(shifted[:, ai, :], tgt_probs[:, ai, :])
                proj_all.append(proj.unsqueeze(1))
            proj_all = torch.cat(proj_all, dim=1)

            target_dist = torch.sum(next_pi.unsqueeze(-1) * proj_all, dim=1)

        critic_loss = - torch.mean(torch.sum(target_dist.detach() * cur_logp_a, dim=-1))
        self.opt_critic.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0)
        self.opt_critic.step()

        with torch.no_grad():
            dist_probs_s, _, _ = self.critic(s)
            q_expect = self._dist_expectation(dist_probs_s)
            var_rho = self._dist_var_quantile(dist_probs_s, self.var_rho)

        pi, logpi, _ = self.actor(s)
        ent = -torch.sum(pi * logpi, dim=-1)
        exp_q = torch.sum(pi * q_expect, dim=-1)
        exp_var = torch.sum(pi * var_rho, dim=-1)
        actor_loss = torch.mean(self.alpha.detach() * ent - exp_q - self.risk_beta * exp_var)

        self.opt_actor.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
        self.opt_actor.step()

        alpha_loss = -torch.mean(self.alpha * (ent.detach() - self.target_entropy))
        self.opt_alpha.zero_grad()
        alpha_loss.backward()
        self.opt_alpha.step()

        self.soft_update()

        return dict(critic_loss=float(critic_loss.item()),
                    actor_loss=float(actor_loss.item()),
                    alpha=float(self.alpha.item()))

    def save(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'target_critic': self.target_critic.state_dict(),
            'log_alpha': self.log_alpha,
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.target_critic.load_state_dict(checkpoint['target_critic'])
        self.log_alpha = checkpoint['log_alpha']


# ========================================================================================
# PART 9: Training & Evaluation
# ========================================================================================

def evaluate(env, agent):
    days = random.sample(env.valid_days, k=min(30, len(env.valid_days)))
    profits, cycles = [], []
    for d in days:
        s = env.reset(day=d)
        done = False
        ep_profit = 0.0
        while not done:
            with torch.no_grad():
                p, _, _ = agent.actor(to_device(s, agent.device).unsqueeze(0).float())
                a = int(torch.argmax(p, dim=-1).item())
            ns, r, done, _ = env.step(a)
            ep_profit += r
            s = ns if ns is not None else s
        profits.append(ep_profit)
        cycles.append(env.cycles)
    return float(np.mean(profits)), float(np.mean(cycles))


def evaluate_detailed(env, agent, desc=""):
    profits, cycles = [], []
    for d in env.valid_days:
        s = env.reset(day=d)
        done = False
        ep_profit = 0.0
        while not done:
            with torch.no_grad():
                p, _, _ = agent.actor(to_device(s, agent.device).unsqueeze(0).float())
                a = int(torch.argmax(p, dim=-1).item())
            ns, r, done, _ = env.step(a)
            ep_profit += r
            s = ns if ns is not None else s
        profits.append(ep_profit)
        cycles.append(env.cycles)

    profits = np.array(profits)
    cycles = np.array(cycles)

    results = {
        'avg_profit': float(np.mean(profits)),
        'std_profit': float(np.std(profits)),
        'avg_cycles': float(np.mean(cycles)),
        'proportional': float(np.mean(profits / np.maximum(cycles, 1e-6))),
        'min_profit': float(np.min(profits)),
        'max_profit': float(np.max(profits)),
    }

    if desc:
        print(f"\n[{desc}]")
        print(f"  Avg Profit: {results['avg_profit']:.2f} ± {results['std_profit']:.2f} NZ$/day")
        print(f"  Avg Cycles: {results['avg_cycles']:.3f}")
        print(f"  Proportional: {results['proportional']:.2f} NZ$/cycle")

    return results


def train_agent(df_train, df_val, df_test, regions, location_factors, out_dir,
                control_region="CNI", use_enhanced_features=True, use_attention=True,
                episodes=3000, warmup_steps=2000, batch_size=16384,
                gamma=0.9995, tau=0.1, n_atoms=11, Vmin=-5000, Vmax=5000,
                lr_actor=2e-5, lr_critic=1e-4, lr_alpha=3e-4, init_alpha=1.0,
                risk_beta=0.0, var_rho=0.1,
                capacity_mwh=2.0, pmax_mw=1.0, eta_c=0.95, eta_d=0.95,
                device="cpu", seed=42):
    set_seed(seed)
    device = torch.device(device)

    print(f"\n{'=' * 70}")
    print("STEP 4: Creating Environments")
    print(f"{'=' * 70}")

    env_tr = EnhancedBatteryEnv(df_train, regions, location_factors, control_region,
                                capacity_mwh, pmax_mw, eta_c, eta_d, False, 1.1, use_enhanced_features)
    env_va = EnhancedBatteryEnv(df_val, regions, location_factors, control_region,
                                capacity_mwh, pmax_mw, eta_c, eta_d, False, 1.1, use_enhanced_features)
    env_te = EnhancedBatteryEnv(df_test, regions, location_factors, control_region,
                                capacity_mwh, pmax_mw, eta_c, eta_d, False, 1.1, use_enhanced_features)

    state_dim = env_tr.state_dim

    print(f"\n{'=' * 70}")
    print("STEP 5: Initializing DSAC Agent")
    print(f"{'=' * 70}")
    print(f"  State Dimension: {state_dim}")
    print(f"  Enhanced Features: {use_enhanced_features}")
    print(f"  Attention Mechanism: {use_attention}")
    print(f"  Risk Beta: {risk_beta}")

    agent = DSACAgent(state_dim, len(regions), 3, device, Vmin, Vmax, n_atoms,
                      gamma, tau, lr_actor, lr_critic, lr_alpha, init_alpha,
                      risk_beta, var_rho, use_attention)

    buffer = Replay(capacity=int(1e6))

    print(f"\n{'=' * 70}")
    print("STEP 6: Training")
    print(f"{'=' * 70}")

    daily_profit_hist = []
    val_profit_hist = []

    # Warmup
    print("[Warmup...]")
    while len(buffer) < warmup_steps:
        s = env_tr.reset()
        done = False
        while not done:
            a = np.random.randint(3)
            ns, r, done, _ = env_tr.step(a)
            buffer.push(s, a, r, (np.zeros_like(s) if ns is None else ns), float(done))
            s = ns if ns is not None else s

    # Training
    for ep in range(1, episodes + 1):
        s = env_tr.reset()
        done = False
        ep_profit = 0.0
        while not done:
            a = agent.act(s, eps=0.0)
            ns, r, done, _ = env_tr.step(a)
            buffer.push(s, a, r, (np.zeros_like(s) if ns is None else ns), float(done))
            s = ns if ns is not None else s
            ep_profit += r

            if len(buffer) >= batch_size:
                batch = buffer.sample(batch_size)
                agent.update(batch)

        daily_profit_hist.append(ep_profit)

        if ep % 50 == 0:
            vp, vc = evaluate(env_va, agent)
            val_profit_hist.append((ep, vp))
            ma = np.mean(daily_profit_hist[-50:])
            print(f"Ep {ep:4d}/{episodes} | Train: {ma:7.1f} | Val: {vp:7.1f} | α: {agent.alpha.item():.3f}")

    # Test
    print(f"\n{'=' * 70}")
    print("STEP 7: Final Evaluation")
    print(f"{'=' * 70}")

    test_results = evaluate_detailed(env_te, agent, desc="Test Results")

    # Save
    model_path = Path(out_dir) / "agent_final.pt"
    agent.save(model_path)
    print(f"\n[SAVED] {model_path}")

    return agent, test_results


# ========================================================================================
# PART 10: Main
# ========================================================================================

def main():
    ap = argparse.ArgumentParser(description="Integrated DSAC with Location Factors")
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--regions", type=str, default="CNI,UNI,LNI,USI,LSI")
    ap.add_argument("--control_region", default="CNI", help="Reference region (has battery)")
    ap.add_argument("--target_col", default="price_NZ$/MWh")
    ap.add_argument("--forecast_col", default="tft_pred")
    ap.add_argument("--train_end", default="2022-12-31")
    ap.add_argument("--val_end", default="2023-12-31")
    ap.add_argument("--test_end", default="2024-12-31")
    ap.add_argument("--outdir", required=True)

    # Location factor estimation
    ap.add_argument("--estimate_location_factors", action="store_true", default=True)
    ap.add_argument("--no_estimate_location_factors", dest="estimate_location_factors", action="store_false")

    # Feature flags
    ap.add_argument("--use_enhanced_features", action="store_true", default=True)
    ap.add_argument("--use_attention", action="store_true", default=True)
    ap.add_argument("--no_enhanced_features", dest="use_enhanced_features", action="store_false")
    ap.add_argument("--no_attention", dest="use_attention", action="store_false")

    # Battery params
    ap.add_argument("--capacity_mwh", type=float, default=2.0)
    ap.add_argument("--pmax_mw", type=float, default=1.0)
    ap.add_argument("--eta_c", type=float, default=0.95)
    ap.add_argument("--eta_d", type=float, default=0.95)

    # Training params
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--warmup_steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=16384)
    ap.add_argument("--gamma", type=float, default=0.9995)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--n_atoms", type=int, default=11)
    ap.add_argument("--Vmin", type=float, default=-5000)
    ap.add_argument("--Vmax", type=float, default=5000)
    ap.add_argument("--lr_actor", type=float, default=2e-5)
    ap.add_argument("--lr_critic", type=float, default=1e-4)
    ap.add_argument("--lr_alpha", type=float, default=3e-4)
    ap.add_argument("--init_alpha", type=float, default=1.0)
    ap.add_argument("--var_rho", type=float, default=0.1)
    ap.add_argument("--risk_beta", type=float, default=0.0)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", action="store_true")

    args = ap.parse_args()

    device = "cuda" if args.gpu and torch.cuda.is_available() else "cpu"
    print(f"\n{'=' * 70}")
    print("NZ DSAC with Integrated Location Factors")
    print(f"{'=' * 70}")
    print(f"Device: {device} | PyTorch: {torch.__version__}")

    regions = [r.strip() for r in args.regions.split(',')]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load and prepare data (includes location factor estimation)
    df_all, df_tr, df_va, df_te, regions, location_factors = load_and_prepare_data(
        args.input_csv, regions, args.control_region, args.target_col, args.forecast_col,
        args.train_end, args.val_end, args.test_end,
        estimate_location_factors=args.estimate_location_factors,
        out_dir=outdir
    )

    # Train agent
    agent, test_results = train_agent(
        df_tr, df_va, df_te, regions, location_factors, outdir,
        control_region=args.control_region,
        use_enhanced_features=args.use_enhanced_features,
        use_attention=args.use_attention,
        episodes=args.episodes,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        gamma=args.gamma, tau=args.tau, n_atoms=args.n_atoms,
        Vmin=args.Vmin, Vmax=args.Vmax,
        lr_actor=args.lr_actor, lr_critic=args.lr_critic,
        lr_alpha=args.lr_alpha, init_alpha=args.init_alpha,
        risk_beta=args.risk_beta, var_rho=args.var_rho,
        capacity_mwh=args.capacity_mwh, pmax_mw=args.pmax_mw,
        eta_c=args.eta_c, eta_d=args.eta_d,
        device=device, seed=args.seed
    )

    # Save final results
    results_df = pd.DataFrame([{
        'Control_Region': args.control_region,
        'Location_Factors': 'Estimated' if args.estimate_location_factors else 'Default',
        'Enhanced_Features': args.use_enhanced_features,
        'Attention': args.use_attention,
        'Risk_Beta': args.risk_beta,
        'Avg_Profit': f"{test_results['avg_profit']:.2f}",
        'Std_Profit': f"{test_results['std_profit']:.2f}",
        'Avg_Cycles': f"{test_results['avg_cycles']:.3f}",
        'Proportional': f"{test_results['proportional']:.2f}",
    }])

    results_df.to_csv(outdir / "final_results.csv", index=False)
    print(f"\n[SAVED] final_results.csv")
    print("\n" + results_df.to_string(index=False))

    print(f"\n{'=' * 70}")
    print("✓ Training Complete!")
    print(f"{'=' * 70}")
    print(f"Output Directory: {outdir.absolute()}")
    print("\nGenerated Files:")
    print("  • location_factors.json - Estimated location factors")
    print("  • location_factors_stats.csv - Detailed statistics")
    print("  • location_factors_regression.png - Regression plots")
    print("  • location_factors_bar.png - Bar chart")
    print("  • agent_final.pt - Trained model")
    print("  • final_results.csv - Test results")


if __name__ == "__main__":
    main()