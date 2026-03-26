# nz_feature_engineering_and_baselines.py
# 
# - sklearn rmse_safe() mean_squared_error(..., squared=False) 
# - price colsPrice_NZ$/MWh / price_NZ$/MWh
# - /feature DataFrame 
# - canconfiglag_hours / roll_hours in main() can rows

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------
# Utils
# --------------------------
def rmse_safe(y_true, y_pred):
 """ sklearn RMSE compute squared=False"""
    try:
        return float(mean_squared_error(y_true, y_pred, squared=False))
    except TypeError:
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
 # 
    denom[denom == 0] = 1e-12
    return float(np.mean(np.abs(y_pred - y_true) / denom))

def unify_price_col(df: pd.DataFrame, desired="price_NZ$/MWh") -> pd.DataFrame:
 """price cols desired Price_NZ$/MWh orsize"""
    name = None
    for c in df.columns:
        if c.lower() == "price_nz$/mwh":
            name = c
            break
    if name is None:
 # toprice cols
        return df
    if name != desired:
        df = df.rename(columns={name: desired})
    return df

def pick_value_columns(df: pd.DataFrame, target_col: str) -> list:
 """/ value cols cols cols"""
    drop_keys = {"region", "timestamp", "date", target_col}
    cand = [c for c in df.columns if c not in drop_keys]
 # value cols
    nums = set(df.select_dtypes(include=["number"]).columns)
    cand = [c for c in cand if c in nums]
    return cand

# --------------------------
# Feature engineering
# --------------------------
def add_lags_rolls(
    df: pd.DataFrame,
    group_cols: list,
    ts_col: str,
    value_cols: list,
    lag_hours: list,
    roll_hours: list,
) -> pd.DataFrame:
    """
 andstatsfeature cols insert 
 - asin transform shift(1)
    """
    d = df.sort_values(group_cols + [ts_col]).copy()

 # in value cols
    num_cols = set(d.select_dtypes(include=["number"]).columns)
    value_cols = [c for c in value_cols if c in num_cols]

    g = d.groupby(group_cols, observed=True)

    lag_frames = []
    for L in lag_hours:
        shifted = g[value_cols].shift(L)
        shifted.columns = [f"{c}_lag{L}h" for c in value_cols]
        lag_frames.append(shifted)

    roll_frames = []
    for W in roll_hours:
 base = g[value_cols].shift(1) # 1 hourscurrentvalue
        rmean = base.rolling(window=W, min_periods=max(2, W // 4)).mean()
        rstd  = base.rolling(window=W, min_periods=max(2, W // 4)).std()
        rmean.columns = [f"{c}_roll{W}h_mean" for c in value_cols]
        rstd.columns  = [f"{c}_roll{W}h_std"  for c in value_cols]
        roll_frames.extend([rmean, rstd])

    new_feats = []
    if lag_frames:
        new_feats.append(pd.concat(lag_frames, axis=1))
    if roll_frames:
        new_feats.append(pd.concat(roll_frames, axis=1))
    if new_feats:
        feats = pd.concat(new_feats, axis=1)
        d = pd.concat([d, feats], axis=1)

 # 
    return d.copy()

# --------------------------
# Model training / evaluation
# --------------------------
def split_by_time(df: pd.DataFrame, train_end: str, val_end: str, test_end: str):
    ts = pd.to_datetime(df["timestamp"])
    m_tr = ts <= pd.to_datetime(train_end)
    m_va = (ts > pd.to_datetime(train_end)) & (ts <= pd.to_datetime(val_end))
    m_te = (ts > pd.to_datetime(val_end)) & (ts <= pd.to_datetime(test_end))
    return m_tr, m_va, m_te

def build_Xy(df: pd.DataFrame, target_col: str):
 # valuefeature
    feat_cols = [c for c in df.columns if c not in {"region", "timestamp", "date", target_col}]
    feat_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(df[c])]
    X = df[feat_cols].values
    y = df[target_col].values
    return X, y, feat_cols

def train_evaluate_region(df_reg: pd.DataFrame, target_col: str, outdir: Path, region: str,
                          train_end: str, val_end: str, test_end: str):
    df_reg = df_reg.dropna(subset=[target_col]).copy()
    if df_reg.empty:
        return None, None

    m_tr, m_va, m_te = split_by_time(df_reg, train_end, val_end, test_end)

    X, y, feat_cols = build_Xy(df_reg, target_col)
    Xtr, ytr = X[m_tr], y[m_tr]
    Xva, yva = X[m_va], y[m_va]
    Xte, yte = X[m_te], y[m_te]

 if len(ytr) < 100: # datanot
        return None, None

 # --- model 1Lasso standardize & missingvalue
    pipe_lasso = Pipeline(steps=[
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("model", Lasso(alpha=0.01, max_iter=10000, random_state=0))
    ])
    pipe_lasso.fit(Xtr, ytr)
    yp_tr_l = pipe_lasso.predict(Xtr)
    yp_va_l = pipe_lasso.predict(Xva) if len(yva) else np.array([])
    yp_te_l = pipe_lasso.predict(Xte) if len(yte) else np.array([])

    metrics_lasso = {
        "region": region, "model": "lasso",
        "MAE_train": mean_absolute_error(ytr, yp_tr_l),
        "RMSE_train": rmse_safe(ytr, yp_tr_l),
        "MAE_val": mean_absolute_error(yva, yp_va_l) if len(yva) else np.nan,
        "RMSE_val": rmse_safe(yva, yp_va_l) if len(yva) else np.nan,
        "MAE_test": mean_absolute_error(yte, yp_te_l) if len(yte) else np.nan,
        "RMSE_test": rmse_safe(yte, yp_te_l) if len(yte) else np.nan,
        "sMAPE_test": smape(yte, yp_te_l) if len(yte) else np.nan,
    }

 # --- model 2gradientHGB
    pipe_hgb = Pipeline(steps=[
        ("imp", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingRegressor(random_state=0))
    ])
    pipe_hgb.fit(Xtr, ytr)
    yp_tr_h = pipe_hgb.predict(Xtr)
    yp_va_h = pipe_hgb.predict(Xva) if len(yva) else np.array([])
    yp_te_h = pipe_hgb.predict(Xte) if len(yte) else np.array([])

    metrics_hgb = {
        "region": region, "model": "hgb",
        "MAE_train": mean_absolute_error(ytr, yp_tr_h),
        "RMSE_train": rmse_safe(ytr, yp_tr_h),
        "MAE_val": mean_absolute_error(yva, yp_va_h) if len(yva) else np.nan,
        "RMSE_val": rmse_safe(yva, yp_va_h) if len(yva) else np.nan,
        "MAE_test": mean_absolute_error(yte, yp_te_h) if len(yte) else np.nan,
        "RMSE_test": rmse_safe(yte, yp_te_h) if len(yte) else np.nan,
        "sMAPE_test": smape(yte, yp_te_h) if len(yte) else np.nan,
    }

 # test
    def save_plots(prefix, y_true, y_pred):
        if len(y_true) == 0:
            return
 # 
        plt.figure(figsize=(11, 4))
        plt.plot(y_true, label="Actual")
        plt.plot(y_pred, label="Pred")
        plt.title(f"{region} - {prefix} - Test")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"{region}_{prefix}_test_plot.png", dpi=150)
        plt.close()

 # Pred vs Actual
        plt.figure(figsize=(5, 5))
        plt.scatter(y_true, y_pred, s=8, alpha=0.6)
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        plt.plot(lims, lims, linestyle="--")
        plt.xlabel("Actual")
        plt.ylabel("Pred")
        plt.title(f"{region} - {prefix} - Test")
        plt.tight_layout()
        plt.savefig(outdir / f"{region}_{prefix}_test_scatter.png", dpi=150)
        plt.close()

    save_plots("lasso", yte, yp_te_l)
    save_plots("hgb",   yte, yp_te_h)

    return metrics_lasso, metrics_hgb

# --------------------------
# Main
# --------------------------
def main():
    ap = argparse.ArgumentParser()
 ap.add_argument("--input_csv", required=True, help="merge hours CSV")
    ap.add_argument("--target_col", default="price_NZ$/MWh")
    ap.add_argument("--train_end", default="2022-12-31")
    ap.add_argument("--val_end", default="2023-12-31")
    ap.add_argument("--test_end", default="2024-12-31")
    ap.add_argument("--outdir", required=True)
 # can and
 ap.add_argument("--lags", default="1,2,24,168", help=" 1,2,24,168")
 ap.add_argument("--rolls", default="24,168", help=" 24,168")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

 # data
    df = pd.read_csv(args.input_csv, low_memory=False)
 # cols & cols
    df.columns = [c.strip() for c in df.columns]
    if "timestamp" not in df.columns:
        raise ValueError("Input table missing 'timestamp' column")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

 # price cols
    df = unify_price_col(df, desired=args.target_col)

    # Basic cleaning
    df["region"] = df["region"].astype(str).str.strip()
    df = df.dropna(subset=["region", "timestamp"]).sort_values(["region", "timestamp"]).reset_index(drop=True)

 # rawvalue cols
    value_cols = pick_value_columns(df, target_col=args.target_col)

 # and
    lag_hours  = [int(x) for x in str(args.lags).split(",") if x]
    roll_hours = [int(x) for x in str(args.rolls).split(",") if x]

 # feature
    df = add_lags_rolls(
        df, group_cols=["region"], ts_col="timestamp",
        value_cols=value_cols, lag_hours=lag_hours, roll_hours=roll_hours
    )

 # ashas max(lag) rows
    max_lag = max(lag_hours) if lag_hours else 0
    if max_lag > 0:
        df = (df.sort_values(["region", "timestamp"])
                .groupby("region", group_keys=False)
                .apply(lambda g: g.iloc[max_lag:])
                .reset_index(drop=True))

 # regiontraineval
    regions = sorted(df["region"].unique().tolist())
    metrics = []
    for r in regions:
        print(f"[INFO] Training region: {r}")
        res = train_evaluate_region(df[df["region"] == r].copy(),
                                    target_col=args.target_col,
                                    outdir=outdir, region=r,
                                    train_end=args.train_end,
                                    val_end=args.val_end,
                                    test_end=args.test_end)
        if res is None:
            print(f"[WARN] Skip region {r}: not enough data or target missing.")
            continue
        m1, m2 = res
        if m1: metrics.append(m1)
        if m2: metrics.append(m2)

 # outputmetrics
    if metrics:
        met = pd.DataFrame(metrics)
        met.to_csv(outdir / "metrics.csv", index=False)
        print("[OK] metrics.csv saved at:", outdir / "metrics.csv")
    else:
        print("[WARN] No metrics collected; check data/parameters.")

if __name__ == "__main__":
    main()
