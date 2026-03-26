# nz_tft_vs_xgb_lasso_per_region.py
# regionhoursforecastTFT vs LASSO vs XGBoost(GPU/CPU)
# output
# - metrics_tft_xgb_lasso_by_region.csvregion × model × MAE/RMSE/sMAPE
# - metrics_overall_mean.csvmodelinval/test regionvalue
# - <REGION>_<MODEL>_test_preds.csvhours y_true/y_pred

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# sklearn baselines
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error

# XGBoost
import xgboost as xgb
from xgboost import XGBRegressor

# PyTorch / Lightning / Forecasting (TFT)
import torch
import lightning.pytorch as pl
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss


# ------------------ utils ------------------
def rmse_safe(y_true, y_pred):
    try:
        return float(mean_squared_error(y_true, y_pred, squared=False))
    except TypeError:
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom[denom == 0] = 1e-12
    return float(np.mean(np.abs(y_pred - y_true) / denom))

def unify_price_col(df: pd.DataFrame, desired="price_NZ$/MWh") -> pd.DataFrame:
    name = None
    for c in df.columns:
        if c.lower() == "price_nz$/mwh":
            name = c
            break
    if name and name != desired:
        df = df.rename(columns={name: desired})
    return df

def ensure_hourly_and_clean(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    d = df.copy()
    d.columns = [c.strip() for c in d.columns]
    if "timestamp" not in d.columns:
        raise ValueError("Input table missing 'timestamp' column")
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")

 # missingasvalue
    d["region"] = d["region"].astype(object)
    d["region"] = d["region"].astype(str).str.strip()
    d["region"] = d["region"].replace({"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan})

 # hashoursto
    if d["timestamp"].dt.minute.any():
        num_cols = d.select_dtypes(include=["number"]).columns.tolist()
        d["timestamp"] = d["timestamp"].dt.floor("h")
        d = d[["region", "timestamp"] + num_cols].groupby(["region", "timestamp"], as_index=False).mean()

    d = unify_price_col(d, desired=target_col)

 # colsasvaluevalue->NaNtrain
    d[target_col] = pd.to_numeric(d[target_col], errors="coerce")

 # value
    for c in d.select_dtypes(include=["float64"]).columns:
        d[c] = d[c].astype("float32")

 # region / timestamp
    d = d.dropna(subset=["region", "timestamp"]).sort_values(["region", "timestamp"]).reset_index(drop=True)
    return d

def split_masks_by_time(df: pd.DataFrame, train_end: str, val_end: str, test_end: str):
    ts = pd.to_datetime(df["timestamp"])
    m_tr = ts <= pd.to_datetime(train_end)
    m_va = (ts > pd.to_datetime(train_end)) & (ts <= pd.to_datetime(val_end))
    m_te = (ts > pd.to_datetime(val_end)) & (ts <= pd.to_datetime(test_end))
    return m_tr, m_va, m_te

def build_lag_roll_features(df, value_cols, group_cols, ts_col, lags, rolls):
    d = df.sort_values(group_cols + [ts_col]).copy()
    g = d.groupby(group_cols, observed=True)
    frames = [d]
    # lags
    for L in lags:
        shifted = g[value_cols].shift(L)
        shifted.columns = [f"{c}_lag{L}h" for c in value_cols]
        frames.append(shifted)
 # rolls shift 
    for W in rolls:
        base = g[value_cols].shift(1)
        rmean = base.rolling(window=W, min_periods=max(2, W // 4)).mean()
        rstd = base.rolling(window=W, min_periods=max(2, W // 4)).std()
        rmean.columns = [f"{c}_roll{W}h_mean" for c in value_cols]
        rstd.columns = [f"{c}_roll{W}h_std" for c in value_cols]
        frames.extend([rmean, rstd])
    out = pd.concat(frames, axis=1)
    return out.copy()

def pick_numeric_features(df: pd.DataFrame, target_col: str):
    drop = {"region", "timestamp", "date", target_col}
    cand = [c for c in df.columns if c not in drop]
    nums = set(df.select_dtypes(include=["number"]).columns)
    return [c for c in cand if c in nums]


# ------------------ baselines per region ------------------
def run_baselines_per_region(df: pd.DataFrame, target_col: str,
                             train_end, val_end, test_end,
                             lags, rolls, use_gpu_xgb=False,
                             outdir: Path = None):
    regions = sorted(df["region"].unique())
    rows = []
    for reg in regions:
        d = df[df["region"] == reg].copy()
        if d[target_col].dropna().shape[0] < 500:
            print(f"[WARN] Skip baseline for {reg}: too few samples.")
            continue

        value_cols = pick_numeric_features(d, target_col)
        if not value_cols:
            print(f"[WARN] {reg}: no numeric source features.")
            continue

        feat = build_lag_roll_features(d, value_cols, ["region"], "timestamp", lags, rolls)
        max_lag = max(lags) if lags else 0
        if max_lag > 0:
            feat = feat.sort_values(["region", "timestamp"])
            feat = feat.groupby("region", group_keys=False).apply(lambda g: g.iloc[max_lag:]).reset_index(drop=True)

 # colsnothas NaN
        feat = feat.dropna(subset=[target_col]).reset_index(drop=True)

 # +matrix
        m_tr, m_va, m_te = split_masks_by_time(feat, train_end, val_end, test_end)
        feat_cols = [c for c in feat.columns if c not in {"region", "timestamp", "date", target_col}
                     and pd.api.types.is_numeric_dtype(feat[c])]
        if not feat_cols:
            print(f"[WARN] {reg}: no numeric features after lag/roll for baselines.")
            continue

        X = feat[feat_cols].values
        y = feat[target_col].values

 # filterhas y
        is_good_y = np.isfinite(y)
        Xtr, ytr = X[(m_tr.values & is_good_y)], y[(m_tr.values & is_good_y)]
        Xva, yva = X[(m_va.values & is_good_y)], y[(m_va.values & is_good_y)]
        Xte, yte = X[(m_te.values & is_good_y)], y[(m_te.values & is_good_y)]

        # LASSO
        if len(ytr) >= 100:
            lasso = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Lasso(alpha=0.01, max_iter=10000, random_state=0))
            ])
            lasso.fit(Xtr, ytr)
            yp_tr = lasso.predict(Xtr)
            yp_va = lasso.predict(Xva) if len(yva) else np.array([])
            yp_te = lasso.predict(Xte) if len(yte) else np.array([])
            rows.append({
                "region": reg, "model": "lasso",
                "MAE_train": mean_absolute_error(ytr, yp_tr) if len(ytr) else np.nan,
                "RMSE_train": rmse_safe(ytr, yp_tr) if len(ytr) else np.nan,
                "MAE_val": mean_absolute_error(yva, yp_va) if len(yva) else np.nan,
                "RMSE_val": rmse_safe(yva, yp_va) if len(yva) else np.nan,
                "MAE_test": mean_absolute_error(yte, yp_te) if len(yte) else np.nan,
                "RMSE_test": rmse_safe(yte, yp_te) if len(yte) else np.nan,
                "sMAPE_test": smape(yte, yp_te) if len(yte) else np.nan,
            })
            if outdir is not None and len(yte):
                pd.DataFrame({"region": reg, "y_true": yte, "y_pred": yp_te}).to_csv(
                    outdir / f"{reg}_lasso_test_preds.csv", index=False
                )

        # XGBoost（GPU/CPU）
        if len(ytr) >= 100:
            tree_method = "gpu_hist" if use_gpu_xgb else "hist"
            predictor = "gpu_predictor" if use_gpu_xgb else "auto"
            print(f"[XGB] region={reg}, method={tree_method}, predictor={predictor}, use_gpu={use_gpu_xgb}")

            xgb_model = XGBRegressor(
                n_estimators=1200, max_depth=8, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, random_state=0, n_jobs=0,
                tree_method=tree_method, predictor=predictor, eval_metric="rmse",
                verbosity=1
            )
            Xtr32, Xva32, Xte32 = Xtr.astype(np.float32), Xva.astype(np.float32), Xte.astype(np.float32)

            if len(yva):
 # priority callbacks.EarlyStoppingits early_stopping_rounds
                try:
                    from xgboost.callback import EarlyStopping
                    callbacks = [EarlyStopping(rounds=100, save_best=True, maximize=False)]
                    xgb_model.fit(Xtr32, ytr, eval_set=[(Xva32, yva)], verbose=False, callbacks=callbacks)
                except Exception:
                    try:
                        xgb_model.fit(Xtr32, ytr, eval_set=[(Xva32, yva)], verbose=False, early_stopping_rounds=100)
                    except TypeError:
                        xgb_model.fit(Xtr32, ytr, eval_set=[(Xva32, yva)], verbose=False)
            else:
                xgb_model.fit(Xtr32, ytr, verbose=False)

            yp_tr = xgb_model.predict(Xtr32)
            yp_va = xgb_model.predict(Xva32) if len(yva) else np.array([])
            yp_te = xgb_model.predict(Xte32) if len(yte) else np.array([])
            rows.append({
                "region": reg, "model": ("xgb_gpu" if use_gpu_xgb else "xgb_cpu"),
                "MAE_train": mean_absolute_error(ytr, yp_tr) if len(ytr) else np.nan,
                "RMSE_train": rmse_safe(ytr, yp_tr) if len(ytr) else np.nan,
                "MAE_val": mean_absolute_error(yva, yp_va) if len(yva) else np.nan,
                "RMSE_val": rmse_safe(yva, yp_va) if len(yva) else np.nan,
                "MAE_test": mean_absolute_error(yte, yp_te) if len(yte) else np.nan,
                "RMSE_test": rmse_safe(yte, yp_te) if len(yte) else np.nan,
                "sMAPE_test": smape(yte, yp_te) if len(yte) else np.nan,
            })
            if outdir is not None and len(yte):
                pd.DataFrame({"region": reg, "y_true": yte, "y_pred": yp_te}).to_csv(
                    outdir / f"{reg}_xgb_test_preds.csv", index=False
                )

    return pd.DataFrame(rows)


# ------------------ TFT per region ------------------
def add_time_features(df: pd.DataFrame):
    d = df.copy()
    dt = pd.to_datetime(d["timestamp"])
    d["hour"] = dt.dt.hour.astype("int16")
    d["dow"] = dt.dt.dayofweek.astype("int16")
    d["month"] = dt.dt.month.astype("int16")
    d["is_weekend"] = (d["dow"] >= 5).astype("int8")
    return d

def make_time_idx(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    base = d["timestamp"].min()
    d["time_idx"] = ((d["timestamp"] - base).dt.total_seconds() / 3600.0).round().astype(int)
    return d

def run_tft_per_region(df: pd.DataFrame, target_col: str,
                       train_end, val_end, test_end,
                       enc_len=168, pred_len=1, batch_size=256, epochs=20,
                       use_gpu_tft=False, outdir: Path = None):
    regions = sorted(df["region"].unique())
    rows = []
    pl.seed_everything(42)
    accelerator = "gpu" if (use_gpu_tft and torch.cuda.is_available()) else "cpu"

    for reg in regions:
        d = df[df["region"] == reg].copy()

 # colsvaluemissingnot y
        d[target_col] = pd.to_numeric(d[target_col], errors="coerce")
        d = d.dropna(subset=[target_col]).reset_index(drop=True)
        if d[target_col].shape[0] < 500:
            print(f"[WARN] Skip TFT for {reg}: too few samples.")
            continue

        d = add_time_features(d)
        d = make_time_idx(d)

 # missing unknown_reals colsnot
        known_reals = ["time_idx", "hour", "dow", "month", "is_weekend"]
        num_all = set(d.select_dtypes(include=["number"]).columns)
        unknown_reals = sorted([c for c in num_all if c not in set(known_reals + [target_col])])
        for c in unknown_reals:
            s = d[c]
            s = s.fillna(method="ffill").fillna(method="bfill")
            if s.isna().any():
                s = s.fillna(s.median())
            d[c] = s.astype("float32") if pd.api.types.is_float_dtype(d[c]) else s

        cut_tr = int(((pd.to_datetime(train_end) - d["timestamp"].min()).total_seconds() / 3600.0) // 1)
        cut_va = int(((pd.to_datetime(val_end) - d["timestamp"].min()).total_seconds() / 3600.0) // 1)

        training = TimeSeriesDataSet(
            d[d["time_idx"] <= cut_tr],
            time_idx="time_idx",
            target=target_col,
            group_ids=["region"],
            max_encoder_length=enc_len,
            max_prediction_length=pred_len,
            static_categoricals=["region"],
            time_varying_known_reals=known_reals,
            time_varying_unknown_reals=[target_col] + unknown_reals,
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
 allow_missing_timesteps=True, # ★ has
        )
        validation = TimeSeriesDataSet.from_dataset(training, d, min_prediction_idx=cut_tr + 1)
        testing = TimeSeriesDataSet.from_dataset(training, d, min_prediction_idx=cut_va + 1)

        train_loader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0, shuffle=True)
        val_loader = validation.to_dataloader(train=False, batch_size=batch_size * 2, num_workers=0)
        test_loader = testing.to_dataloader(train=False, batch_size=batch_size * 2, num_workers=0)

        model = TemporalFusionTransformer.from_dataset(
            training,
            learning_rate=1e-3,
            hidden_size=32,
            attention_head_size=4,
            dropout=0.1,
 loss=QuantileLoss(), # median(0.5)forecast
            optimizer="Adam",
            reduce_on_plateau_patience=2,
        )

        ckpt_dir = (outdir / "tft_ckpt" / reg) if outdir else Path("./tft_ckpt") / reg
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_cb = pl.callbacks.ModelCheckpoint(
            dirpath=str(ckpt_dir), filename="tft-{epoch:02d}-{val_loss:.4f}",
            monitor="val_loss", mode="min", save_top_k=1
        )
        early_stop = pl.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=5)

        print(f"[TFT] region={reg}, accelerator={'gpu' if (use_gpu_tft and torch.cuda.is_available()) else 'cpu'}, "
              f"cuda_available={torch.cuda.is_available()}, "
              f"device_name={(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')}")

        trainer = pl.Trainer(
            max_epochs=epochs, accelerator=accelerator, devices=1,
            gradient_clip_val=0.1,
            callbacks=[checkpoint_cb, early_stop],
            enable_progress_bar=True,
            log_every_n_steps=50
        )
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
        best_path = checkpoint_cb.best_model_path or None
        if best_path:
            model = TemporalFusionTransformer.load_from_checkpoint(best_path)

        def preds_targets(dl):
            preds = model.predict(dl, mode="prediction")
            if isinstance(preds, (list, tuple)):
                preds = preds[0]
            preds = preds.detach().cpu().numpy().squeeze()
            y_true = []
            for _, y in dl:
                y_true.append(y[0].detach().cpu().numpy().squeeze())
            y_true = np.concatenate(y_true, axis=0)
            return preds, y_true

        yva_pred, yva_true = preds_targets(val_loader)
        yte_pred, yte_true = preds_targets(test_loader)

        rows.append({
            "region": reg, "model": "tft",
            "MAE_train": np.nan, "RMSE_train": np.nan,
            "MAE_val": mean_absolute_error(yva_true, yva_pred),
            "RMSE_val": rmse_safe(yva_true, yva_pred),
            "MAE_test": mean_absolute_error(yte_true, yte_pred),
            "RMSE_test": rmse_safe(yte_true, yte_pred),
            "sMAPE_test": smape(yte_true, yte_pred),
        })
        if outdir is not None:
            pd.DataFrame({"region": reg, "y_true": yte_true, "y_pred": yte_pred}).to_csv(
                outdir / f"{reg}_tft_test_preds.csv", index=False
            )

    return pd.DataFrame(rows)


# ------------------ main ------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--target_col", default="price_NZ$/MWh")
    ap.add_argument("--train_end", default="2022-12-31")
    ap.add_argument("--val_end",   default="2023-12-31")
    ap.add_argument("--test_end",  default="2024-12-31")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--lags",  default="1,2,24,168")
    ap.add_argument("--rolls", default="24,168")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=256)
 ap.add_argument("--enc_len", type=int, default=168) # week
 ap.add_argument("--pred_len", type=int, default=1) # forecast
    ap.add_argument("--gpu", action="store_true", help="Use GPU for XGBoost and TFT if available")
 # 
 ap.add_argument("--only_tft", action="store_true", help="train TFT LASSO/XGBoost")
 ap.add_argument("--only_baselines", action="store_true", help="train LASSO/XGBoost TFT")
    args = ap.parse_args()

    if args.only_tft and args.only_baselines:
 raise SystemExit("not --only_tft --only_baselinesornot")

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

 # GPU / 
    print(f"[GPU CHECK] torch={torch.__version__}, cuda_runtime={torch.version.cuda}, available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[GPU CHECK] device={torch.cuda.get_device_name(0)}")
    print(f"[GPU CHECK] xgboost={xgb.__version__}")

    df = pd.read_csv(args.input_csv, low_memory=False)
    df = ensure_hourly_and_clean(df, target_col=args.target_col)

    metrics_parts = []

 # in only_tft train
    if not args.only_tft:
        lags  = [int(x) for x in str(args.lags).split(",") if x]
        rolls = [int(x) for x in str(args.rolls).split(",") if x]
        print("[INFO] Training per-region baselines (LASSO & XGBoost)...")
        met_base = run_baselines_per_region(
            df, args.target_col, args.train_end, args.val_end, args.test_end,
            lags, rolls, use_gpu_xgb=args.gpu, outdir=outdir
        )
        metrics_parts.append(met_base)

 # in only_baselines train TFT
    if not args.only_baselines:
        print("[INFO] Training per-region TFT...")
        met_tft = run_tft_per_region(
            df, args.target_col, args.train_end, args.val_end, args.test_end,
            enc_len=args.enc_len, pred_len=args.pred_len, batch_size=args.batch_size,
            epochs=args.epochs, use_gpu_tft=args.gpu, outdir=outdir
        )
        metrics_parts.append(met_tft)

    if not metrics_parts:
 raise SystemExit("hascan rowscanorhastrainstage")

    metrics = pd.concat(metrics_parts, ignore_index=True)
    metrics.to_csv(outdir / "metrics_tft_xgb_lasso_by_region.csv", index=False)
    print("[OK] saved:", outdir / "metrics_tft_xgb_lasso_by_region.csv")

 # valueregionavg
    overall = (metrics.groupby("model", as_index=False)
               .agg(RMSE_test_mean=("RMSE_test","mean"),
                    MAE_test_mean=("MAE_test","mean"),
                    sMAPE_test_mean=("sMAPE_test","mean"),
                    RMSE_val_mean=("RMSE_val","mean"),
                    MAE_val_mean=("MAE_val","mean"))
               .sort_values("RMSE_test_mean"))
    overall.to_csv(outdir / "metrics_overall_mean.csv", index=False)
    print("[OK] saved:", outdir / "metrics_overall_mean.csv")

if __name__ == "__main__":
    main()
