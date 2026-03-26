# nz_export_tft_forecasts.py
# read5regionregionloadalreadytrain TFT checkpointhoursforecastto colstft_pred
# 
# 1) cols price_NZ$/MWh NaN/Inf TimeSeriesDataSet rows
# 2) will fillna(method=...) as ffill()/bfill() FutureWarning
# 3) model.predict(..., return_index=True) rowsnotnot
# 4) torch.use_deterministic_algorithms error
# 5) class
# 
# --only_after YYYY-MM-DD this forecastval/test
#
# rowsPowerShell
# & .\.venv\Scripts\python.exe "...\nz_export_tft_forecasts.py" `
#   --input_csv "...\work\monthly\nz_hourly_features_with_weather_hydro_all.csv" `
#   --out_merged_csv "...\work\monthly\nz_hourly_features_with_tft_pred.csv" `
#   --ckpt_root "...\out\tft_xgb_lasso_by_region\tft_ckpt" `
#   --target_col "price_NZ$/MWh" `
#   --train_end "2022-12-31" `
#   --enc_len 168 --pred_len 1 `
#   --batch_size 512 `
#   --only_after "2023-01-01" `
#   --gpu

import argparse
from pathlib import Path
from typing import Optional, Tuple, List
import os
import warnings
import numpy as np
import pandas as pd
import torch

# not Lightning
try:
    import lightning.pytorch as pl
except ImportError:
    try:
        import pytorch_lightning as pl
    except ImportError:
 raise ImportError(" lightning or pytorch-lightning: pip install lightning")

from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss

# warn
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


# -------------------- function --------------------

def set_seed(seed: int = 42):
 """can"""
    pl.seed_everything(seed, workers=True)
 # functionnotisvalue
    try:
        torch.use_deterministic_algorithms(False)
    except AttributeError:
 # PyTorch canhasfunction
        pass


def coerce_region_str(df: pd.DataFrame) -> pd.DataFrame:
 """ region colsas"""
    d = df.copy()
    if "region" not in d.columns:
 raise ValueError("input 'region' cols")
    d["region"] = d["region"].astype(str).str.strip()
    d.loc[d["region"].isin(["", "nan", "NaN", "None"]), "region"] = np.nan
    d = d.dropna(subset=["region"]).reset_index(drop=True)
    return d


def coerce_timestamp(df: pd.DataFrame) -> pd.DataFrame:
 """ timestamp colshourly datato"""
    d = df.copy()
    if "timestamp" not in d.columns:
 raise ValueError("input 'timestamp' cols")
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    d = d.dropna(subset=["timestamp"]).reset_index(drop=True)
 # hashourly datatovalue colsvalue
    if d["timestamp"].dt.minute.any():
        num_cols = d.select_dtypes(include=["number"]).columns.tolist()
        keep = ["region", "timestamp"] + num_cols
        d["timestamp"] = d["timestamp"].dt.floor("h")
        d = d[keep].groupby(["region", "timestamp"], as_index=False).mean()
    return d


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
 """featurehoursmonthisweek"""
    d = df.copy()
    dt = pd.to_datetime(d["timestamp"])
    d["hour"] = dt.dt.hour.astype("int16")
    d["dow"] = dt.dt.dayofweek.astype("int16")
    d["month"] = dt.dt.month.astype("int16")
    d["is_weekend"] = (d["dow"] >= 5).astype("int8")
    return d


def make_time_idx(df: pd.DataFrame) -> pd.DataFrame:
 """ indexfrom0start hours"""
    d = df.copy()
    base = d["timestamp"].min()
 # naive and PytorchForecasting hour 
    d["time_idx"] = ((d["timestamp"] - base).dt.total_seconds() / 3600.0).round().astype(int)
    return d


def find_best_ckpt(ckpt_dir: Path) -> Optional[Path]:
    """
 checkpoint file
 priority val_loss 
    """
    if not ckpt_dir.exists():
        return None
 # priority 'val_loss' file ckpt
    cands = sorted(ckpt_dir.glob("*.ckpt"))
    if not cands:
        return None
 # filesortval_loss mtime
    with_val = [p for p in cands if "val_loss" in p.name.lower()]
    if with_val:
 # fromfile val_loss
        def parse_loss(p: Path) -> float:
            name = p.stem
 # tft-epoch=19-val_loss=13.8083
            if "val_loss=" in name:
                try:
                    s = name.split("val_loss=")[1]
                    return float(s.replace("-", "_").split("_")[0])
                except Exception:
                    return np.inf
            return np.inf

        with_val.sort(key=parse_loss)
        return with_val[0]
 # fallback
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0]


def robust_predict_return_index(model, dataloader) -> Tuple[np.ndarray, pd.DataFrame]:
    """
 not PyTorch Forecasting / Lightning 
 model.predict(..., return_index=True) can
       - (preds, index)
       - [preds, index]
 - (preds,) or preds
 - canindict/tuple
 (np.ndarray preds, pd.DataFrame index_df)
    """
    out = model.predict(dataloader, mode="prediction", return_index=True)

    preds = None
    index = None

 # tuple/list as2
    if isinstance(out, (list, tuple)) and len(out) == 2:
        a, b = out
 # forecastvaluein a / b itsisindexdict/pd.DataFrame
        if hasattr(a, "detach"):
            preds = a.detach().cpu().numpy()
            index = b
        elif hasattr(b, "detach"):
            preds = b.detach().cpu().numpy()
            index = a
        else:
 # notis tensor
            if isinstance(a, (list, tuple)) and a and hasattr(a[0], "detach"):
                preds = a[0].detach().cpu().numpy()
                index = b
            elif isinstance(b, (list, tuple)) and b and hasattr(b[0], "detach"):
                preds = b[0].detach().cpu().numpy()
                index = a

 # candict
    if preds is None and isinstance(out, dict):
        for v in out.values():
            if hasattr(v, "detach"):
                preds = v.detach().cpu().numpy()
                break
            elif isinstance(v, (list, tuple)) and v and hasattr(v[0], "detach"):
                preds = v[0].detach().cpu().numpy()
                break
 # indexfrom "index""prediction" 
        if "index" in out and isinstance(out["index"], (pd.DataFrame, list, tuple)):
            index = out["index"]

 # can tensor
    if preds is None and hasattr(out, "detach"):
        preds = out.detach().cpu().numpy()
        index = None
 # can [tensor]
    if preds is None and isinstance(out, (list, tuple)) and out and hasattr(out[0], "detach"):
        preds = out[0].detach().cpu().numpy()
        index = None

 # standardize index as DataFrame
    if index is None:
 # from dataloader.dataset 
 # NOTE: index missing time_idx → timestamp 
        index_df = pd.DataFrame()
    elif isinstance(index, pd.DataFrame):
        index_df = index.copy()
    else:
 # will dict/list as DataFrame
        try:
            index_df = pd.DataFrame(index)
        except Exception:
            index_df = pd.DataFrame()

 # not dimpred_len=1 
    preds = np.array(preds)
    while preds.ndim > 1 and preds.shape[-1] == 1:
        preds = np.squeeze(preds, axis=-1)

    return preds, index_df


# -------------------- regionforecast --------------------

def export_one_region(
        df_all: pd.DataFrame,
        region: str,
        target_col: str,
        enc_len: int,
        pred_len: int,
        train_end: str,
        batch_size: int,
        ckpt_root: Path,
        accelerator: str
) -> Optional[pd.DataFrame]:
    """
 asregion TFT forecast
 (region, timestamp, tft_pred) DataFrame
    """

    df_r = df_all[df_all["region"] == region].copy()
    if df_r.empty:
 print(f"[WARN] {region}: data")
        return None

 # --- colsvalue + inf/NaN ---
    df_r[target_col] = pd.to_numeric(df_r[target_col], errors="coerce")
    df_r.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(df_r)
    df_r = df_r.dropna(subset=[target_col]).reset_index(drop=True)
    dropped = before - len(df_r)
    if dropped > 0:
        print(f"[CLEAN] {region}: dropped {dropped} rows with NaN/Inf in target '{target_col}'")

    if df_r.empty:
 print(f"[WARN] {region}: hasdata")
        return None

    df_r = df_r.sort_values("timestamp").reset_index(drop=True)
    df_r = add_time_features(df_r)
    df_r = make_time_idx(df_r)

 # unknown_realsfeaturemissingffill/bfill/median fillna(method=...)
    known_reals = ["time_idx", "hour", "dow", "month", "is_weekend"]
    num_all = set(df_r.select_dtypes(include=["number"]).columns)
    unknown_reals = sorted([c for c in num_all if c not in set(known_reals + [target_col])])

    for c in unknown_reals:
        s = df_r[c]
        s = s.ffill().bfill()
        if s.isna().any():
            s = s.fillna(s.median())
        df_r[c] = s.astype("float32") if pd.api.types.is_float_dtype(df_r[c]) else s

 # index time_idx
    base_time = df_r["timestamp"].min()
    train_end_dt = pd.to_datetime(train_end)
    cut_tr = int(((train_end_dt - base_time).total_seconds() / 3600.0) // 1)

 # is
    max_time_idx = df_r["time_idx"].max()
    if cut_tr >= max_time_idx:
 print(f"[WARN] {region}: train_end ({train_end}) datarangetest")
        return None

    # Build dataset
    try:
        training = TimeSeriesDataSet(
            df_r[df_r["time_idx"] <= cut_tr],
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
 allow_missing_timesteps=True, # " rows" colsnot NaNalready
        )
        testing = TimeSeriesDataSet.from_dataset(training, df_r, min_prediction_idx=cut_tr + 1)
    except Exception as e:
 print(f"[ERROR] {region}: TimeSeriesDataSet failed: {e}")
        return None

    if len(testing) == 0:
 print(f"[WARN] {region}: testas")
        return None

    test_loader = testing.to_dataloader(train=False, batch_size=batch_size, num_workers=0)

 # load ckpt
    ckpt_dir = ckpt_root / region
    ckpt_path = find_best_ckpt(ckpt_dir)
    if ckpt_path is None:
 print(f"[WARN] {region}: ckpt notin -> {ckpt_dir}")
        return None

    print(f"[EXPORT] region={region} | ckpt={ckpt_path.name}")

    try:
        model = TemporalFusionTransformer.load_from_checkpoint(ckpt_path)
        model.eval()
    except Exception as e:
 print(f"[ERROR] {region}: loadmodelfailed: {e}")
        return None

 # forecast + index
    try:
        preds, idx_df = robust_predict_return_index(model, test_loader)
    except Exception as e:
 print(f"[ERROR] {region}: forecastfailed: {e}")
        return None

 # will time_idx timestamp
    idx2ts = df_r[["time_idx", "timestamp"]].drop_duplicates()

 # idx_df has time_idx prediction_idxfrom dataloader.dataset 
    if "time_idx" in idx_df.columns:
        time_idx_pred = idx_df["time_idx"].to_numpy()
    else:
 # testing data time_idx
 # testing is cut_tr+1 colsfrom df_r time_idx > cut_tr 
        time_idx_pred = df_r.loc[df_r["time_idx"] > cut_tr, "time_idx"].to_numpy()

 # 
        if len(time_idx_pred) > len(preds):
            time_idx_pred = time_idx_pred[: len(preds)]
        elif len(time_idx_pred) < len(preds):
 print(f"[WARN] {region}: forecastnot ({len(preds)} preds vs {len(time_idx_pred)} indices)forecast")
            preds = preds[: len(time_idx_pred)]

 # to timestamp
    ts = (pd.DataFrame({"time_idx": time_idx_pred})
          .merge(idx2ts, on="time_idx", how="left")["timestamp"].to_numpy())

 # 
    min_len = min(len(preds), len(ts))
    out = pd.DataFrame({
        "region": region,
        "timestamp": ts[:min_len],
        "tft_pred": preds[:min_len]
    })
    out = out.dropna(subset=["timestamp"]).reset_index(drop=True)

 print(f"[INFO] {region}: {len(out)} forecast")
    return out


# -------------------- --------------------

def main():
 ap = argparse.ArgumentParser(description=" TFT modelforecastto CSV")
 ap.add_argument("--input_csv", required=True, help="input CSV filepath")
 ap.add_argument("--out_merged_csv", required=True, help="outputmerge CSV filepath")
 ap.add_argument("--ckpt_root", required=True, help="checkpoint dir")
 ap.add_argument("--target_col", default="price_NZ$/MWh", help=" cols")
 ap.add_argument("--train_end", default="2022-12-31", help="train")
 ap.add_argument("--enc_len", type=int, default=168, help="")
 ap.add_argument("--pred_len", type=int, default=1, help="forecast")
 ap.add_argument("--batch_size", type=int, default=512, help="size")
 ap.add_argument("--only_after", type=str, default=None, help="this forecast 2023-01-01")
 ap.add_argument("--gpu", action="store_true", help=" GPU")
    args = ap.parse_args()

    device = "cuda" if (args.gpu and torch.cuda.is_available()) else "cpu"
    print(f"[DEVICE] {device}, torch={torch.__version__}, cuda_avail={torch.cuda.is_available()}")

    set_seed(42)

    # Read data
 print(f"[INFO] readinputfile: {args.input_csv}")
    df = pd.read_csv(args.input_csv, low_memory=False)
 print(f"[INFO] rawdata: {len(df)} rows, {len(df.columns)} cols")

    # Basic cleaning
    df = coerce_region_str(df)
    df = coerce_timestamp(df)
    df = df.sort_values(["region", "timestamp"]).reset_index(drop=True)

 # colsin
    if args.target_col not in df.columns:
 raise ValueError(f" cols {args.target_col!r} notininputcan cols: {df.columns.tolist()}")

 # colsclass region colshas float/NaN unique sortfailed
    df["region"] = df["region"].astype(str)

    regions = sorted(df["region"].unique().tolist())
    print(f"[INFO] Found {len(regions)} regions: {regions}")

    ckpt_root = Path(args.ckpt_root)
    if not ckpt_root.exists():
 raise FileNotFoundError(f"Checkpoint dirnotin: {ckpt_root}")

    all_pred: List[pd.DataFrame] = []
    accelerator = "gpu" if device == "cuda" else "cpu"

    for reg in regions:
        print(f"\n{'=' * 60}")
 print(f"region: {reg}")
        print(f"{'=' * 60}")
        try:
            out_r = export_one_region(
                df_all=df,
                region=reg,
                target_col=args.target_col,
                enc_len=args.enc_len,
                pred_len=args.pred_len,
                train_end=args.train_end,
                batch_size=args.batch_size,
                ckpt_root=ckpt_root,
                accelerator=accelerator
            )
            if out_r is not None and len(out_r):
                all_pred.append(out_r)
        except Exception as e:
            print(f"[ERROR] Export failed for {reg}: {e}")
            import traceback
            traceback.print_exc()

    if not all_pred:
 raise RuntimeError("No region predictions were generated. checkpoint data")

    print(f"\n{'=' * 60}")
 print(f"mergehasregionforecast")
    print(f"{'=' * 60}")
    pred_df = pd.concat(all_pred, ignore_index=True)
 print(f"[INFO] forecast: {len(pred_df)}")

 # after forecastcan
    if args.only_after:
        cutoff = pd.to_datetime(args.only_after)
        before_filter = len(pred_df)
        pred_df = pred_df[pd.to_datetime(pred_df["timestamp"]) >= cutoff].reset_index(drop=True)
 print(f"[INFO] filter --only_after={args.only_after}: {before_filter} -> {len(pred_df)} ")

 # alreadyhas tft_preddata merge
    if "tft_pred" in df.columns:
 print("[INFO] alreadyhas 'tft_pred' cols")
        df = df.drop(columns=["tft_pred"])

 print("[INFO] mergeforecastresultstorawdata...")
    merged = df.merge(pred_df, on=["region", "timestamp"], how="left")

 # sortsave
    merged = merged.sort_values(["region", "timestamp"]).reset_index(drop=True)

    # Create output directory
    out_path = Path(args.out_merged_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

 print(f"[INFO] saveresultsto: {args.out_merged_csv}")
    merged.to_csv(args.out_merged_csv, index=False, float_format="%.6f")

 # stats
    pred_count = merged["tft_pred"].notna().sum()
    total_count = len(merged)
    print(f"\n{'=' * 60}")
 print(f"✅ done")
    print(f"{'=' * 60}")
    print(f"Total records: {total_count}")
 print(f"forecast : {pred_count} ({pred_count / total_count * 100:.1f}%)")
 print(f"outputfile: {args.out_merged_csv}")


if __name__ == "__main__":
    main()