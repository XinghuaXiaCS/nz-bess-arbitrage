# -*- coding: utf-8 -*-
"""
Merge per-region TFT test predictions back into the wide hourly feature CSV.

- Reads main wide file: must contain ['region','timestamp'] (or 'date' which will be renamed to timestamp)
- Reads prediction CSVs from pred_dir matching pred_glob (default: *_tft_test_preds.csv)
- Each pred CSV should contain at least 'y_pred'. If it also has 'timestamp' we merge by ['region','timestamp'].
- If pred CSV has no 'timestamp', we align by order to the main file rows AFTER train_end, per-region.
  (default 'head' alignment: earliest N hours after train_end; can choose --align tail)

Usage (PowerShell):
& .\.venv\Scripts\python.exe merge_tft_preds_to_wide.py `
  --main_csv "F:\...\work\monthly\nz_hourly_features_with_weather_hydro_all_fixed.csv" `
  --pred_dir "F:\...\out\tft_xgb_lasso_by_region" `
  --train_end "2022-12-31" `
  --out_csv  "F:\...\work\monthly\nz_hourly_features_with_weather_hydro_all_fixed_with_tft.csv"

"""

import argparse
import os
import re
from pathlib import Path
import glob
import pandas as pd
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--main_csv", required=True, help="wide hourly features csv")
    p.add_argument("--pred_dir", required=True, help="directory that contains *_tft_test_preds.csv")
    p.add_argument("--train_end", required=True, help="YYYY-MM-DD (used when preds have no timestamp)")
    p.add_argument("--out_csv", default="", help="output csv (default: <main>_with_tft.csv)")
    p.add_argument("--pred_glob", default="*_tft_test_preds.csv")
    p.add_argument("--pred_col_name", default="tft_pred")
    p.add_argument("--align", choices=["head","tail"], default="head",
                   help="when preds have no timestamp: map to earliest (head) or latest (tail) N hours after train_end")
    return p.parse_args()


def infer_region_from_name(path: Path):
    # match like CNI_tft_test_preds.csv / UNI_tft_test_preds.csv ...
    m = re.search(r"([A-Z]{3})_tft_test_preds\.csv$", path.name)
    return m.group(1) if m else None


def coerce_timestamp(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return None
    ts = pd.to_datetime(df[col], errors="coerce")
    return ts


def main():
    args = parse_args()

    main_path = Path(args.main_csv)
    pred_dir  = Path(args.pred_dir)
    out_path  = Path(args.out_csv) if args.out_csv else main_path.with_name(main_path.stem + "_with_tft.csv")

    if not main_path.exists():
        raise FileNotFoundError(f"main_csv not found: {main_path}")
    if not pred_dir.exists():
        raise FileNotFoundError(f"pred_dir not found: {pred_dir}")

    print(f"[LOAD] main: {main_path}")
    df = pd.read_csv(main_path, low_memory=False)

    # standardize timestamp column
    if "timestamp" not in df.columns:
        if "date" in df.columns:
            df = df.rename(columns={"date":"timestamp"})
        else:
            raise ValueError("main csv must contain 'timestamp' (or 'date').")
    if "region" not in df.columns:
        raise ValueError("main csv must contain 'region'.")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values(["region","timestamp"]).reset_index(drop=True)

    # collect pred files
    pred_files = sorted(glob.glob(str(pred_dir / args.pred_glob)))
    if not pred_files:
        raise FileNotFoundError(f"No prediction files matched in {pred_dir} with pattern {args.pred_glob}")

    print(f"[INFO] found {len(pred_files)} pred files")
    parts = []

    for fp in pred_files:
        p = Path(fp)
        print(f"[READ] {p.name}")
        d = pd.read_csv(p)

        # region: from column or filename
        if "region" in d.columns and d["region"].nunique() == 1:
            region = str(d["region"].iloc[0])
        else:
            region = infer_region_from_name(p)
        if not region:
            raise ValueError(f"Cannot infer region for {p.name}; ensure it contains a 'region' column or matches 'XXX_tft_test_preds.csv'.")

        # normalize prediction col
        pred_col = None
        if "tft_pred" in d.columns:
            pred_col = "tft_pred"
        elif "y_pred" in d.columns:
            pred_col = "y_pred"
        else:
            # try common variants
            for c in d.columns:
                if c.lower() in ("pred","prediction","forecast","yhat"):
                    pred_col = c
                    break
        if pred_col is None:
            raise ValueError(f"{p.name} has no prediction column (expect one of tft_pred / y_pred / pred / prediction / yhat)")

        # standardize timestamp if present
        ts = None
        for cand in ("timestamp","time","datetime","ds","date"):
            if cand in d.columns:
                ts = coerce_timestamp(d, cand)
                if ts is not None:
                    d["timestamp"] = ts
                    break

        d_out = d.copy()

        # If no usable timestamp in preds -> align by order to main AFTER train_end
        if "timestamp" not in d_out.columns or d_out["timestamp"].isna().all():
            print(f"[ALIGN] {p.name}: no timestamp -> align by order with main rows after {args.train_end} (region={region}, align={args.align})")
            sub_after = df[(df["region"]==region) & (df["timestamp"] > pd.to_datetime(args.train_end))] \
                          .sort_values("timestamp")
            n_pred = len(d_out)
            n_avail = len(sub_after)
            if n_pred > n_avail:
                raise ValueError(f"{p.name}: predictions ({n_pred}) exceed available rows after train_end ({n_avail}) for region={region}")

            if args.align == "head":
                ts_align = sub_after["timestamp"].iloc[:n_pred].to_numpy()
            else:  # tail
                ts_align = sub_after["timestamp"].iloc[-n_pred:].to_numpy()

            d_out = d_out.copy()
            d_out["timestamp"] = ts_align
        else:
            # clean
            d_out["timestamp"] = pd.to_datetime(d_out["timestamp"], errors="coerce")
            d_out = d_out.dropna(subset=["timestamp"])
 # forecastfileregionnotcanfilter
            d_out = d_out.sort_values("timestamp")

        # ensure region col
        d_out["region"] = region
        d_out = d_out[["region","timestamp", pred_col]].rename(columns={pred_col: args.pred_col_name})

        # sanity
        dup_cnt = d_out.duplicated(subset=["region","timestamp"]).sum()
        if dup_cnt:
            print(f"[WARN] {p.name}: found {dup_cnt} duplicate timestamps for region={region}; keeping last.")
            d_out = d_out.drop_duplicates(subset=["region","timestamp"], keep="last")

        print(f"[OK]  {p.name}: rows={len(d_out)}, time_range=({d_out['timestamp'].min()} → {d_out['timestamp'].max()})")
        parts.append(d_out)

    # concat all regions
    preds_all = pd.concat(parts, ignore_index=True)
    preds_all = preds_all.sort_values(["region","timestamp"]).reset_index(drop=True)

    # merge back
    merged = df.merge(preds_all, on=["region","timestamp"], how="left", suffixes=("", "_new"))
 # alreadyhas tft_pred 
    tgt = args.pred_col_name
    new = tgt
    if tgt in df.columns:
        merged[tgt] = np.where(merged[new].notna(), merged[new], merged[tgt])
 # alreadywrite cols

    merged.to_csv(out_path, index=False)

 # stats
    nonnull = merged[tgt].notna().sum()
    by_region = merged[["region", tgt]].assign(nn=lambda x: x[tgt].notna()).groupby("region")["nn"].sum().astype(int)
    print(f"[DONE] wrote: {out_path}")
    print(f"[STATS] non-null '{tgt}' rows total = {nonnull}")
    print("[STATS] by region (non-null rows):")
    for r, c in by_region.items():
        print(f"  - {r}: {c}")


if __name__ == "__main__":
    main()
