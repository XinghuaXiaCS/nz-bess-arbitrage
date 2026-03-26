# save as: build_location_mapping_2024_from_single_table.py
# -*- coding: utf-8 -*-
"""
 2024 year CNI->itsregion (hour × season) 
ininputread CNI forecast cols tft_pred USI/UNI/LNI/LSI forecast

input
- region USI/UNI/LNI/LSI/CNI
- timestamp hours
- price_NZ$/MWh price colscan --price_col 
- tft_pred CNI forecast cols colscan --pred_col 

output
- mapping_spread_median_2024.csv
- mapping_spread_mean_2024.csv
- fallback_*_2024.csv
- mapped_prices_from_cni_pred.csv CNI tft_pred to USI/UNI/LNI/LSI
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

REGIONS = ["USI", "UNI", "LNI", "LSI", "CNI"]

def nz_season(month: int) -> str:
 # 
 if month in (12, 1, 2): return "DJF" # 
 if month in (3, 4, 5): return "MAM" # 
 if month in (6, 7, 8): return "JJA" # 
 return "SON" # 

def canonicalize(df: pd.DataFrame, price_col: str, pred_col: str) -> pd.DataFrame:
    d = df.copy()
 # colsregion / timestamp / price / pred
    if "region" not in d.columns:
 # 
        cand = [c for c in d.columns if c.lower().strip() in {"region", "zone", "node"}]
 if not cand: raise ValueError(" region cols")
        d = d.rename(columns={cand[0]:"region"})
    if "timestamp" not in d.columns:
        cand = [c for c in d.columns if c.lower().strip() in {"timestamp", "time", "datetime"}]
 if not cand: raise ValueError(" timestamp cols")
        d = d.rename(columns={cand[0]:"timestamp"})
    if price_col not in d.columns:
 # price cols
        cand = [c for c in d.columns if c.lower().strip() in
                {"price_nz$/mwh", "price", "price_nzd/mwh", "price_nzd_mwh"}]
        if not cand:
 raise ValueError(f"nottoprice cols {price_col}failed")
        price_col = cand[0]
    if pred_col not in d.columns:
 raise ValueError(f"nottoforecast cols {pred_col}")

    d = d.rename(columns={price_col: "price_real", pred_col: "price_pred"})
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    d = d.dropna(subset=["region", "timestamp"]).reset_index(drop=True)
    d["region"] = d["region"].astype(str).str.strip().str.upper()

 # value
    d["price_real"] = pd.to_numeric(d["price_real"], errors="coerce")
    d["price_pred"] = pd.to_numeric(d["price_pred"], errors="coerce")
    return d

def ensure_hourly(d: pd.DataFrame) -> pd.DataFrame:
    x = d.copy()
 # inhours/minto
    if x["timestamp"].dt.minute.any() or x["timestamp"].dt.second.any():
        num_cols = []
        if "price_real" in x.columns: num_cols.append("price_real")
        if "price_pred" in x.columns: num_cols.append("price_pred")
        x["timestamp"] = x["timestamp"].dt.floor("h")
        x = (x.groupby(["region", "timestamp"], as_index=False)[num_cols].mean())
 # region 
    x = x[x["region"].isin(REGIONS)].copy()
    return x

def build_spread_mapping_2024(df_hist: pd.DataFrame):
    """
 2024 yearprice
      - mapping_median (region,hour,season,spread)
 - mapping_mean ()
 layerhour global 
    """
    d = df_hist.copy()
    d = d.dropna(subset=["price_real"])
    d["year"] = d["timestamp"].dt.year
    d = d[d["year"] == 2024].copy()
    if d.empty:
 raise ValueError("2024 yearpricedata")

    piv = (d.pivot_table(index="timestamp", columns="region", values="price_real", aggfunc="mean")
             .sort_index())
    if "CNI" not in piv.columns:
 raise ValueError("price CNI")

    rows = []
    for r in REGIONS:
        if r == "CNI":
            continue
        if r not in piv.columns:
            continue
        spread = piv[r] - piv["CNI"]
        tmp = pd.DataFrame({
            "timestamp": spread.index,
            "region": r,
            "spread": spread.values
        })
        rows.append(tmp)
    if not rows:
 raise ValueError("hascancompute region-")

    long_spread = pd.concat(rows, ignore_index=True)
    long_spread = long_spread[np.isfinite(long_spread["spread"])]

    long_spread["hour"]   = long_spread["timestamp"].dt.hour
    long_spread["season"] = long_spread["timestamp"].dt.month.apply(nz_season)

    mapping_median = (long_spread.groupby(["region", "hour", "season"], as_index=False)
                      .agg(spread=("spread", "median")))
    mapping_mean = (long_spread.groupby(["region", "hour", "season"], as_index=False)
                    .agg(spread=("spread", "mean")))
    fb_hour_median = (long_spread.groupby(["region", "hour"], as_index=False)
                      .agg(spread=("spread", "median")))
    fb_hour_mean = (long_spread.groupby(["region", "hour"], as_index=False)
                    .agg(spread=("spread", "mean")))
    fb_global_median = (long_spread.groupby(["region"], as_index=False)
                        .agg(spread=("spread", "median")))
    fb_global_mean = (long_spread.groupby(["region"], as_index=False)
                      .agg(spread=("spread", "mean")))
    return (mapping_median, mapping_mean,
            fb_hour_median, fb_hour_mean,
            fb_global_median, fb_global_mean)

def _merge_spread(region, hour, season, map_hs, fb_h, fb_g):
    # ① hour×season → ② hour → ③ global
    hit = map_hs[(map_hs["region"]==region) & (map_hs["hour"]==hour) & (map_hs["season"]==season)]
    if len(hit): return float(hit["spread"].iloc[0])
    hit = fb_h[(fb_h["region"]==region) & (fb_h["hour"]==hour)]
    if len(hit): return float(hit["spread"].iloc[0])
    hit = fb_g[(fb_g["region"]==region)]
    if len(hit): return float(hit["spread"].iloc[0])
    return 0.0

def apply_mapping_from_same_table(df_all: pd.DataFrame,
                                  pred_region="CNI", use="median",
                                  map_med=None, map_mean=None,
                                  fb_h_med=None, fb_h_mean=None,
                                  fb_g_med=None, fb_g_mean=None):
    """
 in region==pred_region price_pred rowsas CNI forecast
 hour×season its 4 forecast
    """
    d = df_all.copy()
    d_pred_src = d[(d["region"]==pred_region) & np.isfinite(d["price_pred"])][["timestamp","price_pred"]].dropna()
    if d_pred_src.empty:
 raise ValueError(f"ininputnotto {pred_region} forecastprice_pred")

    d_pred_src = d_pred_src.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    d_pred_src["hour"] = d_pred_src["timestamp"].dt.hour
    d_pred_src["season"] = d_pred_src["timestamp"].dt.month.apply(nz_season)

    targets = [r for r in REGIONS if r != pred_region]
    out_frames = []
    for r in targets:
        spreads = []
        for h, s in zip(d_pred_src["hour"].values, d_pred_src["season"].values):
            if use == "median":
                sp = _merge_spread(r, h, s, map_med, fb_h_med, fb_g_med)
            else:
                sp = _merge_spread(r, h, s, map_mean, fb_h_mean, fb_g_mean)
            spreads.append(sp)
        pred = d_pred_src["price_pred"].values + np.array(spreads, dtype=float)
        out = pd.DataFrame({
            "timestamp": d_pred_src["timestamp"].values,
            "region": r,
            "price_pred_mapped": pred
        })
        out_frames.append(out)
    return pd.concat(out_frames, ignore_index=True)

def main():
    ap = argparse.ArgumentParser()
 ap.add_argument("--input_csv", required=True, help="and CNI forecast cols")
    ap.add_argument("--outdir", required=True)
 ap.add_argument("--price_col", default="price_NZ$/MWh", help=" cols price_NZ$/MWh")
 ap.add_argument("--pred_col", default="tft_pred", help="CNI forecast cols tft_pred")
 ap.add_argument("--pred_region", default="CNI", help="forecastregion CNI")
 ap.add_argument("--use", choices=["median","mean"], default="median", help=" median/mean ")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv, low_memory=False)
    df = canonicalize(df, price_col=args.price_col, pred_col=args.pred_col)
    df = ensure_hourly(df)

 # 2024 
    (map_med, map_mean,
     fb_h_med, fb_h_mean,
     fb_g_med, fb_g_mean) = build_spread_mapping_2024(df[["region","timestamp","price_real"]])

    map_med.to_csv(outdir / "mapping_spread_median_2024.csv", index=False)
    map_mean.to_csv(outdir / "mapping_spread_mean_2024.csv", index=False)
    fb_h_med.to_csv(outdir / "fallback_hour_median_2024.csv", index=False)
    fb_h_mean.to_csv(outdir / "fallback_hour_mean_2024.csv", index=False)
    fb_g_med.to_csv(outdir / "fallback_global_median_2024.csv", index=False)
    fb_g_mean.to_csv(outdir / "fallback_global_mean_2024.csv", index=False)

 # CNI forecastits 4 forecast
    mapped = apply_mapping_from_same_table(
        df, pred_region=args.pred_region, use=args.use,
        map_med=map_med, map_mean=map_mean,
        fb_h_med=fb_h_med, fb_h_mean=fb_h_mean,
        fb_g_med=fb_g_med, fb_g_mean=fb_g_mean
    )
    mapped.to_csv(outdir / "mapped_prices_from_cni_pred.csv", index=False)

 print("[OK] andforecastalreadyoutputto", outdir)

if __name__ == "__main__":
    main()
