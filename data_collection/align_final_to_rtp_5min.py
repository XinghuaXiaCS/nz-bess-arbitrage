# -*- coding: utf-8 -*-
"""
align_final_to_rtp_5min.py
Upsample Final (30-min) to 5-min and align/merge with RTP (5-min) on the same time axis and nodes.

Usage example:
python align_final_to_rtp_5min.py \
  --rtp   data/emi_rtp_202401.csv \
  --final data/emi_final_202401.csv \
  --out   data/emi_merged_5min_202401.csv \
  --nodes HAY2201,OTA0331 \
  --join inner

Dependencies: pandas, numpy
pip install pandas numpy
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
from typing import Iterable, Optional, List


# ---------- function ----------

def _std_rename(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common column names to: Date, TP, Node, Price_$perMWh, Timestamp"""
    df = df.copy()
    rename = {
 # /
        "TradingDate": "Date",
        "trading_date": "Date",
        "Trading_date": "Date",
        "TRADING_DATE": "Date",

        "TradingPeriod": "TP",
        "trading_period": "TP",
        "Trading_period": "TP",
        "TRADING_PERIOD": "TP",

 # node
        "PointOfConnection": "Node",
        "point_of_connection": "Node",
        "Poc": "Node",
        "poc": "Node",
        "NODE": "Node",

        # Price
        "DollarsPerMegawattHour": "Price_$perMWh",
        "Price": "Price_$perMWh",
        "PRICE": "Price_$perMWh",
        "price": "Price_$perMWh",

 # 
        "TradingTimestamp": "Timestamp",
        "trading_timestamp": "Timestamp",
        "Datetime": "Timestamp",
        "datetime": "Timestamp",
        "timestamp": "Timestamp",
        "TIMESTAMP": "Timestamp",
    }
    for k, v in rename.items():
        if k in df.columns and v not in df.columns:
            df = df.rename(columns={k: v})
    return df


def _ensure_timestamp(df: pd.DataFrame, expect_5min: bool) -> pd.DataFrame:
    """
    If Timestamp exists → parse as datetime;
    Otherwise construct from Date + TP:
      - expect_5min=True  => TP=1..288 (5-min)
      - expect_5min=False => TP=1..48  (30-min)
    """
    df = df.copy()

    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    else:
        if "Date" not in df.columns or "TP" not in df.columns:
            raise ValueError("Missing Timestamp and no (Date, TP), cannot construct timestamp.")
        day0 = pd.to_datetime(df["Date"], errors="coerce")
        tp = pd.to_numeric(df["TP"], errors="coerce").astype("Int64")
        if expect_5min:
            delta_min = (tp - 1) * 5
        else:
            delta_min = (tp - 1) * 30
        df["Timestamp"] = day0 + pd.to_timedelta(delta_min, unit="m")

 # rows
    df = df[~df["Timestamp"].isna()].copy()
    return df


def _expand_final_30m_to_5m(df_final_30m: pd.DataFrame) -> pd.DataFrame:
    """
    Expand Final (30m) prices to 5m:
    - Input must contain: Timestamp, Price_$perMWh, Node (optional)
    - Output contains: Timestamp, FinalPrice_30m, FinalPrice_5m, Node (if present)
    """
    need = ["Timestamp", "Price_$perMWh"]
    for c in need:
        if c not in df_final_30m.columns:
 raise ValueError(f"Final data cols{c}")

    df30 = df_final_30m.copy()
    df30 = df30.rename(columns={"Price_$perMWh": "FinalPrice_30m"})

    # Replicate each half-hour to 6 five-minute points (0,5,10,15,20,25)
    rep_idx = np.repeat(df30.index.values, 6)
    df5 = df30.loc[rep_idx].copy()
    offsets = np.tile(np.arange(0, 30, 5), int(len(df30)))
    df5["Timestamp"] = pd.to_datetime(df5["Timestamp"]) + pd.to_timedelta(offsets, unit="m")
    df5["FinalPrice_5m"] = df5["FinalPrice_30m"]

    keep = ["Timestamp", "FinalPrice_30m", "FinalPrice_5m"]
    if "Node" in df5.columns:
        keep.insert(1, "Node")
    df5 = df5[keep].reset_index(drop=True)
    return df5


def _dedupe_sort(df: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    """Deduplicate and sort by key"""
    df = df.copy()
    if all(k in df.columns for k in keys):
        df = df.drop_duplicates(subset=keys).sort_values(keys).reset_index(drop=True)
    else:
        df = df.sort_values([k for k in keys if k in df.columns]).reset_index(drop=True)
    return df


# ---------- ----------

def align_and_merge(
    rtp_csv: str,
    final_csv: str,
    out_csv: str,
    nodes: Optional[Iterable[str]] = None,
    join: str = "outer",
):
    """
 params
      rtp_csv   : 5-min RTP (output of emi_dispatch_prices_downloader)
      final_csv : 30-min Final (output of emi_final_prices_downloader)
      out_csv   : output CSV
      nodes     : optional, node filter (list)
      join      : merge method (outer/inner/left/right)
    """
 # readandstandardize
    rtp = pd.read_csv(rtp_csv)
    fin = pd.read_csv(final_csv)
    rtp = _std_rename(rtp)
    fin = _std_rename(fin)

 # nodefilter
    if nodes:
        nodes = set(str(x) for x in nodes)
        if "Node" in rtp.columns:
            rtp = rtp[rtp["Node"].astype(str).isin(nodes)]
        if "Node" in fin.columns:
            fin = fin[fin["Node"].astype(str).isin(nodes)]

 # /
    rtp = _ensure_timestamp(rtp, expect_5min=True)
    fin = _ensure_timestamp(fin, expect_5min=False)

 # colsprice
    if "Price_$perMWh" not in rtp.columns:
 raise ValueError("RTP price cols Price_$perMWh")
    rtp = rtp.rename(columns={"Price_$perMWh": "RTP_5m"})

    if "Price_$perMWh" not in fin.columns:
 raise ValueError("Final price cols Price_$perMWh")

 # Final to 5m
    fin5 = _expand_final_30m_to_5m(fin)

 # Timestamp + Nodehas Node
    on_cols = ["Timestamp"]
    if "Node" in rtp.columns and "Node" in fin5.columns:
        on_cols = ["Timestamp", "Node"]

 # sortcan m:m merge duplicate
    rtp = _dedupe_sort(rtp, on_cols)
    fin5 = _dedupe_sort(fin5, on_cols)

 # merge
    how = join.lower()
    if how not in ("outer", "inner", "left", "right"):
        how = "outer"

    merged = pd.merge(rtp, fin5, on=on_cols, how=how, validate="m:m")
    merged = merged.sort_values(on_cols).reset_index(drop=True)

 # raw Date/TPhasnotand
 # notcanbelow rows
    for c in ["Date", "TP"]:
        if c in rtp.columns and c not in merged.columns:
 merged[c] = np.nan # cols
 # final cols
    preferred_order = [c for c in ["Timestamp", "Node", "RTP_5m", "FinalPrice_30m", "FinalPrice_5m", "Date", "TP"] if c in merged.columns]
    other_cols = [c for c in merged.columns if c not in preferred_order]
    merged = merged[preferred_order + other_cols]

 # missing
    miss_rtp = merged["RTP_5m"].isna().mean() if "RTP_5m" in merged.columns else 1.0
    miss_fin = merged["FinalPrice_5m"].isna().mean() if "FinalPrice_5m" in merged.columns else 1.0
 print(f"[INFO] mergedone{len(merged):,} rowsRTP missing={miss_rtp:.1%}Final(5m) missing={miss_fin:.1%}")

 # 
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    merged.to_csv(out_csv, index=False, encoding="utf-8-sig")
 print(f"[OK] save{out_csv} cols{list(merged.columns)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtp", required=True, help="RTP 5-min CSV (output of emi_dispatch_prices_downloader)")
    ap.add_argument("--final", required=True, help="Final 30-min CSV (output of emi_final_prices_downloader)")
    ap.add_argument("--out", required=True, help="Output merged CSV path")
    ap.add_argument("--nodes", default="", help="Comma-separated list of nodes (optional)")
    ap.add_argument("--join", default="outer", help="Merge method: outer/inner/left/right (default: outer)")
    args = ap.parse_args()

    out_path = args.out
    if os.path.isdir(out_path):
        out_path = os.path.join(out_path, "emi_merged_5min.csv")
    elif not out_path.lower().endswith(".csv"):
        out_dir = os.path.dirname(out_path)
        out_base = os.path.basename(out_path)
        out_path = os.path.join(out_dir or ".", f"{out_base}.csv")

    nodes = [x.strip() for x in args.nodes.split(",") if x.strip()] or None
    align_and_merge(args.rtp, args.final, out_path, nodes=nodes, join=args.join)


if __name__ == "__main__":
    main()
