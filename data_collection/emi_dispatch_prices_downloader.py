# -*- coding: utf-8 -*-
# emi_dispatch_prices_downloader.py
# downloadmerge EMI 5 mindispatchDispatch/Real-time Price, RTP
# priority ByMonthYYYYMM_DispatchEnergyPrices.csvfailed + + csv/zip
#
# Usage example:
#   python emi_dispatch_prices_downloader.py --start 2024-01-01 --end 2024-01-31 --out data/emi_rtp_202401.csv
#   python emi_dispatch_prices_downloader.py --start 2024-01-01 --end 2024-12-31 --nodes OTA2201 --out data/emi_rtp_2024.csv

import io
import os
import sys
import zipfile
import argparse
import datetime as dt
from typing import List, Optional

import pandas as pd
import requests

# ------- path -------
# ByMonthand EMI 
BYMONTH_BASES = [
    "https://www.ea.govt.nz/industry/x-data-and-insights/datasets/Datasets/Wholesale/DispatchAndPricing/DispatchEnergyPrices/ByMonth",
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/DispatchAndPricing/DispatchEnergyPrices/ByMonth",
]

# Daily EMI dir and EA 
DAILY_BASES = [
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/DispatchAndPricing/DispatchEnergyPrices",
    "https://www.ea.govt.nz/industry/x-data-and-insights/datasets/Datasets/Wholesale/DispatchAndPricing/DispatchEnergyPrices",
]


def _dates(s: str, e: str) -> List[dt.date]:
    sd = dt.datetime.strptime(s, "%Y-%m-%d").date()
    ed = dt.datetime.strptime(e, "%Y-%m-%d").date()
    if ed < sd:
        raise ValueError("end date must be >= start date")
    d, out = sd, []
    while d <= ed:
        out.append(d)
        d += dt.timedelta(days=1)
    return out


def _fetch_month(year: int, month: int, sess: requests.Session) -> pd.DataFrame:
    """
 downloadyearmonth ByMonth summaryYYYYMM_DispatchEnergyPrices.csv
    """
    ym = f"{year}{month:02d}"
 filename = f"{ym}_DispatchEnergyPrices.csv" # ByMonth .csv
    last_err = None

    for base in BYMONTH_BASES:
        base = base.rstrip("/")
        url = f"{base}/{filename}"
        try:
            r = sess.get(url, timeout=60)
            if r.status_code == 200 and r.content:
                df = pd.read_csv(io.BytesIO(r.content))
                df["source_url"] = url
                print(f"[OK] ByMonth {ym} <- {url}")
                return df
            else:
                last_err = f"{r.status_code} @ {url}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e} @ {url}"

    raise FileNotFoundError(f"ByMonth not found for {ym}. Last error: {last_err}")


def _fetch_one(day: dt.date, sess: requests.Session) -> pd.DataFrame:
    """
 downloadfile
    - {ymd}_DispatchEnergyPrices.(csv|zip)
    - DispatchEnergyPrices_{ymd}.(csv|zip)
 dir
    - /{year}/
 - /{year}/{month}/ 
    """
    y = day.year
    m = f"{day.month:02d}"
    ymd = day.strftime("%Y%m%d")

    stems = [
 f"{ymd}_DispatchEnergyPrices", # inEMI in
 f"DispatchEnergyPrices_{ymd}", # 
    ]

 # “yeardir”as"year/month"as
    prefixes = []
    for base in [
        "https://www.emi.ea.govt.nz/Wholesale/Datasets/DispatchAndPricing/DispatchEnergyPrices",
        "https://www.ea.govt.nz/industry/x-data-and-insights/datasets/Datasets/Wholesale/DispatchAndPricing/DispatchEnergyPrices",
    ]:
        b = base.rstrip("/")
 prefixes.append(f"{b}/{y}") # ✅ yeardir
 prefixes.append(f"{b}/{y}/{m}") # year/month

    tried, last_err = [], None

    def try_url(url: str):
        nonlocal last_err
        r = sess.get(url, timeout=60)
        if r.status_code == 200 and r.content:
            if url.lower().endswith(".csv"):
                df = pd.read_csv(io.BytesIO(r.content))
            else:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    name = next((n for n in zf.namelist() if n.lower().endswith(".csv")), None)
                    if not name:
                        raise RuntimeError(f"ZIP has no CSV: {url}")
                    with zf.open(name) as f:
                        df = pd.read_csv(f)
            df["source_url"] = url
            print(f"[OK] Daily {day} <- {url}")
            return df
        else:
            last_err = f"{r.status_code} @ {url}"
        return None

    for pref in prefixes:
        for stem in stems:
            for ext in (".csv", ".zip"):
                url = f"{pref}/{stem}{ext}"
                tried.append(url)
                try:
                    df = try_url(url)
                    if df is not None:
                        return df
                except Exception as e:
                    last_err = f"{type(e).__name__}: {e} @ {url}"

    raise FileNotFoundError(
        f"No daily file for {ymd}.\nLast error: {last_err}\nTried:\n  " + "\n  ".join(tried[-8:])
    )



def download_dispatch_prices(start: str, end: str,
                             node_filter: Optional[List[str]] = None) -> pd.DataFrame:
    """
 download [start, end] range DispatchEnergyPrices5 min
    ByMonth first, then daily; merge and normalize column names.
    """
    dates = _dates(start, end)
    ym_keys = sorted({(d.year, d.month) for d in dates})

    all_df = []
    with requests.Session() as s:
        for (yy, mm) in ym_keys:
            try:
                df_m = _fetch_month(yy, mm, s)
                all_df.append(df_m)
            except Exception as e_month:
                print(f"[WARN] ByMonth {yy}-{mm:02d} failed: {e_month}. Fallback to daily...", file=sys.stderr)
                month_days = [d for d in dates if d.year == yy and d.month == mm]
                for d in month_days:
                    try:
                        df_d = _fetch_one(d, s)
                        all_df.append(df_d)
                    except Exception as e_day:
                        print(f"[WARN] {d}: {e_day}", file=sys.stderr)

    if not all_df:
        raise RuntimeError("No data downloaded in the given range (both ByMonth and daily failed).")

    out = pd.concat(all_df, ignore_index=True)

 # colsand final 
    rename = {
        "TradingDate": "Date",
        "TradingPeriod": "TP",
        "PointOfConnection": "Node",
        "DollarsPerMegawattHour": "Price_$perMWh",
        "Price": "Price_$perMWh",
        "TradingTimestamp": "Timestamp",
        "trading_timestamp": "Timestamp",
    }
    for k, v in rename.items():
        if k in out.columns and v not in out.columns:
            out = out.rename(columns={k: v})

    # Node filter (optional)
    if node_filter and "Node" in out.columns:
        out = out[out["Node"].astype(str).isin(set(node_filter))]

    # Sort
    sort_cols = [c for c in ["Date", "TP", "Node"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD")
 ap.add_argument("--out", required=True, help="output CSV filepath .csv ")
    ap.add_argument("--nodes", default="", help="Comma-separated list of nodes (optional)")
    args = ap.parse_args()

 # isdirorhas .csv file
    out_path = args.out
    if os.path.isdir(out_path):
        out_path = os.path.join(out_path, "emi_rtp_merged.csv")
    elif not out_path.lower().endswith(".csv"):
        out_dir = os.path.dirname(out_path)
        out_base = os.path.basename(out_path)
        out_path = os.path.join(out_dir or ".", f"{out_base}.csv")

    nodes = [x.strip() for x in args.nodes.split(",") if x.strip()] or None
    df = download_dispatch_prices(args.start, args.end, node_filter=nodes)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved {len(df):,} rows → {out_path}")


if __name__ == "__main__":
    main()
