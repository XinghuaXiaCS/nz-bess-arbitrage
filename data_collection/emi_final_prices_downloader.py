# emi_final_prices_downloader.py
# downloadmerge EMI Final Energy Pricesfinal30 min
# priority ByMonthYYYYMM_FinalEnergyPrices.csvfaileddownload
#
# Usage example:
#   python emi_final_prices_downloader.py --start 2024-01-01 --end 2024-03-31 --out data/emi_final_Q1_2024.csv
#   python emi_final_prices_downloader.py --start 2024-01-01 --end 2024-01-31 --nodes HAY2201,OTA0331 --out data/emi_final_202401_nodes.csv
#
# 
# - monthcan ByMonth filethisto daily
# - /dir ZIPits CSV
# - notyear/stage colscanhasalready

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
# ByMonthand EMI can Azure Blob
BYMONTH_BASES = [
    "https://www.ea.govt.nz/industry/x-data-and-insights/datasets/Datasets/Wholesale/DispatchAndPricing/FinalEnergyPrices/ByMonth",
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/DispatchAndPricing/FinalEnergyPrices/ByMonth",
]

# Daily EMI dir and EA 
DAILY_BASES = [
    "https://www.emi.ea.govt.nz/Wholesale/Datasets/DispatchAndPricing/FinalEnergyPrices",
    "https://www.ea.govt.nz/industry/x-data-and-insights/datasets/Datasets/Wholesale/DispatchAndPricing/FinalEnergyPrices",
]


def _dates(s: str, e: str) -> List[dt.date]:
    sd = dt.datetime.strptime(s, "%Y-%m-%d").date()
    ed = dt.datetime.strptime(e, "%Y-%m-%d").date()
    if ed < sd:
        raise ValueError("end date must be >= start date")
    d = sd
    out = []
    while d <= ed:
        out.append(d)
        d += dt.timedelta(days=1)
    return out


def _fetch_month(year: int, month: int, sess: requests.Session) -> pd.DataFrame:
    """
 downloadyearmonth ByMonth summaryYYYYMM_FinalEnergyPrices.csv
    """
    ym = f"{year}{month:02d}"
 filename = f"{ym}_FinalEnergyPrices.csv" # ByMonth .csv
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


def _fetch_one(day: dt.date, sess: requests.Session, allow_interim: bool = False) -> pd.DataFrame:
    """
 download
    - /YYYY/MM/ YYYYMMDD_FinalEnergyPrices.(csv|zip)
    - /YYYY/MM/ FinalEnergyPrices_YYYYMMDD.(csv|zip)
 can allow_interim=True in final notin *_IInterim
    """
    y = day.year
    m = f"{day.month:02d}"
    ymd = day.strftime("%Y%m%d")

    stems_final = [
 f"{ymd}_FinalEnergyPrices", # in
 f"FinalEnergyPrices_{ymd}", # in
    ]
 stems_interim = [s + "_I" for s in stems_final] # Interim file

    tried = []
    last_err = None

    def try_url(url: str):
        nonlocal last_err
        r = sess.get(url, timeout=60)
        if r.status_code == 200 and r.content:
            if url.lower().endswith(".csv"):
                df = pd.read_csv(io.BytesIO(r.content))
            else:  # zip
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

    for base in DAILY_BASES:
        prefix = f"{base.rstrip('/')}/{y}/{m}"

        # Final
        for stem in stems_final:
            for ext in (".csv", ".zip"):
                url = f"{prefix}/{stem}{ext}"
                tried.append(url)
                try:
                    df = try_url(url)
                    if df is not None:
                        return df
                except Exception as e:
                    last_err = f"{type(e).__name__}: {e} @ {url}"

 # Interimcan
        if allow_interim:
            for stem in stems_interim:
                for ext in (".csv", ".zip"):
                    url = f"{prefix}/{stem}{ext}"
                    tried.append(url)
                    try:
                        df = try_url(url)
                        if df is not None:
                            print(f"[INFO] Used INTERIM for {ymd}")
                            return df
                    except Exception as e:
                        last_err = f"{type(e).__name__}: {e} @ {url}"

    raise FileNotFoundError(
        f"No daily file for {ymd}.\nLast error: {last_err}\nTried:\n  " + "\n  ".join(tried[-8:])
    )


def download_final_prices(start: str, end: str,
                          node_filter: Optional[List[str]] = None,
                          allow_interim: bool = False) -> pd.DataFrame:
    """
 download [start, end] range Final Energy Prices
    ByMonth first, then daily; merge and normalize column names.
    """
    dates = _dates(start, end)
    ym_keys = sorted({(d.year, d.month) for d in dates})

    all_df = []
    with requests.Session() as s:
        for (yy, mm) in ym_keys:
            try:
 # prioritymonth
                df_m = _fetch_month(yy, mm, s)
                all_df.append(df_m)
            except Exception as e_month:
                print(f"[WARN] ByMonth {yy}-{mm:02d} failed: {e_month}. Fallback to daily...", file=sys.stderr)
 # thismonth file
                month_days = [d for d in dates if d.year == yy and d.month == mm]
                for d in month_days:
                    try:
                        df_d = _fetch_one(d, s, allow_interim=allow_interim)
                        all_df.append(df_d)
                    except Exception as e_day:
                        print(f"[WARN] {d}: {e_day}", file=sys.stderr)

    if not all_df:
        raise RuntimeError("No data downloaded in the given range (both ByMonth and daily failed).")

    out = pd.concat(all_df, ignore_index=True)

    # Normalize column names
    rename = {
        "TradingDate": "Date",
        "TradingPeriod": "TP",
        "PointOfConnection": "Node",
        "DollarsPerMegawattHour": "Price_$perMWh",
        "Price": "Price_$perMWh"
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
 ap.add_argument("--out", required=True, help="output CSV filepath")
    ap.add_argument("--nodes", default="", help="Comma-separated list of nodes (optional)")
    ap.add_argument("--allow_interim", action="store_true",
 help="month final notcan *_IInterimfile")
    args = ap.parse_args()

    nodes = [x.strip() for x in args.nodes.split(",") if x.strip()] or None
    df = download_final_prices(args.start, args.end, node_filter=nodes, allow_interim=args.allow_interim)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved {len(df):,} rows → {args.out}")


if __name__ == "__main__":
    main()
