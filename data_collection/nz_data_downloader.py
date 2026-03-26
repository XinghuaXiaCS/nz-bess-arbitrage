#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NZ Electricity Market Data Downloader (2014–2024) — resilient edition
- requests Retry 429/5xx retry
- get_with_retry ReadTimeout/ConnectionErrorretry
- timeoutfrom 60 to 180 s
- monthpriority + fallback downloadstrategy/
- filefailed warningnot

Output directory
./data/{prices,reserves,final_energy,generation_md,hvdc_flows,grid_offtake,forward,weather}
"""

import os
import sys
import time
import logging
import calendar
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Iterable, Tuple, Dict, List, Optional

import requests
import pandas as pd
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# --------------------------- config --------------------------- #

START = date(2014, 1, 1)
END   = date(2024, 12, 31)

OUTDIR = Path("./data").resolve()

REGION_COORDS = {
    "UNI": (-36.85, 174.76),  # Auckland
    "CNI": (-37.78, 175.28),  # Hamilton
    "LNI": (-41.28, 174.78),  # Wellington
    "USI": (-43.53, 172.63),  # Christchurch
    "LSI": (-45.88, 170.50),  # Dunedin
}

POWER_PARAMS = [
    "T2M", "T2M_MAX", "T2M_MIN",
    "WS2M", "RH2M", "PRECTOTCORR", "ALLSKY_SFC_SW_DWN",
]

UA = "nz-electricity-forecasting/1.1 (requests; resilient)"

REQ_TIMEOUT = 180  # Single request timeout (seconds)
SOFT_SLEEP  = 0.2  # Download interval (seconds)

# --------------------------- --------------------------- #

def month_iter(start: date, end: date) -> Iterable[Tuple[int, int]]:
    y, m = start.year, start.month
    while (y < end.year) or (y == end.year and m <= end.month):
        yield y, m
        if m == 12:
            y += 1; m = 1
        else:
            m += 1

def daterange(start: date, end: date) -> Iterable[date]:
    cur = start
    while cur <= end:
        yield cur
        cur += timedelta(days=1)

def mkdirp(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def session_with_retries() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA})

    # urllib3 Retry: auto-retry on 429/5xx (idempotent GET)
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=0.8,  # 0.8, 1.6, 3.2, ...
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s

def get_with_retry(sess: requests.Session, url: str, timeout: int = REQ_TIMEOUT,
                   attempts: int = 4, base_sleep: float = 1.0) -> Optional[requests.Response]:
    """
 retry ReadTimeout/ConnectionError layerretry
    """
    for i in range(1, attempts + 1):
        try:
            resp = sess.get(url, timeout=timeout, stream=True)
            # Some sites return 200 with empty content; check content length at outer level
            return resp
        except (requests.exceptions.ReadTimeout,
                requests.exceptions.ConnectTimeout,
                requests.exceptions.ConnectionError) as e:
            wait = base_sleep * (2 ** (i - 1))
            logging.warning("GET timeout/connection failed (attempt %d/%d): %s -> waiting %.1fs before retry",
                            i, attempts, url, wait)
            time.sleep(wait)
        except Exception as e:
            logging.warning("GET exception (no retry): %s  | %s", url, e)
            return None
    logging.error("All retry attempts failed: %s", url)
    return None

def save_bytes(resp: requests.Response, dest: Path) -> bool:
    try:
        mkdirp(dest.parent)
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
        return True
    except Exception as e:
        logging.warning("Save failed: %s | %s", dest, e)
        return False

def save_text(resp: requests.Response, dest: Path, encoding="utf-8") -> bool:
    try:
        mkdirp(dest.parent)
        dest.write_text(resp.text, encoding=encoding)
        return True
    except Exception as e:
        logging.warning("Save text failed: %s | %s", dest, e)
        return False

# ---------------------- EMI dataandreport ---------------------- #

EMI_BASE = "https://www.emi.ea.govt.nz"

EMI_GEN_MD = EMI_BASE + "/Wholesale/Datasets/Generation/Generation_MD/{yyyymm}_Generation_MD.csv"
EMI_HVDC  = EMI_BASE + "/Wholesale/Datasets/Metered_data/HVDC_Flows/{yyyymm}_HVDC_flows.csv"
EMI_GRIDX = EMI_BASE + "/Wholesale/Datasets/Metered_data/Grid_export/{yyyymm}_Grid_export.csv"

EMI_ENERGY_MONTHLY = (
    EMI_BASE + "/Wholesale/Datasets/DispatchAndPricing/FinalEnergyPrices/ByMonth/{yyyymm}_FinalEnergyPrices.csv"
)
EMI_RESERVE_MONTHLY = (
    EMI_BASE + "/Wholesale/Datasets/DispatchAndPricing/FinalReservePrices/ByMonth/{yyyymm}_FinalReservePrices.csv"
)

EMI_ENERGY_DAILY_PATTERNS = [
    EMI_BASE + "/Wholesale/Datasets/DispatchAndPricing/FinalEnergyPrices/{yyyymmdd}_FinalEnergyPrices.csv",
    EMI_BASE + "/Wholesale/Datasets/DispatchAndPricing/FinalEnergyPrices/{yyyymmdd}_FinalEnergyPrices_F.csv",
    EMI_BASE + "/Wholesale/Datasets/DispatchAndPricing/FinalEnergyPrices/{yyyymmdd}_FinalEnergyPrices_I.csv",
    EMI_BASE + "/Wholesale/Datasets/DispatchAndPricing/FinalEnergyPrices/{yyyymmdd}_FinalEnergyPrices_P.csv",
]
EMI_RESERVE_DAILY_PATTERNS = [
    EMI_BASE + "/Wholesale/Datasets/DispatchAndPricing/FinalReservePrices/{yyyymmdd}_FinalReservePrices.csv",
    EMI_BASE + "/Wholesale/Datasets/DispatchAndPricing/FinalReservePrices/{yyyymmdd}_FinalReservePrices_F.csv",
    EMI_BASE + "/Wholesale/Datasets/DispatchAndPricing/FinalReservePrices/{yyyymmdd}_FinalReservePrices_I.csv",
    EMI_BASE + "/Wholesale/Datasets/DispatchAndPricing/FinalReservePrices/{yyyymmdd}_FinalReservePrices_P.csv",
]

CSV_REPORT_URL_WPC = "https://www.emi.ea.govt.nz/Wholesale/Download/DataReport/CSV/W_P_C?_rsdr=D1&_si=v%7C4"
CSV_REPORT_URL_MAP = "https://www.emi.ea.govt.nz/Wholesale/Download/DataReport/CSV/4GS02J?_rsdr=D1&_si=v%7C4"
CSV_FORWARD_CURVES = "https://www.emi.ea.govt.nz/r/tjs1k?format=csv"

# ---------------------- downloadfunction ---------------------- #

def download_monthly_files(sess: requests.Session, pattern: str,
                           start: date, end: date, outdir: Path) -> List[Path]:
    saved = []
    for y, m in month_iter(start, end):
        yyyymm = f"{y:04d}{m:02d}"
        url = pattern.format(yyyymm=yyyymm)
        fn = url.split("/")[-1]
        dest = outdir / fn
        if dest.exists():
            continue
        resp = get_with_retry(sess, url)
        if resp and resp.status_code == 200 and int(resp.headers.get("Content-Length", "1")) > 0:
            if save_bytes(resp, dest):
                saved.append(dest)
        else:
            logging.warning("Missing monthly file: %s (%s)", url, getattr(resp, "status_code", "NA"))
        time.sleep(SOFT_SLEEP)
    return saved

def download_daily_first_ok(sess: requests.Session, patterns: List[str],
                            d: date, outdir: Path) -> Optional[Path]:
    yyyymmdd = d.strftime("%Y%m%d")
    for pat in patterns:
        url = pat.format(yyyymmdd=yyyymmdd)
        fn = url.split("/")[-1]
        dest = outdir / fn
        if dest.exists():
            return dest
        resp = get_with_retry(sess, url)
        if resp and resp.status_code == 200 and int(resp.headers.get("Content-Length", "1")) > 0:
            if save_bytes(resp, dest):
                return dest
        time.sleep(SOFT_SLEEP)
    logging.info("No file for date: %s", yyyymmdd)
    return None

def download_daily_range(sess: requests.Session, patterns: List[str],
                         start: date, end: date, outdir: Path) -> List[Path]:
    saved = []
    for d in daterange(start, end):
        p = download_daily_first_ok(sess, patterns, d, outdir)
        if p:
            saved.append(p)
    return saved

def download_report_csv(sess: requests.Session, csv_url: str, outpath: Path) -> Optional[Path]:
    resp = get_with_retry(sess, csv_url)
    if resp and resp.status_code == 200 and int(resp.headers.get("Content-Length", "1")) > 0:
        if save_bytes(resp, outpath):
            return outpath
    logging.warning("Report CSV unavailable: %s (%s)", csv_url, getattr(resp, "status_code", "NA"))
    return None

def download_monthly_first_then_daily(sess, monthly_pattern, daily_patterns,
                                      start, end, outdir) -> List[Path]:
    saved = []
    for y, m in month_iter(start, end):
        yyyymm = f"{y:04d}{m:02d}"
        url_m = monthly_pattern.format(yyyymm=yyyymm)
        fn_m = url_m.split("/")[-1]
        dest_m = outdir / fn_m
        got_month = False

        if not dest_m.exists():
            resp = get_with_retry(sess, url_m)
            if resp and resp.status_code == 200 and int(resp.headers.get("Content-Length", "1")) > 0:
                if save_bytes(resp, dest_m):
                    saved.append(dest_m)
                    got_month = True
            else:
                logging.info("No monthly file, falling back to daily: %s (%s)", url_m, getattr(resp, "status_code", "NA"))
        else:
            got_month = True

        if not got_month:
            first_day = date(y, m, 1)
            last_day = date(y, m, calendar.monthrange(y, m)[1])
            for d in daterange(first_day, last_day):
                got = download_daily_first_ok(sess, daily_patterns, d, outdir)
                if got:
                    saved.append(got)
    return saved

# ---------------------- NASA POWER (weather) ---------------------- #

def nasa_power_daily(sess: requests.Session, lat: float, lon: float,
                     start: date, end: date,
                     params: List[str]) -> pd.DataFrame:
    base = "https://power.larc.nasa.gov/api/temporal/daily/point"
    parms = ",".join(params)
    s = start.strftime("%Y%m%d")
    e = end.strftime("%Y%m%d")
    q = {
        "parameters": parms,
        "community": "ag",
        "longitude": f"{lon:.4f}",
        "latitude": f"{lat:.4f}",
        "start": s,
        "end": e,
        "format": "JSON",
    }
    # NASA POWER also uses get_with_retry
    resp = get_with_retry(sess, base, timeout=REQ_TIMEOUT, attempts=4, base_sleep=1.0)
    if resp is None:
        raise RuntimeError("NASA POWER service unavailable (multiple retry attempts failed)")
    # Request again with params (above was connectivity check; params can also be passed directly)
    resp = sess.get(base, params=q, timeout=REQ_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    dseries = data["properties"]["parameter"]
    # Get date keys from any parameter
    sample_param = next(iter(dseries.values()))
    keys = sorted(sample_param.keys())
    records = []
    for k in keys:
        row = {"date": datetime.strptime(k, "%Y%m%d").date()}
        for p in params:
            row[p] = dseries.get(p, {}).get(k, None)
        records.append(row)
    df = pd.DataFrame.from_records(records).sort_values("date")
    return df

def fetch_weather_all_regions(sess: requests.Session,
                              start: date, end: date,
                              outdir: Path) -> Dict[str, Path]:
    outpaths = {}
    for rid, (lat, lon) in REGION_COORDS.items():
        try:
            df = nasa_power_daily(sess, lat, lon, start, end, POWER_PARAMS)
            dest = outdir / f"weather_{rid}_{start}_{end}.csv"
            mkdirp(dest.parent)
            df.to_csv(dest, index=False)
            outpaths[rid] = dest
            time.sleep(SOFT_SLEEP)
        except Exception as e:
            logging.warning("Weather download failed (skipping region %s): %s", rid, e)
    return outpaths

# --------------------------- --------------------------- #

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sess = session_with_retries()

 # 1) regionreport
    mkdirp(OUTDIR / "prices")
    logging.info("Downloading regional price (trading period) report CSV ...")
    download_report_csv(sess, CSV_REPORT_URL_WPC, OUTDIR / "prices" / "regional_prices_tradingperiod.csv")
    logging.info("Downloading regional price (daily summary) report CSV ...")
    download_report_csv(sess, CSV_REPORT_URL_MAP, OUTDIR / "prices" / "regional_prices_daily_summary.csv")

 # 2) pricemonthpriorityfallback
    logging.info("Downloading reserve prices (monthly-first, daily-fallback) ...")
    mkdirp(OUTDIR / "reserves")
    download_monthly_first_then_daily(sess, EMI_RESERVE_MONTHLY, EMI_RESERVE_DAILY_PATTERNS,
                                      START, END, OUTDIR / "reserves")

 # 3) pricemonthpriorityfallback
    logging.info("Downloading final energy prices (monthly-first, daily-fallback) ...")
    mkdirp(OUTDIR / "final_energy")
    download_monthly_first_then_daily(sess, EMI_ENERGY_MONTHLY, EMI_ENERGY_DAILY_PATTERNS,
                                      START, END, OUTDIR / "final_energy")

 # 4) month
    logging.info("Downloading Generation_MD monthly files ...")
    download_monthly_files(sess, EMI_GEN_MD, START, END, OUTDIR / "generation_md")

 # 5) HVDCmonth
    logging.info("Downloading HVDC monthly files ...")
    download_monthly_files(sess, EMI_HVDC, START, END, OUTDIR / "hvdc_flows")

 # 6) Grid offtakemonth
    logging.info("Downloading Grid_export monthly files ...")
    download_monthly_files(sess, EMI_GRIDX, START, END, OUTDIR / "grid_offtake")

 # 7) price report CSV
    logging.info("Downloading forward price curves report CSV ...")
    mkdirp(OUTDIR / "forward")
    download_report_csv(sess, CSV_FORWARD_CURVES, OUTDIR / "forward" / "forward_price_curves.csv")

 # 8) weatherNASA POWER
    logging.info("Downloading NASA POWER weather (daily by region) ...")
    fetch_weather_all_regions(sess, START, END, OUTDIR / "weather")

    logging.info("All complete. Data saved to: %s", OUTDIR)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.exception("Execution failed: %s", e)
        sys.exit(1)
