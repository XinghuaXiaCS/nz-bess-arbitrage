#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
nz_data_complement.py — robust EMI downloader & parser

Downloads:
  1) Trading-period regional prices (W_P_C)
  2) Daily regional price summary (4GS02J) — fallback: aggregate from W_P_C
  3) Forward price curves (KOP4VM) for OTA/BEN, FUTURE, QTR, BASE

Key robustness:
  - requests.Session with retries & sensible headers
  - Detect HTML/redirect masquerading as CSV; auto-retry
  - parse_csv_bytes(): encoding fallback, header-row detection, delimiter sniffing,
    pandas engine='python' + on_bad_lines='skip'
  - Save raw responses to data/_debug/ on failure

Usage:
  python nz_data_complement.py --start 2014-01-01 --end 2024-12-31
"""

from __future__ import annotations
import io
import os
import sys
import csv
import time
import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple, List

import requests
import pandas as pd

# ---------------- Paths & constants ---------------- #
ROOT = Path("data")
PRICES_DIR = ROOT / "prices"
FWD_DIR    = ROOT / "forward"
DEBUG_DIR  = ROOT / "_debug"
for d in (PRICES_DIR, FWD_DIR, DEBUG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# EMI CSV endpoints
WPC_CSV = "https://www.emi.ea.govt.nz/Wholesale/Reports/W_P_C"  # add ?format=csv
MAP_CSV = "https://www.emi.ea.govt.nz/Wholesale/Download/DataReport/CSV/4GS02J"
FWD_CSV = "https://www.emi.ea.govt.nz/Forward%20markets/Download/DataReport/CSV/KOP4VM"

UA_HEADERS = {
    "User-Agent": "nz-data-complement/2.1 (+python requests)",
    "Accept": "text/csv, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}

ENCODINGS = ["utf-8-sig", "utf-8", "cp1252", "latin1"]
DELIMS_TRY = [",", ";", "\t"]

def ymd(dt: datetime) -> str:
    return dt.strftime("%Y%m%d")

def parse_date(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d")

def looks_like_html(b: bytes) -> bool:
    head = b[:512].lstrip().lower()
    try:
        txt = head.decode("utf-8", "ignore")
    except Exception:
        return False
    return txt.startswith("<!doctype html") or txt.startswith("<html")

def save_debug(content: bytes, name_hint: str):
    p = DEBUG_DIR / name_hint
    try:
        p.write_bytes(content)
    except Exception:
        pass
    print(f"DEBUG: saved raw to {p}")

# ---------------- HTTP with retries ---------------- #
def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(UA_HEADERS)
    return s

def get_bytes_with_retry(sess: requests.Session, url: str, params: dict | None = None,
                         timeout=60, max_retry=6, backoff=2.0) -> bytes:
    last_exc = None
    for i in range(max_retry):
        try:
            r = sess.get(url, params=params, timeout=timeout, allow_redirects=True)
            # Some EMI errors are 200 with HTML body
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            data = r.content or b""
            ctype = r.headers.get("Content-Type", "").lower()
            if "text/html" in ctype or looks_like_html(data):
                raise RuntimeError("Server returned HTML/error page")
            if len(data) < 16:
                raise RuntimeError("Very small response")
            return data
        except Exception as e:
            last_exc = e
            if i == max_retry - 1:
                break
            time.sleep(backoff * (i + 1))
    if last_exc:
        raise last_exc
    raise RuntimeError("Unknown download error")

# ---------------- CSV bytes -> DataFrame ---------------- #
def find_header_row(text: str) -> int:
    """
    For EMI CSV: prefer first row that startswith 'Period start' and contains 'Region' or 'Price'.
    Else, pick the row in first 80 lines that has most keywords and has a delimiter.
    """
    lines = text.splitlines()
    # first pass: strict rule
    for i, line in enumerate(lines[:80]):
        low = line.lower()
        if low.startswith("period start") and (("region" in low) or ("price" in low) or ("period end" in low)):
            return i
    # second pass: heuristic
    keys = ["region", "region id", "trading", "date", "period", "price", "start", "end"]
    best_i, best_score = 0, -1
    for i, line in enumerate(lines[:80]):
        low = line.lower()
        score = sum(k in low for k in keys)
        if score > best_score and ("," in line or ";" in line or "\t" in line):
            best_i, best_score = i, score
    return best_i

def sniff_delimiter(sample: str) -> Optional[str]:
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        return dialect.delimiter
    except Exception:
        return None

def parse_csv_bytes(content: bytes) -> pd.DataFrame:
    """
    Robust parser:
      - try encodings
      - find header row
      - try csv.Sniffer delimiter, fallback to common ones
      - pandas.read_csv(engine='python', on_bad_lines='skip')
    """
    last_err = None
    for enc in ENCODINGS:
        try:
            text = content.decode(enc, errors="ignore")
        except Exception as e:
            last_err = e
            continue
        header_row = find_header_row(text)
        # sample for delimiter sniff
        sample = "\n".join(text.splitlines()[header_row: header_row+30])
        delim = sniff_delimiter(sample)
        delims = ([delim] if delim else []) + [d for d in DELIMS_TRY if d != delim]
        for sep in delims:
            try:
                buf = io.StringIO(text)
                df = pd.read_csv(
                    buf,
                    engine="python",
                    sep=sep,
                    header=header_row,
                    on_bad_lines="skip",
                )
                if df.shape[1] <= 1:
                    raise ValueError("single-column parse")
                df.columns = [str(c).strip() for c in df.columns]
                # drop empty-all columns
                empties = [c for c in df.columns if df[c].isna().all()]
                if empties:
                    df = df.drop(columns=empties)
                return df
            except Exception as e:
                last_err = e
                continue
    raise RuntimeError(f"Failed to parse CSV bytes; last error: {last_err}")

# ---------------- Builders ---------------- #
def download_wpc(sess: requests.Session, out_csv: Path) -> Optional[pd.DataFrame]:
    print("INFO: Downloading trading-period regional prices (W_P_C) ...")
    try:
        b = get_bytes_with_retry(sess, WPC_CSV, params={"format":"csv"}, timeout=90)
    except Exception as e:
        print(f"WARN: W_P_C download failed: {e}")
        return None
    # try parse; but regardless, save raw bytes for future use
    out_csv.write_bytes(b)
    try:
        df = parse_csv_bytes(b)
        print(f"INFO: W_P_C parsed ok: {df.shape}")
        return df
    except Exception as e:
        save_debug(b, "wpc_raw.csv")
        print(f"WARN: W_P_C parse failed: {e}  (raw saved to data/_debug/wpc_raw.csv)")
        return None

def download_4gs02j(sess: requests.Session, start: datetime, end: datetime, out_csv: Path) -> Optional[pd.DataFrame]:
    print("INFO: Downloading daily regional price summary (4GS02J) ...")
    frames: List[pd.DataFrame] = []
    for s in date_chunks(start, end, 370):
        params = {"_rsdr":"D1", "DateFrom": ymd(s[0]), "DateTo": ymd(s[1])}
        try:
            b = get_bytes_with_retry(sess, MAP_CSV, params=params, timeout=90)
            df = parse_csv_bytes(b)
            frames.append(df)
            print(f"  - chunk {s[0].date()}..{s[1].date()} loaded: {len(df)} rows")
        except Exception as e:
            save_debug(b if 'b' in locals() else b"", f"4gs02j_{ymd(s[0])}_{ymd(s[1])}.csv")
            print(f"WARN: 4GS02J chunk failed: {e} (raw saved)")
    if not frames:
        print("WARN: 4GS02J yielded no parsable chunks.")
        return None
    full = pd.concat(frames, axis=0, ignore_index=True)
    out_csv.write_text(full.to_csv(index=False, encoding="utf-8"))
    print(f"INFO: 4GS02J -> {out_csv} ({len(full)} rows)")
    return full

def download_forward(sess: requests.Session, start: datetime, end: datetime, out_csv: Path,
                     locations=("OTA","BEN"), instrument="FUTURE", duration="QTR", commodity="BASE") -> Optional[pd.DataFrame]:
    print("INFO: Downloading forward price curves (KOP4VM) ...")
    frames: List[pd.DataFrame] = []
    for loc in locations:
        for s in date_chunks(start, end, 540):
            params = {
                "Location": loc,
                "Instrument": instrument,
                "Duration": duration,
                "CommodityType": commodity,
                "DateFrom": ymd(s[0]),
                "DateTo": ymd(s[1]),
            }
            try:
                b = get_bytes_with_retry(sess, FWD_CSV, params=params, timeout=90)
                df = parse_csv_bytes(b)
                if "Location" not in df.columns:
                    df["Location"] = loc
                frames.append(df)
                print(f"  - {loc} {s[0].date()}..{s[1].date()} : {len(df)} rows")
            except Exception as e:
                save_debug(b if 'b' in locals() else b"", f"fwd_{loc}_{ymd(s[0])}_{ymd(s[1])}.csv")
                print(f"WARN: forward chunk {loc} failed: {e} (raw saved)")
    if not frames:
        print("WARN: forward returned no parsable chunks.")
        return None
    full = pd.concat(frames, axis=0, ignore_index=True).drop_duplicates()
    sort_cols = [c for c in ["Settlement Date","Location","Duration","Commodity type","Series"] if c in full.columns]
    if sort_cols:
        full = full.sort_values(sort_cols)
    out_csv.write_text(full.to_csv(index=False, encoding="utf-8"))
    print(f"INFO: Forward -> {out_csv} ({len(full)} rows)")
    return full

def date_chunks(start: datetime, end: datetime, days: int) -> List[Tuple[datetime, datetime]]:
    out = []
    cur = start
    while cur <= end:
        to = min(end, cur + timedelta(days=days-1))
        out.append((cur, to))
        cur = to + timedelta(days=1)
    return out

# -------------- Fallback daily aggregator -------------- #
def fallback_daily_from_wpc(wpc_df: pd.DataFrame, out_csv: Path) -> Optional[pd.DataFrame]:
    """
    From trading-period table -> aggregate to daily regional average.
    Try to identify date/region/price columns in a tolerant way.
    """
    if wpc_df is None or wpc_df.empty:
        print("WARN: no W_P_C dataframe to aggregate from.")
        return None

    def find_col(df: pd.DataFrame, cands: List[str]) -> Optional[str]:
        for c in cands:
            if c in df.columns: return c
        low = {c.lower(): c for c in df.columns}
        for c in cands:
            hit = next((orig for lc, orig in low.items() if c.lower() in lc), None)
            if hit: return hit
        return None

    c_date   = find_col(wpc_df, ["Period start","Trading date","Date","Time","Start"])
    c_region = find_col(wpc_df, ["Region ID","Region","Area","region"])
    c_price  = find_col(wpc_df, ["Price ($/MWh)","Price","price"])
    if not all([c_date, c_region, c_price]):
        print("WARN: cannot find Period/Region/Price columns in W_P_C; fallback aborted.")
        return None

    dt = pd.to_datetime(wpc_df[c_date], errors="coerce", dayfirst=True).dt.floor("D")
    g = (
        pd.DataFrame({
            "date": dt,
            "region": wpc_df[c_region],
            "price": pd.to_numeric(wpc_df[c_price], errors="coerce")
        })
        .dropna(subset=["date","region","price"])
        .groupby(["date","region"], as_index=False)["price"].mean()
    )
    out_csv.write_text(g.to_csv(index=False, encoding="utf-8"))
    print(f"INFO: Fallback daily summary -> {out_csv} ({len(g)} rows)")
    return g

# ---------------- Main ---------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--end",   default="2024-12-31")
    args = ap.parse_args()
    start = parse_date(args.start)
    end   = parse_date(args.end)

    tp_out  = PRICES_DIR / "regional_prices_tradingperiod.csv"
    day_out = PRICES_DIR / "regional_prices_daily_summary.csv"
    fwd_out = FWD_DIR / "forward_price_curves.csv"

    sess = make_session()

    # 1) trading-period
    wpc_df = download_wpc(sess, tp_out)

    # 2) daily summary
    daily_df = download_4gs02j(sess, start, end, day_out)
    if daily_df is None:
        # fallback via W_P_C
        daily_df = fallback_daily_from_wpc(wpc_df, day_out)

    # 3) forward curves
    fwd_df = download_forward(sess, start, end, fwd_out, locations=("OTA","BEN"),
                              instrument="FUTURE", duration="QTR", commodity="BASE")
    if fwd_df is None:
        print("ERROR: forward curves download failed (no chunks parsed). See data/_debug/ for raw files.")
        sys.exit(1)

    print("✅ Done.")

if __name__ == "__main__":
    main()
