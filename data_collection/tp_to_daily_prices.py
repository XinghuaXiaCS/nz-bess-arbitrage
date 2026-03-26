# -*- coding: utf-8 -*-
"""
tp_to_daily_prices.py  (NSP-aware, ultra-robust)
price regional_prices_tradingperiod.csv regionUNI/CNI/LNI/USI/LSI
 NSP (POC→region_raw) + nrr (region_raw→region) region cols
 cols“” 'Point of Connection' / 'POC Code' / 'POC_ID' 


python tp_to_daily_prices.py
python tp_to_daily_prices.py --no-merge --out data\prices\regional_prices_daily_summary_from_tp.csv
"""

from pathlib import Path
import argparse, re, sys, io
from datetime import datetime
import pandas as pd
import numpy as np

# --------- path ---------
DATA_ROOT = Path(r"F:\MPS in Data Science\Data Science_Research Project_DATACSI 791\Energy Arbitrage\data")
TP_CSV    = DATA_ROOT / "prices" / "regional_prices_tradingperiod.csv"
DAILY_CSV = DATA_ROOT / "prices" / "regional_prices_daily_summary.csv"

NSP_CSV = DATA_ROOT / "prices" / "_nsp_table.csv" # : POC(or), region_raw(or)
NRR_CSV = DATA_ROOT / "prices" / "_nrr_code_map.csv" # : region_raw → region(=UNI/CNI/LNI/USI/LSI)

REGIONS         = ["UNI","CNI","LNI","USI","LSI"]
START_DATE_DEF  = "2014-01-01"
END_DATE_DEF    = "2024-12-31"


# ----------------- function -----------------
def _norm(s: str) -> str:
 """has“”"""
    if s is None:
        return ""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())

def to_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", dayfirst=True)

def find_col(df: pd.DataFrame, candidates, exact=False):
 """in df.columns and candidateslist[str] cols"""
    cand_norm = [_norm(x) for x in candidates]
 # index cols -> cols
    norm2orig = {_norm(c): c for c in df.columns}
    if exact:
        for k in cand_norm:
            if k in norm2orig:
                return norm2orig[k]
        return None
 # as
    for c in df.columns:
        nc = _norm(c)
        for k in cand_norm:
 if k in nc: # 
                return c
    return None

def _guess_delimiter_from_line(line: str) -> str:
    counts = {",": line.count(","), ";": line.count(";"), "\t": line.count("\t")}
    delim = max(counts, key=counts.get)
    return delim if counts[delim] > 0 else ","

HEADER_CAND_KEYWORDS = [
    "region", "trading", "date", "tp1", "tp2", "tp3", "tp4", "tp5",
    "dollarspermegawatthour", "dollars_per_megawatthour", "price",
    "poc", "pointofconnection", "pointofconnectioncode", "poccode", "pocid", "node"
]

def _find_header_line_idx(text: str) -> int:
    lines = text.splitlines()
    best_idx, best_score = 0, -1
    for i, ln in enumerate(lines[:200]):
        ln_low = ln.lower()
        hit = sum(1 for k in HEADER_CAND_KEYWORDS if k in ln_low)
        delim = _guess_delimiter_from_line(ln)
        fields = len(ln.split(delim)) if delim else 0
        score = hit * 10 + fields
        if hit > 0 and fields >= 3 and score > best_score:
            best_idx, best_score = i, score
    return best_idx

def _read_csv_robust(path: Path) -> pd.DataFrame:
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "latin1"):
        try:
            raw = path.read_bytes()
            text = raw.decode(enc, errors="replace")
        except Exception as e:
            last_err = e
            continue
        header_idx = _find_header_line_idx(text)
        header_line = text.splitlines()[header_idx] if text.splitlines() else ""
        delim = _guess_delimiter_from_line(header_line)
        sliced = "\n".join(text.splitlines()[header_idx:])
        bio = io.StringIO(sliced)
        try:
            df = pd.read_csv(
                bio, sep=delim, engine="python",
                dtype=str, quoting=3, on_bad_lines="skip"
            )
            if df.shape[1] <= 1:
                raise ValueError("single-column -> fallback")
            return df
        except Exception as e:
            last_err = e
            try:
                bio2 = io.StringIO(sliced)
                df = pd.read_csv(
                    bio2, sep=None, engine="python",
                    dtype=str, quoting=3, on_bad_lines="skip"
                )
                if df.shape[1] <= 1:
                    raise ValueError("auto sep failed")
                return df
            except Exception as e2:
                last_err = e2
                continue
 raise RuntimeError(f"read CSV failed{path}\nerror{last_err}")

def _clean_price_to_float(s: pd.Series) -> pd.Series:
    s2 = s.astype(str).str.replace(r"[\$,]", "", regex=True).str.strip()
    s2 = s2.replace({"": np.nan})
    return pd.to_numeric(s2, errors="coerce")

def detect_tp_columns(df: pd.DataFrame):
 # TP01..TP48 or TP1..TP48
    return [c for c in df.columns if re.fullmatch(r"TP0?\d{1,2}", str(c), flags=re.IGNORECASE)]


# ----------------- NSP POC→ -----------------
def _load_nsp_map() -> pd.DataFrame:
 """ POC → region() NSP_CSV + NRR_CSV prefix """
    if not NSP_CSV.exists() or not NRR_CSV.exists():
        return pd.DataFrame()

    nsp = _read_csv_robust(NSP_CSV)
    nrr = _read_csv_robust(NRR_CSV)

 # nsp cols
    c_poc = find_col(nsp, ["poc","poc_code","pointofconnection","point of connection","pocid","node"], exact=False)
    c_rr  = find_col(nsp, ["region_raw","region name","region_name"], exact=False)
    if c_poc is None or c_rr is None:
        return pd.DataFrame()

    nsp = nsp[[c_poc, c_rr]].copy()
    nsp.columns = ["POC_raw","region_raw"]
    nsp["POC_raw"] = nsp["POC_raw"].astype(str).str.strip().str.upper()
    nsp["region_raw_norm"] = nsp["region_raw"].astype(str).str.strip().str.lower()

 # nrr: raw→
    c_rr2 = find_col(nrr, ["region_raw"], exact=False)
    c_r5  = find_col(nrr, ["region"], exact=True) or find_col(nrr, ["region"], exact=False)
    if c_rr2 is None or c_r5 is None:
        return pd.DataFrame()
    nrr = nrr[[c_rr2, c_r5]].copy()
    nrr.columns = ["region_raw","region"]
    nrr["region_raw_norm"] = nrr["region_raw"].astype(str).str.strip().str.lower()
    nrr["region"] = nrr["region"].astype(str).str.strip().str.upper()

    m = nsp.merge(nrr[["region_raw_norm","region"]], on="region_raw_norm", how="left")
    m = m.dropna(subset=["region"])
    m = m[m["region"].isin(REGIONS)]
    m = m[["POC_raw","region"]].drop_duplicates()

 # POC 3 or 4 regiontopriority
    m["prefix4"] = m["POC_raw"].str.extract(r"^([A-Z]{4})")
    m["prefix3"] = m["POC_raw"].str.extract(r"^([A-Z]{3})")
 # stats 
    pref4 = m.dropna(subset=["prefix4"]).groupby("prefix4")["region"]\
             .agg(lambda x: x.value_counts().idxmax()).reset_index().rename(columns={"region":"region_p4"})
    pref3 = m.dropna(subset=["prefix3"]).groupby("prefix3")["region"]\
             .agg(lambda x: x.value_counts().idxmax()).reset_index().rename(columns={"region":"region_p3"})

 # 
    m._pref4 = pref4
    m._pref3 = pref3
    return m

def map_poc_to_region(poc_series: pd.Series, pmap: pd.DataFrame) -> pd.Series:
 """ prefix4 prefix3"""
    s = poc_series.astype(str).str.strip().str.upper()
    out = pd.Series(index=s.index, dtype="object")

 # 
    exact = s.to_frame("POC_raw").merge(pmap[["POC_raw","region"]], on="POC_raw", how="left")
    out = exact["region"]

    # prefix4
    need = out.isna()
    if need.any() and hasattr(pmap, "_pref4"):
        pref4 = s[need].str.extract(r"^([A-Z]{4})")[0]
        j = pref4.to_frame("prefix4").merge(pmap._pref4, on="prefix4", how="left")
        out.loc[need] = j["region_p4"].values

    # prefix3
    need = out.isna()
    if need.any() and hasattr(pmap, "_pref3"):
        pref3 = s[need].str.extract(r"^([A-Z]{3})")[0]
        j = pref3.to_frame("prefix3").merge(pmap._pref3, on="prefix3", how="left")
        out.loc[need] = j["region_p3"].values

    return out


# ----------------- TP & (date, region, price) -----------------
def compute_row_price(df: pd.DataFrame) -> pd.Series:
    tp_cols = detect_tp_columns(df)
    if tp_cols:
        tmp = df[tp_cols].apply(pd.to_numeric, errors="coerce")
        return tmp.mean(axis=1, skipna=True)
    cand_price_cols = [
        "dollarspermegawatthour","dollars_per_megawatthour","dollars_per_mwh",
        "price","nodalprice","finalprice","energyprice","regionalprice"
    ]
    c_price = find_col(df, cand_price_cols, exact=False)
    if c_price is None:
 raise RuntimeError("toprice colshas TP1..TP48 colscompute rowsprice")
    return _clean_price_to_float(df[c_price])

def load_tp_price(tp_path: Path) -> pd.DataFrame:
    if not tp_path.exists():
 raise FileNotFoundError(f"Found TP file: {tp_path}")
    df_raw = _read_csv_robust(tp_path)

 # cols
    c_date = find_col(df_raw, ["trading date","tradingdate","date","period start","period_start"], exact=False)
    if c_date is None:
 raise RuntimeError(" cols Trading date/TradingDate/Date/Period start")

 # priority Region
    c_region = find_col(df_raw, ["region"], exact=False)

 # its POC
    c_poc = find_col(df_raw, ["point of connection","pointofconnection","poc","poc_code","poc code","pocid","poc_id","node","node_code"], exact=False)

    # Price
    price_series = compute_row_price(df_raw)

    base = df_raw[[c_date]].copy()
    base.columns = ["date"]
    base["date"] = to_date(base["date"])
    base["price"] = price_series

 # has Region 
    if c_region is not None:
        base["region"] = df_raw[c_region].astype(str).str.strip().str.upper()
        base = base.dropna(subset=["date","region","price"])
        base = base[base["region"].isin(REGIONS)]
        return base[["date","region","price"]]

 # Region POC → 
    if c_poc is not None:
        poc = df_raw[c_poc].astype(str).str.strip().str.upper()
        base["POC_raw"] = poc
        pmap = _load_nsp_map()
        if pmap.empty:
 raise RuntimeError("TP file Region NSP notcan_nsp_table.csv / _nrr_code_map.csv")

        base["region"] = map_poc_to_region(base["POC_raw"], pmap)
 # output 0 rows
        matched_rate = base["region"].notna().mean()
 print(f"INFO: POC→region {matched_rate:.1%} +")
        if matched_rate == 0:
 print("DEBUG: POC 10 ", base["POC_raw"].dropna().unique()[:10])
 print("DEBUG: NSP 10 ", pmap["POC_raw"].dropna().unique()[:10])
        base = base.dropna(subset=["region","date","price"])
        base = base[base["region"].isin(REGIONS)]
        return base[["date","region","price"]]

 raise RuntimeError(" Region or POC colsto")


# ----------------- + merge -----------------
def aggregate_to_daily(tp_df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    sdt = pd.Timestamp(start); edt = pd.Timestamp(end)
    tp_df = tp_df[(tp_df["date"] >= sdt) & (tp_df["date"] <= edt)]
    daily = tp_df.groupby(["date","region"], as_index=False)["price"].mean()
    daily["price"] = pd.to_numeric(daily["price"], errors="coerce")
    daily = daily.dropna(subset=["price"])
    return daily.sort_values(["region","date"]).reset_index(drop=True)

def _read_csv_robust_any(path: Path) -> pd.DataFrame:
    try:
        return _read_csv_robust(path)
    except Exception:
        return pd.read_csv(path, low_memory=False)

def merge_with_existing(daily_from_tp: pd.DataFrame, daily_csv: Path) -> pd.DataFrame:
    if not daily_csv.exists():
        return daily_from_tp
    ex = _read_csv_robust_any(daily_csv)
    c_date   = find_col(ex, ["date"], exact=False)
    c_region = find_col(ex, ["region"], exact=False)
    c_price  = find_col(ex, ["price"], exact=False)
    if not (c_date and c_region and c_price):
        return daily_from_tp
    ex = ex[[c_date, c_region, c_price]].copy()
    ex.columns = ["date","region","price_existing"]
    ex["date"] = to_date(ex["date"])
    ex["region"] = ex["region"].astype(str).str.strip().str.upper()
    ex = ex.dropna(subset=["date","region"])
    ex = ex[ex["region"].isin(REGIONS)]
    merged = ex.merge(daily_from_tp, on=["date","region"], how="outer")
    merged["price"] = merged["price_existing"].combine_first(merged["price"])
    merged = merged.drop(columns=["price_existing"], errors="ignore")
    merged = merged.sort_values(["region","date"]).reset_index(drop=True)
    return merged

def backup_file(path: Path):
    if not path.exists():
        return
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = path.with_suffix(path.suffix + f".bak_{ts}")
    path.replace(bak)
 print(f"INFO: alreadyfile → {bak}")


# ----------------- -----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=str, default=str(TP_CSV))
    ap.add_argument("--out", type=str, default=str(DAILY_CSV))
    ap.add_argument("--start", type=str, default=START_DATE_DEF)
    ap.add_argument("--end", type=str, default=END_DATE_DEF)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    tp_path  = Path(args.tp)
    out_path = Path(args.out)
    start, end = args.start, args.end

 print("=== TP → region ===")
 print(f"TP file: {tp_path}")
 print(f"outputfile: {out_path}")
    print(f"Time range:  {start} .. {end}")
 print("mergestrategy:", "notmerge" if args.no_merge else "has TP ")

    tp_df = load_tp_price(tp_path)
 print(f"INFO: TP has rowsalreadyto= {len(tp_df):,}")
    if len(tp_df) == 0:
 raise RuntimeError("TP dataintoas Region/POC and NSP is")

    daily_tp = aggregate_to_daily(tp_df, start, end)
    cov = daily_tp.groupby("region")["date"].nunique()
 print("INFO: daysTP")
    for r in REGIONS:
 print(f" - {r}: {int(cov.get(r,0))} ")

    if args.no_merge:
        daily_final = daily_tp
    else:
        daily_final = merge_with_existing(daily_tp, DAILY_CSV)

    daily_final = daily_final[daily_final["region"].isin(REGIONS)].copy()
    daily_final["date"] = to_date(daily_final["date"])
    daily_final = daily_final[(daily_final["date"] >= pd.Timestamp(start)) &
                              (daily_final["date"] <= pd.Timestamp(end))]
    daily_final = daily_final.groupby(["date","region"], as_index=False)["price"].mean()

    if out_path.exists():
        backup_file(out_path)
    daily_final.to_csv(out_path, index=False)

    cov2 = daily_final.groupby("region")["date"].nunique()
 print("\n✅ already:", out_path)
 print("INFO: finaldays")
    for r in REGIONS:
 print(f" - {r}: {int(cov2.get(r,0))} ")
 print(f"INFO: rows = {len(daily_final):,}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e)
        sys.exit(1)
