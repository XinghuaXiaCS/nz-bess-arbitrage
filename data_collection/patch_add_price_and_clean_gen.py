# patch_add_price_and_clean_gen.py
from pathlib import Path
import pandas as pd
import numpy as np

RAW_DIR   = Path(r"F:\MPS in Data Science\Data Science_Research Project_DATACSI 791\Energy Arbitrage\raw")
MERGED_IN = Path(r"F:\MPS in Data Science\Data Science_Research Project_DATACSI 791\Energy Arbitrage\work\monthly\nz_hourly_features_with_weather_hydro_all.csv")
MERGED_OUT= Path(r"F:\MPS in Data Science\Data Science_Research Project_DATACSI 791\Energy Arbitrage\work\monthly\nz_hourly_features_with_weather_hydro_all_fixed.csv")

def parse_dt(x):
    try:
        return pd.to_datetime(x, errors="coerce", dayfirst=True, format="mixed")
    except TypeError:
        return pd.to_datetime(x, errors="coerce", dayfirst=True)

def tp_to_ts(d, tp):
    return parse_dt(d) + pd.to_timedelta((int(tp)-1)*30, unit="m")

def load_region_map(raw_dir: Path):
    nsp = pd.read_csv(raw_dir / "_nsp_table.csv")
    nsp.columns = [c.strip() for c in nsp.columns]
    if "POC" in nsp.columns:
        nsp = nsp.rename(columns={"POC":"PointOfConnection"})
 # to region
    if "region" not in nsp.columns or nsp["region"].isna().any():
 # merge nrr as
        try:
            nrr = pd.read_csv(raw_dir / "_nrr_code_map.csv")
            nrr.columns = [c.strip() for c in nrr.columns]
            if "region_raw" in nsp.columns and "region_raw" in nrr.columns:
                nsp = nsp.merge(nrr, on="region_raw", how="left")
                nsp["region"] = nsp.get("region_y", nsp.get("region"))
                for c in ["region_x","region_y"]:
                    if c in nsp.columns: nsp.drop(columns=c, inplace=True)
        except FileNotFoundError:
            pass
    nsp["region"] = nsp["region"].astype(str).str.strip()
    return nsp[["PointOfConnection","region"]].drop_duplicates()

def build_hourly_price_from_raw(raw_dir: Path) -> pd.DataFrame:
 """ from raw month FinalEnergyPrices region×hours price """
    poc_map = load_region_map(raw_dir)
    paths = sorted(raw_dir.glob("*_FinalEnergyPrices*.csv"))
    if not paths:
 raise FileNotFoundError("raw dirFound *_FinalEnergyPrices*.csv")
    pieces = []
    for p in paths:
        df = pd.read_csv(p, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
 # cols
        if "DollarsPerMegawattHour" in df.columns:
            df = df.rename(columns={"DollarsPerMegawattHour":"Price_NZ$/MWh"})
        if "TradingPeriod" not in df.columns:
 # size
            for c in df.columns:
                if c.lower()=="tradingperiod": df = df.rename(columns={c:"TradingPeriod"})
 # cols
        need = {"TradingDate","TradingPeriod","PointOfConnection","Price_NZ$/MWh"}
        if not need.issubset(set(df.columns)):
 # POC cols 
            for c in df.columns:
                if c.replace(" ","").lower() in ("poc","poccode","pointofconnection"):
                    df = df.rename(columns={c:"PointOfConnection"})
            if not need.issubset(set(df.columns)):
                continue

        df["TradingDate"] = parse_dt(df["TradingDate"])
        df["ts"] = [tp_to_ts(d, tp) for d,tp in zip(df["TradingDate"], df["TradingPeriod"])]
        df = df.merge(poc_map, on="PointOfConnection", how="left").dropna(subset=["region"])
        reg = df.groupby(["region","ts"], as_index=False)["Price_NZ$/MWh"].mean()
        pieces.append(reg)

    if not pieces:
 raise RuntimeError("from FinalEnergyPrices notregionpricecannotto region")

    hh = pd.concat(pieces, ignore_index=True)
 # hours -> hours
    hh["hour"] = hh["ts"].dt.floor("h")
    hourly = hh.groupby(["region","hour"], as_index=False)["Price_NZ$/MWh"].mean()
    hourly = hourly.rename(columns={"hour":"timestamp"})
 # colstrain price_NZ$/MWh
    hourly = hourly.rename(columns={"Price_NZ$/MWh":"price_NZ$/MWh"})
    return hourly

def canonicalize_generation_cols(df: pd.DataFrame) -> pd.DataFrame:
 """ gen_* colsmerge cols"""
    d = df.copy()
    gen_cols = [c for c in d.columns if c.startswith("gen_")]
    if not gen_cols:
        return d
    canon_map = {}
    for c in gen_cols:
        base = c[len("gen_"):].lower()
        key = None
        if   base in ("hyd","hydro","hydraulic","water"): key = "gen_hydro"
        elif base in ("geo","geothermal"):                key = "gen_geothermal"
        elif base in ("gas","ng","ccgt","otg","cogen"):   key = "gen_gas"
        elif base in ("coal","lignite"):                  key = "gen_coal"
        elif base in ("diesel","oil","distillate"):       key = "gen_diesel"
        elif base in ("wind","wnd"):                      key = "gen_wind"
        elif base in ("solar","sol","pv"):                key = "gen_solar"
        elif base in ("wood","biomass","bio","wod"):      key = "gen_wood"
        else:                                             key = "gen_other"
        canon_map.setdefault(key, []).append(c)

    for key, cols in canon_map.items():
        d[key] = d[cols].sum(axis=1, min_count=1)
 # cols cols
    d = d.drop(columns=gen_cols, errors="ignore")
    return d

def main():
    base = pd.read_csv(MERGED_IN, low_memory=False, parse_dates=["timestamp"])
    base.columns = [c.strip() for c in base.columns]

 # —— price —— #
    price_col = None
    for c in base.columns:
        if c.lower()=="price_nz$/mwh":
            price_col = c; break
    if price_col is None:
 print("[INFO] merged price colsraw FinalEnergyPrices …")
        price = build_hourly_price_from_raw(RAW_DIR)  # region,timestamp,price_NZ$/MWh
        base["region"] = base["region"].astype(str).str.strip()
        price["region"]= price["region"].astype(str).str.strip()
        out = base.merge(price, on=["region","timestamp"], how="left", validate="many_to_one")
        base = out
    else:
        # Normalize column names
        if price_col != "price_NZ$/MWh":
            base = base.rename(columns={price_col:"price_NZ$/MWh"})

 # —— normalize cols —— #
    base = canonicalize_generation_cols(base)

    base.to_csv(MERGED_OUT, index=False)
    try:
        base.to_parquet(MERGED_OUT.with_suffix(".parquet"), index=False)
    except Exception:
        pass
 print("[OK] ", MERGED_OUT)

if __name__ == "__main__":
    main()
