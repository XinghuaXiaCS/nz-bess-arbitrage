"""
CNI Only Version - weatherdata

1) CNI POCfilter
2) region map
3) weatherdatatohours
4) datatohours
"""
import pandas as pd
import numpy as np
from pathlib import Path
import re
import sys
import argparse
from typing import List, Dict

# --- CNI target POC set ---
CNI_POCS = {
 'ARI1101', 'ARA2201', 'ATI2201', 'KPO1101', 'MTI2201', 'OHK2201', 'WPA2201', 'WKM2201', # Waikatohydro
    'KAW0111', 'KAW0112', 'KAW1101', 'NAP2202', 'WRK0331', 'NAP2201',  # Geothermal
    'LTN2201', 'WVY1101'  # Wind
}

# --- CNINorth Island ---
CNI_HYDRO_LAKES = ['TPO', 'WKA']  # Taupo, Waikaremoana


# ============================================================================
# function
# ============================================================================

def parse_dt(x):
    try:
        return pd.to_datetime(x, errors="coerce", dayfirst=True, format="mixed")
    except TypeError:
        return pd.to_datetime(x, errors="coerce", dayfirst=True)


def read_csv_any(path: Path, **kwargs) -> pd.DataFrame:
    try:
        return pd.read_csv(path, **kwargs)
    except Exception:
        return pd.read_csv(path, encoding="latin-1", **kwargs)


def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    return df


def standardize_date_col(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        cl = c.strip().lower()
        if cl in ("tradingdate", "trading_date", "trading date", "date"):
            return df.rename(columns={c: "TradingDate"})
    for c in df.columns:
        if "date" in c.strip().lower():
            return df.rename(columns={c: "TradingDate"})
    df["TradingDate"] = pd.NaT
    return df


def standardize_poc_col(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if c.strip().upper() in ("POC", "POC_CODE", "POC CODE", "POINTOFCONNECTION"):
            return df.rename(columns={c: "PointOfConnection"})
    return df


def melt_tp(df: pd.DataFrame, date_col: str = "TradingDate") -> pd.DataFrame:
    df = df.copy()
    tp_cols = []
    for c in df.columns:
        cs = c.strip()
        if re.match(r"^TP\d+$", cs.upper()):
            tp_cols.append(c)
    if not tp_cols:
        for c in df.columns:
            cs = c.strip()
            if re.match(r"^TP0?\d+$", cs.upper()):
                tp_cols.append(c)
    tp_cols = sorted(tp_cols, key=lambda x: int(re.findall(r"\d+", x)[0]))
    if not tp_cols:
        raise ValueError("No TP columns found")
    id_vars = [date_col]
    if "PointOfConnection" in df.columns:
        id_vars.append("PointOfConnection")
    if "region" in df.columns:  # preserve region column if present
        id_vars.append("region")
    out = df.melt(id_vars=id_vars, value_vars=tp_cols, var_name="TradingPeriodCol", value_name="Value")
    out["TradingPeriod"] = out["TradingPeriodCol"].str.extract(r'(\d+)').astype(int)
    out = out.drop(columns=["TradingPeriodCol"])
    out[date_col] = parse_dt(out[date_col])
    return out


def tradingperiod_to_timestamp(trading_date: pd.Timestamp, tp: int) -> pd.Timestamp:
    return parse_dt(trading_date) + pd.to_timedelta((int(tp) - 1) * 30, unit="m")


def to_hourly(df: pd.DataFrame, time_col: str, value_col: str, keys: List[str]) -> pd.DataFrame:
    d = df.copy()
    d["hour"] = d[time_col].dt.floor("h")
    out = d.groupby(keys + ["hour"], as_index=False)[value_col].mean().rename(columns={"hour": "timestamp"})
    return out


def filter_cni_and_add_region(df: pd.DataFrame) -> pd.DataFrame:
    """Filter CNI POCs and add region='CNI'"""
    if "PointOfConnection" not in df.columns:
        return df
    df = df[df["PointOfConnection"].isin(CNI_POCS)].copy()
    df["region"] = "CNI"
    return df


# ============================================================================
# datafunction
# ============================================================================

def build_prices(data_dir: Path) -> pd.DataFrame:
    paths = sorted(data_dir.glob("*FinalEnergyPrices*.csv"))
    dfs = []
    for p in paths:
        df = read_csv_any(p)
        df = normalize_cols(df).rename(columns={"DollarsPerMegawattHour": "Price_NZ$/MWh"})
        if "TradingPeriod" not in df.columns and "tradingperiod" in [c.lower() for c in df.columns]:
            for c in df.columns:
                if c.lower() == "tradingperiod":
                    df = df.rename(columns={c: "TradingPeriod"})
                    break
        df = standardize_poc_col(df)
        df = filter_cni_and_add_region(df)
        if df.empty:
            continue
        df["TradingDate"] = parse_dt(df["TradingDate"])
        df["ts"] = [tradingperiod_to_timestamp(d, tp) for d, tp in zip(df["TradingDate"], df["TradingPeriod"])]
        reg = df.groupby(["region", "ts"], as_index=False)["Price_NZ$/MWh"].mean()
        dfs.append(reg)
    if not dfs:
        return pd.DataFrame(columns=["region", "timestamp", "price_NZ$/MWh"])
    halfhour = pd.concat(dfs, ignore_index=True)
    hourly = to_hourly(halfhour.rename(columns={"ts": "timestamp", "Price_NZ$/MWh": "Value"}),
                       "timestamp", "Value", ["region"]).rename(columns={"Value": "price_NZ$/MWh"})
    return hourly


def build_reserves(data_dir: Path) -> pd.DataFrame:
    paths = sorted(data_dir.glob("*FinalReservePrices*.csv"))
    rows = []
    for p in paths:
        df = read_csv_any(p)
        df = normalize_cols(df)
        df["TradingDate"] = parse_dt(df["TradingDate"])
        df["ts"] = [tradingperiod_to_timestamp(d, tp) for d, tp in zip(df["TradingDate"], df["TradingPeriod"])]
        for _, r in df.iterrows():
            isl = str(r["Island"]).strip().upper()[:2]
            if isl in ["NI", "NO"]:
                rows.append({"region": "CNI", "ts": r["ts"],
                             "FIR": r.get("FIRDollarsPerMegawattHour", np.nan),
                             "SIR": r.get("SIRDollarsPerMegawattHour", np.nan)})
    if not rows:
        return pd.DataFrame(columns=["region", "timestamp", "FIR_reserve_NZ$/MWh", "SIR_reserve_NZ$/MWh"])
    reg = pd.DataFrame(rows)
    fir = to_hourly(reg.rename(columns={"ts": "timestamp", "FIR": "Value"}), "timestamp", "Value", ["region"]).rename(
        columns={"Value": "FIR_reserve_NZ$/MWh"})
    sir = to_hourly(reg.rename(columns={"ts": "timestamp", "SIR": "Value"}), "timestamp", "Value", ["region"]).rename(
        columns={"Value": "SIR_reserve_NZ$/MWh"})
    return fir.merge(sir, on=["region", "timestamp"], how="outer")


def build_grid_flows(data_dir: Path, pattern: str) -> pd.DataFrame:
    paths = sorted(data_dir.glob(pattern))
    dfs = []
    for p in paths:
        df = read_csv_any(p)
        df = normalize_cols(df)
        df = standardize_poc_col(standardize_date_col(df))
        df = filter_cni_and_add_region(df)
        if df.empty:
            continue
        long = melt_tp(df, date_col="TradingDate")
        long["ts"] = [tradingperiod_to_timestamp(d, tp) for d, tp in zip(long["TradingDate"], long["TradingPeriod"])]
        dfs.append(long[["region", "ts", "Value"]])
    if not dfs:
        return pd.DataFrame(columns=["region", "ts", "Value"])
    return pd.concat(dfs, ignore_index=True)


def build_grid_by_region(data_dir: Path) -> Dict[str, pd.DataFrame]:
    exp_long = build_grid_flows(data_dir, "*Grid_export*.csv")
    imp_long = build_grid_flows(data_dir, "*Grid_import*.csv")
    if exp_long.empty:
        exp_reg = pd.DataFrame(columns=["region", "ts", "grid_export"])
    else:
        exp_reg = exp_long.groupby(["region", "ts"], as_index=False)["Value"].sum().rename(
            columns={"Value": "grid_export"})
    if imp_long.empty:
        imp_reg = pd.DataFrame(columns=["region", "ts", "grid_import"])
    else:
        imp_reg = imp_long.groupby(["region", "ts"], as_index=False)["Value"].sum().rename(
            columns={"Value": "grid_import"})

    if not exp_reg.empty:
        export_hourly = to_hourly(exp_reg.rename(columns={"ts": "timestamp"}), "timestamp", "grid_export", ["region"])
    else:
        export_hourly = pd.DataFrame(columns=["region", "timestamp", "grid_export"])

    if not imp_reg.empty:
        import_hourly = to_hourly(imp_reg.rename(columns={"ts": "timestamp"}), "timestamp", "grid_import", ["region"])
    else:
        import_hourly = pd.DataFrame(columns=["region", "timestamp", "grid_import"])

    if not export_hourly.empty and not import_hourly.empty:
        net = export_hourly.merge(import_hourly, on=["region", "timestamp"], how="outer")
        net["net_flow"] = net.get("grid_export").fillna(0) - net.get("grid_import").fillna(0)
        net = net[["region", "timestamp", "net_flow"]]
    else:
        net = pd.DataFrame(columns=["region", "timestamp", "net_flow"])

    return {"export": export_hourly, "import": import_hourly, "net": net}


def build_hvdc(data_dir: Path) -> pd.DataFrame:
    paths = sorted(data_dir.glob("*HVDC_flows*.csv"))
    rows = []
    for p in paths:
        df = read_csv_any(p)
        df = normalize_cols(df)
        df = standardize_date_col(df)
        long = melt_tp(df, date_col="TradingDate")
        long["ts"] = [tradingperiod_to_timestamp(d, tp) for d, tp in zip(long["TradingDate"], long["TradingPeriod"])]
        for _, r in long.iterrows():
            val = r["Value"]
            ts = r["ts"]
            rows.append({"region": "CNI", "ts": ts, "HVDC_GWh": val})
    if not rows:
        return pd.DataFrame(columns=["region", "timestamp", "HVDC_GWh"])
    reg = pd.DataFrame(rows)
    return to_hourly(reg.rename(columns={"ts": "timestamp"}), "timestamp", "HVDC_GWh", ["region"])


def build_generation(data_dir: Path) -> pd.DataFrame:
    paths = sorted(data_dir.glob("*Generation_MD*.csv"))
    if not paths:
        return pd.DataFrame(columns=["region", "timestamp"])
    dfs = []
    for p in paths:
        df = read_csv_any(p)
        df = normalize_cols(df)
        df = standardize_poc_col(standardize_date_col(df))
        df = filter_cni_and_add_region(df)
        if df.empty:
            continue
        long = melt_tp(df, date_col="TradingDate")
        fuel_col = None
        for c in ["Fuel_Code", "GENERATION_TYPE", "FuelCode"]:
            if c in df.columns:
                fuel_col = c
                break
        if fuel_col:
            meta_cols = ["PointOfConnection", "region", fuel_col]
            meta = df[meta_cols].drop_duplicates()
            long = long.merge(meta, on=["PointOfConnection", "region"], how="left")
        long["ts"] = [tradingperiod_to_timestamp(d, tp) for d, tp in zip(long["TradingDate"], long["TradingPeriod"])]
        if fuel_col:
            reg = long.groupby(["region", "ts", fuel_col], as_index=False)["Value"].sum()
            piv = reg.pivot_table(index=["region", "ts"], columns=fuel_col, values="Value", aggfunc="sum").reset_index()
            piv.columns = ["region", "ts"] + [f"gen_{str(c).lower()}_MW" for c in piv.columns[2:]]
        else:
            piv = long.groupby(["region", "ts"], as_index=False)["Value"].sum().rename(
                columns={"Value": "gen_total_MW"})
        dfs.append(piv)

    all_columns = set()
    for df in dfs:
        all_columns.update(df.columns)
    for i, df in enumerate(dfs):
        for col in all_columns:
            if col not in df.columns and col not in ["region", "ts"]:
                df[col] = np.nan
        dfs[i] = df

    halfhour = pd.concat(dfs, ignore_index=True).groupby(["region", "ts"], as_index=False).sum(numeric_only=True)
    d = halfhour.copy()
    d["hour"] = d["ts"].dt.floor("h")
    hourly_all = d.groupby(["region", "hour"], as_index=False).mean(numeric_only=True).rename(
        columns={"hour": "timestamp"})
    return hourly_all


# ============================================================================
# weatherdatafunction
# ============================================================================

def load_weather_data(data_dir: Path, region: str = "CNI") -> pd.DataFrame:
    """
 loadregion weatherdata
 file: weather_CNI_*.csv
    """
 print(f" [weather] {region} weatherdata...")

 # weatherfile
    pattern = f"weather_{region}_*.csv"
    weather_files = sorted(data_dir.glob(pattern))

    if not weather_files:
 print(f" [weather] warn: Found {region} weatherdata ({pattern})")
        return pd.DataFrame(columns=["date"])

 print(f" [weather] Found {len(weather_files)} file")

    dfs = []
    for f in weather_files:
        print(f"    - Reading: {f.name}")
        df = read_csv_any(f)
        df = normalize_cols(df)

        # Normalize date column
        if "date" in df.columns:
            df["date"] = parse_dt(df["date"])
        elif "Date" in df.columns:
            df["date"] = parse_dt(df["Date"])
            df = df.drop(columns=["Date"])

        dfs.append(df)

    if not dfs:
        return pd.DataFrame(columns=["date"])

 # mergehasweatherfile
    weather = dfs[0]
    for df in dfs[1:]:
        weather = weather.merge(df, on="date", how="outer", suffixes=("", "_dup"))
 # duplicate cols
        weather = weather[[c for c in weather.columns if not c.endswith("_dup")]]

 # colsregion
    weather_cols = [c for c in weather.columns if c != "date"]
    weather = weather.rename(columns={c: f"{c}_{region}" for c in weather_cols})

 print(f" [weather] loadok: {len(weather)} , {len(weather_cols)} variable")
 print(f" Date range: {weather['date'].min()} {weather['date'].max()}")

    return weather


def expand_daily_to_hourly(daily_df: pd.DataFrame, hourly_timestamps: pd.Series,
                           date_col: str = "date") -> pd.DataFrame:
    """
 will datatohours
 datatothis hashours
    """
    if daily_df.empty:
        return pd.DataFrame()

 # hours cols
    hourly_dates = pd.DataFrame({
        "timestamp": hourly_timestamps,
        "date": hourly_timestamps.dt.floor("D")
    })

 # mergewilldatatohours
    expanded = hourly_dates.merge(daily_df, on="date", how="left")

    return expanded


# ============================================================================
# datafunction
# ============================================================================

def load_hydro_data(data_dir: Path, lake_codes: List[str] = None) -> Dict[str, pd.DataFrame]:
    """
 loaddata
 file: NI_TPO_Storage_*.csv, NI_WKA_Storage_*.csv
    """
 print(f" [] data...")

    if lake_codes is None:
        lake_codes = CNI_HYDRO_LAKES

    hydro_data = {}

    for lake_code in lake_codes:
 # file (CNI inNorth Island)
        pattern = f"NI_{lake_code}_Storage_*.csv"
        hydro_files = sorted(data_dir.glob(pattern))

        if not hydro_files:
 print(f" [] warn: Found {lake_code} data ({pattern})")
            continue

 print(f" [] Found {lake_code}: {len(hydro_files)} file")

        dfs = []
        for f in hydro_files:
            print(f"    - Reading: {f.name}")
            df = read_csv_any(f)
            df = normalize_cols(df)

            # Normalize date column
            if "Date" in df.columns:
                df["date"] = parse_dt(df["Date"])
            elif "date" in df.columns:
                df["date"] = parse_dt(df["date"])

 # 2014-2024data
            df = df[(df["date"] >= "2014-01-01") & (df["date"] <= "2024-12-31")]

 # cols
            column_mapping = {}
            if "Lake level (m)" in df.columns:
                column_mapping["Lake level (m)"] = f"lake_level_{lake_code}"
            if "Active storage (Mm³)" in df.columns:
                column_mapping["Active storage (Mm³)"] = f"storage_{lake_code}"
            if "Active contingent storage (Mm³)" in df.columns:
                column_mapping["Active contingent storage (Mm³)"] = f"contingent_{lake_code}"

            df = df.rename(columns=column_mapping)

 # cols
            cols = ["date"] + [c for c in df.columns if c.startswith(("lake_", "storage_", "contingent_"))]
            df = df[cols]

            dfs.append(df)

        if not dfs:
            continue

 # merge file
        hydro = dfs[0]
        for df in dfs[1:]:
            hydro = hydro.merge(df, on="date", how="outer", suffixes=("", "_dup"))
            hydro = hydro[[c for c in hydro.columns if not c.endswith("_dup")]]

 # sort
        hydro = hydro.sort_values("date").drop_duplicates(subset=["date"], keep="last")

 # missingvalue
        hydro = hydro.ffill()

        hydro_data[lake_code] = hydro

 print(f" loadok: {len(hydro)} ")
 print(f" Date range: {hydro['date'].min()} {hydro['date'].max()}")

    return hydro_data


def merge_hydro_data(hydro_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
 mergehasdatatoDataFrame
    """
    if not hydro_data:
        return pd.DataFrame(columns=["date"])

 # fromstart
    merged = list(hydro_data.values())[0]

 # mergeits
    for lake_code, df in list(hydro_data.items())[1:]:
        merged = merged.merge(df, on="date", how="outer", suffixes=("", "_dup"))
        merged = merged[[c for c in merged.columns if not c.endswith("_dup")]]

    return merged


# ============================================================================
# 
# ============================================================================

def build_hourly_table(data_dir: Path, include_weather: bool = True,
                       include_hydro: bool = True) -> pd.DataFrame:
    """
 hoursfeaturedataweatherdatadata
    """
    data_dir = Path(data_dir)

    print("\n" + "=" * 80)
 print("starthoursfeature")
    print("=" * 80)

 # 1. data
 print("\n[1/5] data...")
    prices = build_prices(data_dir)
    reserves = build_reserves(data_dir)
    grids = build_grid_by_region(data_dir)
    hvdc = build_hvdc(data_dir)
    gen = build_generation(data_dir)

 # mergedata
    def safe_merge(a, b):
        if a.empty: return b
        if b.empty: return a
        return a.merge(b, on=["region", "timestamp"], how="outer")

    features = prices
    for piece in [reserves, grids["export"], grids["import"], grids["net"], hvdc, gen]:
        features = safe_merge(features, piece)

 print(f" data: {len(features)} rows")

    if features.empty:
 print(" warn: dataas")
        return features

 # 2. loadmergeweatherdata
    if include_weather:
 print("\n[2/5] weatherdata...")
        weather = load_weather_data(data_dir, region="CNI")

        if not weather.empty:
            # Expand to hourly level
            weather_hourly = expand_daily_to_hourly(weather, features["timestamp"])

            if not weather_hourly.empty:
 # mergeweatherdata
                features = features.merge(
                    weather_hourly.drop(columns=["date"]),
                    on="timestamp",
                    how="left"
                )
 print(f" weatherdatamergeok: {len(weather.columns) - 1} cols")
            else:
 print(" warn: weatherdatafailed")
        else:
 print(" : toweatherdata")
    else:
 print("\n[2/5] weatherdata")

 # 3. loadmergedata
    if include_hydro:
 print("\n[3/5] data...")
        hydro_data = load_hydro_data(data_dir, lake_codes=CNI_HYDRO_LAKES)

        if hydro_data:
 # mergehasdata
            hydro_merged = merge_hydro_data(hydro_data)

            if not hydro_merged.empty:
                # Expand to hourly level
                hydro_hourly = expand_daily_to_hourly(hydro_merged, features["timestamp"])

                if not hydro_hourly.empty:
 # mergedata
                    features = features.merge(
                        hydro_hourly.drop(columns=["date"]),
                        on="timestamp",
                        how="left"
                    )
 print(f" datamergeok: {len(hydro_merged.columns) - 1} cols")
                else:
 print(" warn: datafailed")
            else:
 print(" warn: datamergefailed")
        else:
 print(" : todata")
    else:
 print("\n[3/5] data")

 # 4. final
 print("\n[4/5] final...")
    features = features.sort_values(["region", "timestamp"]).reset_index(drop=True)

 # 5. data
 print("\n[5/5] data")
    print("=" * 80)
    print(f"  Total records: {len(features):,}")
 print(f" cols: {len(features.columns)}")
 print(f" Date range: {features['timestamp'].min()} {features['timestamp'].max()}")

 # classstats
    market_cols = [c for c in features.columns if c not in ["region", "timestamp"]]
    weather_cols = [c for c in features.columns if
                    "_CNI" in c and any(x in c for x in ["T2M", "WS2M", "RH2M", "PRECTOT", "ALLSKY"])]
    hydro_cols = [c for c in features.columns if any(x in c for x in ["lake_level", "storage_", "contingent_"])]

 print(f"\n cols:")
 print(f" - : {len(market_cols) - len(weather_cols) - len(hydro_cols)} cols")
 print(f" - weatherdata: {len(weather_cols)} cols")
 print(f" - data: {len(hydro_cols)} cols")

 # missingvaluestats
 print(f"\n missingvaluestats:")
    missing = features.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if len(missing) > 0:
 print(f" hasmissing cols: {len(missing)}")
 print(f" missing 5 cols:")
        for col, count in missing.head(5).items():
            pct = count / len(features) * 100
            print(f"      {col}: {pct:.2f}%")
    else:
 print(f" [OK] missingdata!")

    print("\n" + "=" * 80)
 print("featuredone!")
    print("=" * 80)

    return features


if __name__ == "__main__":
 parser = argparse.ArgumentParser(description="asCNIhoursfeatureweather")
    parser.add_argument("--input_csv", required=True, help="Input directory containing CSV files")
    parser.add_argument("--outdir", required=True, help="Output directory")
 parser.add_argument("--no-weather", action="store_true", help="notweatherdata")
 parser.add_argument("--no-hydro", action="store_true", help="notdata")
    args = parser.parse_args()

    data_dir = Path(args.input_csv)
    out_dir = Path(args.outdir)

    # Create output directory
    out_dir.mkdir(parents=True, exist_ok=True)

 print(f"\nconfig:")
 print(f" inputdir: {data_dir}")
    print(f"  Output directory: {out_dir}")
 print(f" weather: {not args.no_weather}")
 print(f" : {not args.no_hydro}")

    out_base = out_dir / "nz_hourly_features_CNI_complete"

 # feature
    df = build_hourly_table(
        data_dir,
        include_weather=not args.no_weather,
        include_hydro=not args.no_hydro
    )

    if not df.empty:
        yyyymm = parse_dt(df["timestamp"]).dt.strftime("%Y%m").min()
        out_csv = f"{out_base}_{yyyymm}.csv"
        out_parq = f"{out_base}_{yyyymm}.parquet"
    else:
        out_csv = f"{out_base}.csv"
        out_parq = f"{out_base}.parquet"

 print(f"\nsavefile...")
    print(f"  CSV: {out_csv}")
    df.to_csv(out_csv, index=False)

    try:
        print(f"  Parquet: {out_parq}")
        df.to_parquet(out_parq, index=False)
    except Exception as e:
 print(f" Parquetsavefailed: {e}")

 print(f"\n✅ doneoutputfile: {out_csv}")