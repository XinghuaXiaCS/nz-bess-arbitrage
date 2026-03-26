"""
CNI Only Version - Minimal changes from reference code
1) CNI POCfilter 2) region map
"""
import pandas as pd
import numpy as np
from pathlib import Path
import re
import sys
from typing import List, Dict

# --- CNI target POC set ---
CNI_POCS = {
 'ARA2201', 'ATI2201', 'KPO1101', 'MTI2201', 'OHK2201', 'WPA2201', 'WKM2201', # Waikatohydro
    'KAW0111', 'KAW0112', 'KAW1101', 'NAP2202', 'WRK0331', 'NAP2201',  # Geothermal
    'LTN2201', 'WVY1101'  # Wind
}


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
 df = filter_cni_and_add_region(df) # CNIfilter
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
 if isl in ["NI", "NO"]: # North Island - CNIinNorth Island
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
 df = filter_cni_and_add_region(df) # CNIfilter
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
 # CNIinNorth IslandHVDCvaluefromNorth IslandtoSouth Island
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
 df = filter_cni_and_add_region(df) # CNIfilter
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

 # cols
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


def build_hourly_table(data_dir: Path) -> pd.DataFrame:
    data_dir = Path(data_dir)
    prices = build_prices(data_dir)
    reserves = build_reserves(data_dir)
    grids = build_grid_by_region(data_dir)
    hvdc = build_hvdc(data_dir)
    gen = build_generation(data_dir)

    def safe_merge(a, b):
        if a.empty: return b
        if b.empty: return a
        return a.merge(b, on=["region", "timestamp"], how="outer")

    features = prices
    for piece in [reserves, grids["export"], grids["import"], grids["net"], hvdc, gen]:
        features = safe_merge(features, piece)
    features = features.sort_values(["region", "timestamp"]).reset_index(drop=True)
    return features


if __name__ == "__main__":
    import argparse

 parser = argparse.ArgumentParser(description="asCNIhoursfeature")
    parser.add_argument("--input_csv", required=True, help="Input directory containing CSV files")
    parser.add_argument("--outdir", required=True, help="Output directory")
    args = parser.parse_args()

    data_dir = Path(args.input_csv)
    out_dir = Path(args.outdir)

    # Create output directory
    out_dir.mkdir(parents=True, exist_ok=True)

 print(f"readdatadir: {data_dir}")
    print(f"Output directory: {out_dir}")

    out_base = out_dir / "nz_hourly_features_CNI"

 print("startdata...")
    df = build_hourly_table(data_dir)

 print(f" data rows: {len(df)}")

    if not df.empty:
        yyyymm = parse_dt(df["timestamp"]).dt.strftime("%Y%m").min()
        out_csv = f"{out_base}_{yyyymm}.csv"
        out_parq = f"{out_base}_{yyyymm}.parquet"
    else:
        out_csv = f"{out_base}.csv"
        out_parq = f"{out_base}.parquet"

 print(f"saveCSVto: {out_csv}")
    df.to_csv(out_csv, index=False)

    try:
 print(f"saveParquetto: {out_parq}")
        df.to_parquet(out_parq, index=False)
    except Exception as e:
 print(f"Parquetsavefailed: {e}")

 print(f"doneoutputfile: {out_csv}")