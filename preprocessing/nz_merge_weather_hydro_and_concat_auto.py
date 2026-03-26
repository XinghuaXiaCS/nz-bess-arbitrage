
import argparse
from pathlib import Path
import shutil
import pandas as pd

REGIONS = ["UNI","CNI","LNI","USI","LSI"]
WEATHER_FILENAMES = [f"weather_{r}_2014-01-01_2024-12-31.csv" for r in REGIONS]
NI_LAKES = ["NI_TPO_Storage_LakeTaupo.csv", "NI_WKA_Storage_LakeWaikaremoana.csv"]
SI_LAKES = ["SI_HWE_Storage_LakeHawea.csv","SI_MAN_Storage_LakeManapouri.csv","SI_OHA_Storage_LakeOhau.csv",
            "SI_PKI_Storage_LakePukaki.csv","SI_TAU_Storage_LakeTeAnau.csv","SI_TKA_Storage_LakeTekapo.csv",
            "SI_WAN_Storage_LakeWanaka.csv","SI_WPU_Storage_LakeWakatipu.csv"]
HYDRO_FILENAMES = NI_LAKES + SI_LAKES

def copy_if_missing(names, src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for name in names:
        dfile = dst / name
        if dfile.exists():
            print(f"[OK] Found in monthly_dir: {name}")
            continue
        sfile = src / name
        if sfile.exists():
            shutil.copy2(sfile, dfile)
            print(f"[COPY] {name}  {sfile}  ->  {dfile}")
        else:
            print(f"[MISS] {name} not found in raw_dir or monthly_dir")

def concat_monthlies(monthly_dir: Path) -> pd.DataFrame:
    files = sorted(monthly_dir.glob("nz_hourly_features_*.csv"))
    if not files:
        raise FileNotFoundError(f"No monthly files found in {monthly_dir}: nz_hourly_features_*.csv")
    parts = []
    for f in files:
        df = pd.read_csv(f, parse_dates=["timestamp"], dtype={"region":"string"}, low_memory=False)
        parts.append(df)
    full = pd.concat(parts, ignore_index=True).sort_values(["region","timestamp"]).reset_index(drop=True)
    full["region"] = full["region"].astype(str).str.strip()
    if "date" in full.columns:
        full["date"] = pd.to_datetime(full["date"], errors="coerce", dayfirst=True).dt.floor("D")
    else:
        full["date"] = pd.to_datetime(full["timestamp"]).dt.floor("D")
    return full

def load_weather(monthly_dir: Path) -> pd.DataFrame:
    parts = []
    for r in REGIONS:
        p = monthly_dir / f"weather_{r}_2014-01-01_2024-12-31.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing weather file in monthly_dir: {p}")
        d = pd.read_csv(p)
        if "date" not in d.columns:
            raise ValueError(f"'date' column missing in {p.name}")
        d["date"] = pd.to_datetime(d["date"], errors="coerce", dayfirst=True).dt.floor("D")
        d["region"] = r
        parts.append(d)
    return pd.concat(parts, ignore_index=True)

def load_lake_daily(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    if "Date" in df.columns and "Time" in df.columns:
        dt = pd.to_datetime(df["Date"] + " " + df["Time"], errors="coerce", dayfirst=True, infer_datetime_format=True)
    else:
        date_col = "Date" if "Date" in df.columns else next((c for c in df.columns if "date" in c.lower()), None)
        dt = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True, infer_datetime_format=True)
    df["date"] = pd.to_datetime(dt).dt.floor("D")
    val_col = next((c for c in df.columns if "Active storage" in c), None)
    if val_col is None:
        val_col = next((c for c in df.columns if "Lake level" in c), None)
    if val_col is None:
        raise ValueError(f"Cannot find storage/level column in {p.name}")
    d = df.groupby("date", as_index=False)[val_col].mean().rename(columns={val_col:"storage_Mm3"})
    return d

def build_hydro(monthly_dir: Path) -> pd.DataFrame:
    ni = pd.concat([load_lake_daily(monthly_dir / fn) for fn in NI_LAKES], ignore_index=True).groupby("date", as_index=False)["storage_Mm3"].sum()
    si = pd.concat([load_lake_daily(monthly_dir / fn) for fn in SI_LAKES], ignore_index=True).groupby("date", as_index=False)["storage_Mm3"].sum()
    rows = []
    for _, r in ni.iterrows():
        for reg in ["UNI","CNI","LNI"]:
            rows.append({"region": reg, "date": r["date"], "hydro_storage_Mm3_island": r["storage_Mm3"]})
    for _, r in si.iterrows():
        for reg in ["USI","LSI"]:
            rows.append({"region": reg, "date": r["date"], "hydro_storage_Mm3_island": r["storage_Mm3"]})
    h = pd.DataFrame(rows)
    # z-score per island
    island = {"UNI":"NI","CNI":"NI","LNI":"NI","USI":"SI","LSI":"SI"}
    h["island"] = h["region"].map(island)
    outs = []
    for isl, g in h.groupby("island"):
        mu = g["hydro_storage_Mm3_island"].mean()
        sd = g["hydro_storage_Mm3_island"].std(ddof=0) or 1.0
        gg = g.copy()
        gg["hydro_storage_island_z"] = (gg["hydro_storage_Mm3_island"] - mu) / sd
        outs.append(gg)
    return pd.concat(outs, ignore_index=True).drop(columns=["island"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--monthly_dir", required=True, help="Folder containing nz_hourly_features_YYYYMM.csv")
    ap.add_argument("--raw_dir", required=True, help="Folder containing weather_*.csv and NI_*/SI_* lake CSVs")
    ap.add_argument("--out_name", default="nz_hourly_features_with_weather_hydro_all")
    args = ap.parse_args()

    monthly_dir = Path(args.monthly_dir)
    raw_dir = Path(args.raw_dir)
    if not monthly_dir.exists():
        raise FileNotFoundError(f"monthly_dir not found: {monthly_dir}")
    if not raw_dir.exists():
        raise FileNotFoundError(f"raw_dir not found: {raw_dir}")

    print("[1/4] Checking/copying weather files into monthly_dir ...")
    copy_if_missing(WEATHER_FILENAMES, raw_dir, monthly_dir)

    print("[2/4] Checking/copying hydro lake files into monthly_dir ...")
    copy_if_missing(HYDRO_FILENAMES, raw_dir, monthly_dir)

    print("[3/4] Concatenating monthly hourly features ...")
    base = concat_monthlies(monthly_dir)

    print("[4/4] Loading weather/hydro and merging ...")
    w = load_weather(monthly_dir)
    # enforce dtypes
    base["date"] = pd.to_datetime(base["date"]).dt.floor("D")
    w["date"] = pd.to_datetime(w["date"]).dt.floor("D")
    base["region"] = base["region"].astype(str).str.strip()
    w["region"] = w["region"].astype(str).str.strip()
    all_ = base.merge(w, on=["region","date"], how="left")

    h = build_hydro(monthly_dir)
    h["date"] = pd.to_datetime(h["date"]).dt.floor("D")
    h["region"] = h["region"].astype(str).str.strip()
    all_ = all_.merge(h, on=["region","date"], how="left")

    all_ = all_.sort_values(["region","timestamp"]).reset_index(drop=True)
    out_csv = monthly_dir / f"{args.out_name}.csv"
    out_parquet = monthly_dir / f"{args.out_name}.parquet"
    all_.to_csv(out_csv, index=False)
    try:
        all_.to_parquet(out_parquet, index=False)
    except Exception:
        pass
    print(str(out_csv))

if __name__ == "__main__":
    main()
