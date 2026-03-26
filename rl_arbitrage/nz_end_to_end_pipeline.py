import argparse
import shutil
import subprocess
import sys
from pathlib import Path

def month_iter(start_ym: str, end_ym: str):
    y1, m1 = map(int, start_ym.split("-"))
    y2, m2 = map(int, end_ym.split("-"))
    y, m = y1, m1
    while (y < y2) or (y == y2 and m <= m2):
        yield f"{y:04d}{m:02d}"
        m += 1
        if m > 12:
            m = 1
            y += 1

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def copy_month_files(raw_dir: Path, month_tag: str, work_dir: Path):
    # Copy all files that start with 'YYYYMM_' into work_dir
    for f in raw_dir.glob(f"{month_tag}_*.csv"):
        shutil.copy2(f, work_dir / f.name)
    # Also copy mapping files if present
    for name in ["_nsp_table.csv", "_nrr_code_map.csv"]:
        src = raw_dir / name
        if src.exists():
            shutil.copy2(src, work_dir / name)

def find_script(pathname: Path) -> Path:
    p = Path(pathname)
    if not p.exists():
        here = Path(__file__).parent
        cand = here / p.name
        if cand.exists():
            return cand
        raise FileNotFoundError(f"Script not found: {pathname}")
    return p

def run(cmd, cwd=None):
    print(">>", " ".join(map(str, cmd)))
    res = subprocess.run(cmd, cwd=cwd, check=True, text=True)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="Folder containing raw monthly CSVs like 201401_*.csv + mapping files + weather/hydro")
    ap.add_argument("--work_dir", required=True, help="Folder for intermediate monthly builds")
    ap.add_argument("--out_dir", required=True, help="Folder to place merged/all outputs and model artifacts")
    ap.add_argument("--start_ym", default="2014-01", help="Start month, e.g., 2014-01")
    ap.add_argument("--end_ym", default="2024-12", help="End month, e.g., 2024-12")
    ap.add_argument("--train_end", default="2022-12-31")
    ap.add_argument("--val_end", default="2023-12-31")
    ap.add_argument("--test_end", default="2024-12-31")
    ap.add_argument("--scripts_dir", default=".", help="Folder containing helper scripts")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    scripts_dir = Path(args.scripts_dir)

    ensure_dir(work_dir)
    ensure_dir(out_dir)

    # Resolve helper scripts
    builder = find_script(scripts_dir / "nz_hourly_feature_builder.py")
 merger = find_script(scripts_dir / "nz_merge_weather_hydro_and_concat.py") # auto
    trainer = find_script(scripts_dir / "nz_feature_engineering_and_baselines.py")

    # 1) Per-month build
    monthly_out_dir = work_dir / "monthly"
    ensure_dir(monthly_out_dir)

    for ym in month_iter(args.start_ym, args.end_ym):
        month_dir = work_dir / f"work_{ym}"
        ensure_dir(month_dir)
        # Clean old contents
        for f in month_dir.glob("*"):
            if f.is_file():
                f.unlink()
        # Copy relevant files for this month
        copy_month_files(raw_dir, ym, month_dir)
        # If no raw files for this month, skip
        if not any(month_dir.glob(f"{ym}_*.csv")):
            print(f"[WARN] No raw monthly files for {ym}, skipping.")
            continue
        # Run builder in this month folder
        run([sys.executable, str(builder), str(month_dir)])
        # Move resulting nz_hourly_features_YYYYMM.csv to monthly_out_dir
        produced = list(month_dir.glob("nz_hourly_features_*.csv"))
        if not produced:
            print(f"[WARN] Builder did not produce file for {ym}.")
            continue
        produced.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        dst = monthly_out_dir / f"nz_hourly_features_{ym}.csv"
        shutil.copy2(produced[0], dst)
        print(f"[OK] Saved monthly hourly features: {dst.name}")

 # 2) Merge weather/hydro & concat all monthsfrom raw_dir to monthly
    for f in raw_dir.glob("weather_*.csv"):
        shutil.copy2(f, monthly_out_dir / f.name)
    for f in raw_dir.glob("NI_*Storage_*.csv"):
        shutil.copy2(f, monthly_out_dir / f.name)
    for f in raw_dir.glob("SI_*Storage_*.csv"):
        shutil.copy2(f, monthly_out_dir / f.name)

 # --monthly_dir --raw_dir
    run([sys.executable, str(merger),
         "--monthly_dir", str(monthly_out_dir),
         "--raw_dir",     str(raw_dir),
         "--out_name",    "nz_hourly_features_with_weather_hydro_all"])

    merged_csv = monthly_out_dir / "nz_hourly_features_with_weather_hydro_all.csv"
    if not merged_csv.exists():
        raise FileNotFoundError("Merged all-period CSV not found.")

    # 3) Feature engineering + baselines
    (out_dir / "baselines").mkdir(parents=True, exist_ok=True)
    run([sys.executable, str(trainer),
         "--input_csv", str(merged_csv),
         "--target_col", "price_NZ$/MWh",
         "--train_end", args.train_end,
         "--val_end", args.val_end,
         "--test_end", args.test_end,
         "--outdir", str(out_dir / "baselines")])

    print("Pipeline completed successfully.")
    print("Merged dataset:", merged_csv)
    print("Metrics:", out_dir / "baselines" / "metrics.csv")

if __name__ == "__main__":
    main()
