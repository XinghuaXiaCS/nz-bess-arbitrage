# -*- coding: utf-8 -*-
# convert_wide_to_long_format.py ()
# will5region dataas

import pandas as pd
import numpy as np
from pathlib import Path
import argparse


def convert_wide_to_long(
        input_csv,
        output_csv,
        regions=["CNI", "UNI", "LNI", "USI", "LSI"],
        price_col="price_NZ$/MWh",
        forecast_col="tft_pred",
        timestamp_col="timestamp",
        region_col="region"
):
    """
 as
    """

    print(f"\n{'=' * 70}")
 print("data → ")
    print(f"{'=' * 70}")

    # Read data
 print(f"\nreadfile: {input_csv}")
    df = pd.read_csv(input_csv, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

 print(f"rawdata: {df.shape}")
 print(f" cols: {list(df.columns)}")

 # cols
    required_cols = [region_col, timestamp_col, price_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

 # region cols NaNvalue
 print(f"\nregion cols...")
 print(f" raw rows: {len(df):,}")

 # NaN
    nan_count = df[region_col].isna().sum()
    if nan_count > 0:
 print(f" {nan_count:,} rowsregionasNaNwill")
        df = df.dropna(subset=[region_col])
 print(f" rows: {len(df):,}")

 # region colsisclass
    df[region_col] = df[region_col].astype(str).str.strip()

 # region
    available_regions = sorted(df[region_col].unique())
 print(f"\ncanregion: {available_regions}")
 print(f"regiondata:")
    for region in available_regions:
        count = (df[region_col] == region).sum()
        print(f"  {region}: {count:,} rows")

 # ishas region
    missing_regions = set(regions) - set(available_regions)
    if missing_regions:
 print(f"\n⚠️ warn: region {missing_regions}")
        regions = [r for r in regions if r in available_regions]
 print(f"willregion: {regions}")

    if not regions:
 raise ValueError("hasto region")

 # region
    df = df[df[region_col].isin(regions)].copy()
 print(f"\ndata: {df.shape}")

    # Convert timestamps
 print(f"\n...")
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors='coerce')

 # 
    invalid_ts = df[timestamp_col].isna().sum()
    if invalid_ts > 0:
 print(f" {invalid_ts:,} rowswill")
        df = df.dropna(subset=[timestamp_col])

    print(f"  Time range: {df[timestamp_col].min()} to {df[timestamp_col].max()}")

 # year cols
    df['year'] = df[timestamp_col].dt.year

    # Process price column
 print(f"\nprice cols...")
    df[price_col] = pd.to_numeric(df[price_col], errors='coerce')

 # price
    invalid_price = df[price_col].isna().sum()
    if invalid_price > 0:
 print(f" {invalid_price:,} rowsprice")
 # canorvalue
 print(f" missingprice")
        df[price_col] = df.groupby(region_col)[price_col].fillna(method='ffill')
        df[price_col] = df.groupby(region_col)[price_col].fillna(method='bfill')

 # tft_pred cols
 print(f"\nforecast cols '{forecast_col}'...")

    if forecast_col not in df.columns:
 print(f" to cols cols")
        df[forecast_col] = np.nan
    else:
        df[forecast_col] = pd.to_numeric(df[forecast_col], errors='coerce')

    # Check 2024 data
    df_2024 = df[df['year'] == 2024]
    if len(df_2024) > 0:
        pred_2024_count = df_2024[forecast_col].notna().sum()
        pred_2024_coverage = pred_2024_count / len(df_2024) * 100
        print(f"  2024 data: {len(df_2024):,} rows")
 print(f" 2024yearforecastdata: {pred_2024_count:,} rows ({pred_2024_coverage:.1f}%)")
    else:
 print(f" to2024yeardata")

 # strategyhasforecastvalue price
    mask_no_pred = df[forecast_col].isna()
    df.loc[mask_no_pred, forecast_col] = df.loc[mask_no_pred, price_col]

 print(f" forecast cols: {df[forecast_col].notna().mean() * 100:.1f}%")

 # cols
    keep_cols = [timestamp_col, region_col, price_col, forecast_col]
    df_long = df[keep_cols].copy()

 # as cols
    df_long.rename(columns={
        timestamp_col: 'timestamp',
        region_col: 'region',
        price_col: 'price_NZ$/MWh',
        forecast_col: 'tft_pred'
    }, inplace=True)

 # NaN rows
    before_dropna = len(df_long)
    df_long = df_long.dropna()
    after_dropna = len(df_long)

    if before_dropna != after_dropna:
 print(f"\ndata: Removed {before_dropna - after_dropna:,} rowsNaN data")

    # Sort
    df_long = df_long.sort_values(['timestamp', 'region']).reset_index(drop=True)

    # Data quality check
    print(f"\n{'=' * 70}")
 print("data")
    print(f"{'=' * 70}")

 # regionstats
 print(f"\nregionfinaldata:")
    region_counts = df_long['region'].value_counts().sort_index()
    for region, count in region_counts.items():
 print(f" {region}: {count:,} rows ({count // 24:,} )")

 # range
 print(f"\nrange:")
 print(f" start: {df_long['timestamp'].min()}")
 print(f" : {df_long['timestamp'].max()}")
    total_days = (df_long['timestamp'].max() - df_long['timestamp'].min()).days
 print(f" : {total_days:,} ({total_days / 365.25:.1f} year)")

 # ishashasregion data
 print(f"\ndata...")
    timestamps_per_region = df_long.groupby('timestamp')['region'].count()
    expected_regions = len(regions)
    complete_timestamps = (timestamps_per_region == expected_regions).sum()
    total_timestamps = len(timestamps_per_region)
    completeness = complete_timestamps / total_timestamps * 100

 print(f" : {total_timestamps:,}")
 print(f" {expected_regions}region: {complete_timestamps:,} ({completeness:.1f}%)")

    if completeness < 100:
        incomplete_count = total_timestamps - complete_timestamps
 print(f" ⚠️ has {incomplete_count:,} datanot")

 # not 
        incomplete = timestamps_per_region[timestamps_per_region != expected_regions]
        if len(incomplete) > 0:
 print(f"\n not5:")
            for ts, count in incomplete.head().items():
                missing = expected_regions - count
 print(f" {ts}: has {count}/{expected_regions} region{missing}")

 # isnot 
 print(f"\n : not train")

 # pricestats
    print(f"\nPrice statistics:")
    for region in sorted(df_long['region'].unique()):
        df_region = df_long[df_long['region'] == region]

        price_mean = df_region['price_NZ$/MWh'].mean()
        price_std = df_region['price_NZ$/MWh'].std()
        price_min = df_region['price_NZ$/MWh'].min()
        price_max = df_region['price_NZ$/MWh'].max()

        print(f"\n  {region}:")
 print(f" price - value: {price_mean:7.2f}, std: {price_std:6.2f}")
 print(f" range: [{price_min:.2f}, {price_max:.2f}]")

 # 2024yearforecaststats
        df_2024_region = df_region[df_region['timestamp'].dt.year == 2024]
        if len(df_2024_region) > 0:
            pred_mean = df_2024_region['tft_pred'].mean()
            pred_std = df_2024_region['tft_pred'].std()

 # computeforecastvs 
            diff = df_2024_region['tft_pred'] - df_2024_region['price_NZ$/MWh']
            mae = diff.abs().mean()

 print(f" 2024forecast - value: {pred_mean:7.2f}, std: {pred_std:6.2f}")
            print(f"              MAE: {mae:6.2f}")

 # save
    print(f"\n{'=' * 70}")
 print("savedata")
    print(f"{'=' * 70}")

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df_long.to_csv(output_csv, index=False)
 print(f"✓ alreadysaveto: {output_csv}")

    file_size_mb = output_path.stat().st_size / 1024 / 1024
 print(f" filesize: {file_size_mb:.2f} MB")
    print(f"  Total rows: {len(df_long):,}")

 # 
 print(f"\n20 rowsregion4 rows:")
    print(df_long.head(20).to_string(index=False))

 # 2024year
    df_2024_all = df_long[df_long['timestamp'].dt.year == 2024]
    if len(df_2024_all) > 0:
 print(f"\n2024yeardata20 rows:")
        print(df_2024_all.head(20).to_string(index=False))

 # data
    report_path = output_path.parent / "data_conversion_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
 f.write("data\n")
        f.write("=" * 70 + "\n\n")
 f.write(f"inputfile: {input_csv}\n")
 f.write(f"outputfile: {output_csv}\n")
 f.write(f": {pd.Timestamp.now()}\n\n")

 f.write("data:\n")
        f.write(f"  Total rows: {len(df_long):,}\n")
 f.write(f" region: {len(regions)}\n")
 f.write(f" region cols: {', '.join(sorted(df_long['region'].unique()))}\n")
        f.write(f"  Time range: {df_long['timestamp'].min()} to {df_long['timestamp'].max()}\n")
 f.write(f" days: {total_days:,} \n")
 f.write(f" ratio: {completeness:.2f}%\n\n")

 f.write("regionstats:\n")
        for region in sorted(df_long['region'].unique()):
            df_r = df_long[df_long['region'] == region]
            f.write(f"\n  {region}:\n")
 f.write(f" data: {len(df_r):,} rows\n")
 f.write(f" days: {len(df_r) // 24:,} \n")
 f.write(f" pricevalue: {df_r['price_NZ$/MWh'].mean():.2f} NZ$/MWh\n")
 f.write(f" pricestd: {df_r['price_NZ$/MWh'].std():.2f}\n")
 f.write(f" pricerange: [{df_r['price_NZ$/MWh'].min():.2f}, {df_r['price_NZ$/MWh'].max():.2f}]\n")

 print(f"\n✓ dataalreadysaveto: {report_path}")

    return df_long


def validate_for_training(df_long, train_end="2022-12-31", val_end="2023-12-31"):
 """valdataistrain"""

    print(f"\n{'=' * 70}")
 print("traindataval")
    print(f"{'=' * 70}")

    train_end = pd.to_datetime(train_end)
    val_end = pd.to_datetime(val_end)

    df_train = df_long[df_long['timestamp'] <= train_end]
    df_val = df_long[(df_long['timestamp'] > train_end) & (df_long['timestamp'] <= val_end)]
    df_test = df_long[df_long['timestamp'] > val_end]

    num_regions = df_long['region'].nunique()

 print(f"\ndata:")
 print(f" train: {len(df_train):,} rows ( {len(df_train) // num_regions // 24:,} )")
    print(f"    Time range: {df_train['timestamp'].min()} to {df_train['timestamp'].max()}")

 print(f" val: {len(df_val):,} rows ( {len(df_val) // num_regions // 24:,} )")
    if len(df_val) > 0:
        print(f"    Time range: {df_val['timestamp'].min()} to {df_val['timestamp'].max()}")

 print(f" test: {len(df_test):,} rows ( {len(df_test) // num_regions // 24:,} )")
    if len(df_test) > 0:
        print(f"    Time range: {df_test['timestamp'].min()} to {df_test['timestamp'].max()}")

 # ishas data
    min_days = 30
    min_rows = min_days * 24 * num_regions

    warnings = []
    if len(df_train) < min_rows:
 warnings.append(f"traindatanot {min_days} ")
    if len(df_val) < min_rows:
 warnings.append(f"valdatanot {min_days} ")
    if len(df_test) < min_rows:
 warnings.append(f"testdatanot {min_days} ")

    if warnings:
 print(f"\n⚠️ warn:")
        for w in warnings:
            print(f"  - {w}")

    # Check 2024 data
    df_2024 = df_long[df_long['timestamp'].dt.year == 2024]
    if len(df_2024) > 0:
 print(f"\n2024yeardata:")
        print(f"  Total rows: {len(df_2024):,}")
 print(f" intest: {len(df_2024[df_2024['timestamp'] > val_end]):,}")

 # forecastdata
        pred_available = df_2024['tft_pred'].notna().sum()
        pred_is_real = (df_2024['tft_pred'] == df_2024['price_NZ$/MWh']).sum()

 print(f" forecastdatacan: {pred_available:,} / {len(df_2024):,} ({pred_available / len(df_2024) * 100:.1f}%)")
        print(
 f" forecast: {pred_available - pred_is_real:,} ({(pred_available - pred_is_real) / len(df_2024) * 100:.1f}%)")
    else:
 print(f"\n⚠️ to2024yeardata")

 # forecastdata
    total_rows = len(df_long)
    pred_available = df_long['tft_pred'].notna().sum()
    pred_is_real = (df_long['tft_pred'] == df_long['price_NZ$/MWh']).sum()
    pred_is_forecast = pred_available - pred_is_real

 print(f"\nforecastdata:")
    print(f"  Total rows: {total_rows:,}")
 print(f" forecast: {pred_is_forecast:,} ({pred_is_forecast / total_rows * 100:.1f}%)")
 print(f" price: {pred_is_real:,} ({pred_is_real / total_rows * 100:.1f}%)")

    if warnings:
 print(f"\n⚠️ inwarndata")
    else:
 print(f"\n✓ datavalcantrain")


def main():
 ap = argparse.ArgumentParser(description="regiondataas")
 ap.add_argument("--input_csv", required=True, help="inputCSVfilepath")
 ap.add_argument("--output_csv", required=True, help="outputCSVfilepath")
    ap.add_argument("--regions", type=str, default="CNI,UNI,LNI,USI,LSI",
 help="region cols")
    ap.add_argument("--price_col", default="price_NZ$/MWh",
 help="price cols")
    ap.add_argument("--forecast_col", default="tft_pred",
 help="forecastprice cols")
    ap.add_argument("--timestamp_col", default="timestamp",
 help=" cols")
    ap.add_argument("--region_col", default="region",
 help="region cols")
    ap.add_argument("--validate", action="store_true",
 help="valdataistrain")
    ap.add_argument("--train_end", default="2022-12-31")
    ap.add_argument("--val_end", default="2023-12-31")

    args = ap.parse_args()

    regions = [r.strip() for r in args.regions.split(',')]

    try:
 # data
        df_long = convert_wide_to_long(
            args.input_csv,
            args.output_csv,
            regions=regions,
            price_col=args.price_col,
            forecast_col=args.forecast_col,
            timestamp_col=args.timestamp_col,
            region_col=args.region_col
        )

 # valcan
        if args.validate:
            validate_for_training(df_long, args.train_end, args.val_end)

        print(f"\n{'=' * 70}")
 print("✓ done")
        print(f"{'=' * 70}")
 print(f"\ncan rows:")
        print(f"\npython nz_dsac_location_factor_integrated.py \\")
        print(f"    --input_csv \"{args.output_csv}\" \\")
        print(f"    --regions \"{args.regions}\" \\")
        print(f"    --control_region CNI \\")
        print(f"    --outdir ./results \\")
        print(f"    --estimate_location_factors \\")
        print(f"    --use_enhanced_features \\")
        print(f"    --use_attention \\")
        print(f"    --episodes 3000 \\")
        print(f"    --gpu")

    except Exception as e:
 print(f"\n❌ error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())