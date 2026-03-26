# data - asPrice column not found

import pandas as pd
import numpy as np
import os

# Set data paths
DATA_FOLDER = r"F:\MPS in Data Science\Data Science_Research Project_DATACSI 791\Energy Arbitrage\data"


def inspect_all_data_files():
 """hascan datafile"""

    print("=" * 60)
 print("datafile")
    print("=" * 60)

 # file cols
    files_to_check = [
        'final_electricity_dataset.csv',
        'regional_price_data.csv',
        'complete_price_data.csv',
        'simple_merged_data.csv',
        'processed_electricity_data.csv'
    ]

    available_files = []

    for filename in files_to_check:
        filepath = os.path.join(DATA_FOLDER, filename)

 print(f"\nfile: {filename}")

        if os.path.exists(filepath):
 print(f" ✓ filein")

            try:
 # readfile
                df = pd.read_csv(filepath, index_col=0, parse_dates=True, nrows=5)

                print(f"  Data shape: {df.shape}")
                print(f"  Time range: {df.index.min()} to {df.index.max()}")
 print(f" cols: {len(df.columns)}")
 print(f" cols: {df.columns.tolist()}")

 # ishasprice cols
                price_cols = [col for col in df.columns if 'price' in col.lower()]
                if price_cols:
 print(f" price cols: {price_cols}")
                else:
 print(f" ⚠️ toprice cols")

 # data
 print(f" data:")
                print(df.head(2))

                available_files.append((filename, df.columns.tolist()))

            except Exception as e:
 print(f" ✗ readerror: {e}")
        else:
 print(f" ✗ filenotin")

    return available_files


def analyze_specific_file(filename):
 """file"""

    filepath = os.path.join(DATA_FOLDER, filename)

    if not os.path.exists(filepath):
 print(f"filenotin: {filename}")
        return None

 print(f"\n: {filename}")
    print("=" * 40)

    try:
 # readfile
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)

 print(f"data:")
 print(f" : {df.shape}")
        print(f"  Time range: {df.index.min()} to {df.index.max()}")
 print(f" : {df.memory_usage(deep=True).sum() / 1024 ** 2:.1f} MB")

 # cols
 print(f"\n cols:")
 print(f" cols: {len(df.columns)}")

 # classclass cols
        price_cols = [col for col in df.columns if 'price' in col.lower()]
        generation_cols = [col for col in df.columns if 'generation' in col.lower()]
        weather_cols = [col for col in df.columns if
                        any(w in col.lower() for w in ['temperature', 'wind', 'humidity', 'precipitation'])]
        demand_cols = [col for col in df.columns if 'demand' in col.lower()]

 print(f" price cols ({len(price_cols)}): {price_cols}")
 print(f" cols ({len(generation_cols)}): {generation_cols}")
 print(f" weather cols ({len(weather_cols)}): {weather_cols[:5]}{'...' if len(weather_cols) > 5 else ''}")
 print(f" cols ({len(demand_cols)}): {demand_cols}")

 # its cols
        other_cols = [col for col in df.columns if col not in price_cols + generation_cols + weather_cols + demand_cols]
 print(f" its cols ({len(other_cols)}): {other_cols[:10]}{'...' if len(other_cols) > 10 else ''}")

        # Data quality check
 print(f"\ndata:")
        missing_counts = df.isnull().sum()
        missing_cols = missing_counts[missing_counts > 0]
 print(f" hasmissingvalue cols: {len(missing_cols)}")

        if len(missing_cols) > 0:
 print(f" missingvalue 5 cols:")
            for col, count in missing_cols.head().items():
                pct = (count / len(df)) * 100
                print(f"    {col}: {count} ({pct:.1f}%)")

 # data
 print(f"\ndata (3 rows):")
        print(df.head(3))

        return df

    except Exception as e:
 print(f"file: {e}")
        import traceback
        traceback.print_exc()
        return None


def fix_column_names(df):
 """ cols"""

 print(f"\n cols...")

 # cols
    column_mapping = {}

    for col in df.columns:
        original_col = col

        # Process price column
        if any(region in col.upper() for region in ['UNI', 'CNI', 'LNI', 'USI', 'LSI']):
            if 'price' not in col.lower():
 # isprice colsPrice_
                if col.upper() in ['UNI', 'CNI', 'LNI', 'USI', 'LSI']:
                    column_mapping[col] = f'Price_{col.upper()}'

 # isalreadyis
        if col.startswith('Price_'):
 continue # alreadyis

 # colsnotispricecan
        for region in ['UNI', 'CNI', 'LNI', 'USI', 'LSI']:
            if region in col.upper() and 'price' not in col.lower():
 # iscanisprice colsvalueclassrange
                if df[col].dtype in ['float64', 'int64']:
 if df[col].min() > 0 and df[col].max() < 10000: # pricerange
                        column_mapping[col] = f'Price_{region}'
                        break

    if column_mapping:
 print(f" cols:")
        for old, new in column_mapping.items():
            print(f"    {old} -> {new}")

 # 
        df_fixed = df.rename(columns=column_mapping)
        return df_fixed
    else:
 print(f" cols")
        return df


def create_test_dataset():
 """testdataval"""

 print(f"\ntestdata...")

 # readhas datafile
    available_files = inspect_all_data_files()

    if not available_files:
 print("hascan datafile")
        return None

 # file
    best_file = None
    max_cols = 0

    for filename, columns in available_files:
        if len(columns) > max_cols:
            max_cols = len(columns)
            best_file = filename

 print(f" file: {best_file}")

    df = analyze_specific_file(best_file)

    if df is None:
        return None

 # cols
    df_fixed = fix_column_names(df)

 # results
    price_cols = [col for col in df_fixed.columns if col.startswith('Price_')]

    if price_cols:
 print(f"\n✓ ok! toprice cols: {price_cols}")

 # save data
        output_file = os.path.join(DATA_FOLDER, 'fixed_electricity_dataset.csv')
        df_fixed.to_csv(output_file)
 print(f" dataalreadysave: {output_file}")

        return df_fixed
    else:
 print(f"\n⚠️ toprice cols")
 print(f"has cols: {df_fixed.columns.tolist()}")

 # price colsnotto
 print(f"\nprice cols...")

 # can price colsvalue colsrange
        potential_price_cols = []

        for col in df_fixed.columns:
            if df_fixed[col].dtype in ['float64', 'int64']:
                if df_fixed[col].min() > 0 and df_fixed[col].max() < 10000:
                    potential_price_cols.append(col)

 print(f"inprice cols: {potential_price_cols[:10]}")

        if potential_price_cols:
 # 5isnot price
            for i, col in enumerate(potential_price_cols[:5]):
                region = ['UNI', 'CNI', 'LNI', 'USI', 'LSI'][i]
                df_fixed[f'Price_{region}'] = df_fixed[col]

            output_file = os.path.join(DATA_FOLDER, 'manual_fixed_dataset.csv')
            df_fixed.to_csv(output_file)
 print(f" dataalreadysave: {output_file}")

            return df_fixed

        return None


def main():
 """function"""

 print("data")
    print("=" * 60)

 # 1. hasdatafile
    available_files = inspect_all_data_files()

    if not available_files:
 print("\nhastodatafile!")
 print(" rowsdataload")
        return

 # 2. data
    fixed_dataset = create_test_dataset()

    if fixed_dataset is not None:
 print(f"\ndataok!")
 print(f"incan data rows")

 # 
 print(f"\n:")
 print(f"1. infile:")
        print(f"   final_file = os.path.join(DATA_FOLDER, 'fixed_electricity_dataset.csv')")
 print(f"2. orin load_final_dataset() functionfile")

    else:
 print(f"\ndatafailed")
 print(f"rawdatafile ")


if __name__ == "__main__":
    main()