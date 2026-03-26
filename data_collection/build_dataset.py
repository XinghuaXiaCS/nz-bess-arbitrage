# data - ashas4018 rowsdata
import pandas as pd
import numpy as np
import os
import glob
from datetime import datetime

# Set data paths
DATA_FOLDER = r"F:\MPS in Data Science\Data Science_Research Project_DATACSI 791\Energy Arbitrage\data"


def diagnose_data_coverage():
    """Diagnose data coverage range issue"""

    print("=" * 60)
    print("Data coverage range diagnosis")
    print("=" * 60)

    # 1. Check all price files
    print("\n1. Check price file coverage:")
    print("-" * 40)

    price_files = glob.glob(os.path.join(DATA_FOLDER, '*FinalEnergyPrices*.csv'))
    print(f"Found {len(price_files)}  price files")

    price_date_ranges = []
    total_price_records = 0

    for file in sorted(price_files):
        filename = os.path.basename(file)
        try:
            df = pd.read_csv(file)
            df['TradingDate'] = pd.to_datetime(df['TradingDate'])

            date_range = (df['TradingDate'].min(), df['TradingDate'].max())
            unique_dates = df['TradingDate'].nunique()
            unique_regions = df['PointOfConnection'].nunique()

            price_date_ranges.append(date_range)
            total_price_records += len(df)

            print(f"  {filename}")
            print(f"    Date range: {date_range[0].strftime('%Y-%m-%d')} to {date_range[1].strftime('%Y-%m-%d')}")
            print(f"    Unique dates: {unique_dates}")
            print(f"    Unique regions: {unique_regions}")
            print(f"    Total records: {len(df)}")

        except Exception as e:
            print(f"  {filename}: Read error: {e}")

    # Calculate overall coverage of price data
    if price_date_ranges:
        all_start_dates = [dr[0] for dr in price_date_ranges]
        all_end_dates = [dr[1] for dr in price_date_ranges]
        overall_start = min(all_start_dates)
        overall_end = max(all_end_dates)
        expected_days = (overall_end - overall_start).days + 1

        print(f"\nOverall price data coverage:")
        print(f"  Overall time range: {overall_start.strftime('%Y-%m-%d')} to {overall_end.strftime('%Y-%m-%d')}")
        print(f"  Expected days: {expected_days}")
        print(f"  Total records: {total_price_records}")

 # 2. weatherfile
 print("\n2. weatherfilerange:")
    print("-" * 40)

    weather_file = os.path.join(DATA_FOLDER, 'daily_weather.csv')

    if os.path.exists(weather_file):
        try:
            weather_df = pd.read_csv(weather_file)
            weather_df['date'] = pd.to_datetime(weather_df['date'])

            weather_start = weather_df['date'].min()
            weather_end = weather_df['date'].max()
            unique_dates = weather_df['date'].nunique()
            unique_regions = weather_df['region'].nunique()

 print(f" weatherfile: daily_weather.csv")
            print(f"    Date range: {weather_start.strftime('%Y-%m-%d')} to {weather_end.strftime('%Y-%m-%d')}")
            print(f"    Unique dates: {unique_dates}")
            print(f"    Unique regions: {unique_regions}")
            print(f"    Total records: {len(weather_df)}")

            expected_weather_days = (weather_end - weather_start).days + 1
            print(f"    Expected days: {expected_weather_days}")

        except Exception as e:
 print(f" weatherfilereaderror: {e}")
    else:
 print(" toweatherfile")

 # 3. itsfile
 print("\n3. itsdatafile:")
    print("-" * 40)

    other_patterns = {
 'data': '*Generation_MD*.csv',
 'price': '*FinalReservePrices*.csv',
 'HVDC': '*HVDC_flows*.csv'
    }

    for data_type, pattern in other_patterns.items():
        files = glob.glob(os.path.join(DATA_FOLDER, pattern))
 print(f" {data_type}: {len(files)} file")

 if files and len(files) <= 5: # filenotfile
 for file in sorted(files)[:3]: # 3
                filename = os.path.basename(file)
                try:
 df = pd.read_csv(file, nrows=10) # read10 rows
 print(f" {filename}: {df.shape[1]} cols")
                except Exception as e:
 print(f" {filename}: readerror")


def analyze_merged_data():
 """merge data"""

    print("\n" + "=" * 60)
 print("mergedata")
    print("=" * 60)

    merged_file = os.path.join(DATA_FOLDER, 'simple_merged_data.csv')

    if not os.path.exists(merged_file):
 print("tomergedatafile")
        return

    try:
        df = pd.read_csv(merged_file, index_col=0, parse_dates=True)

 print(f"mergedata:")
        print(f"  Data shape: {df.shape}")
        print(f"  Time range: {df.index.min()} to {df.index.max()}")
 print(f" days: {len(df)}")

        expected_days = (df.index.max() - df.index.min()).days + 1
        print(f"  Expected days: {expected_days}")
 print(f" missingdays: {expected_days - len(df)}")

 # cols 
 print(f"\n cols:")
        date_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq='D')
        missing_dates = date_range.difference(df.index)

        if len(missing_dates) > 0:
 print(f" missing: {len(missing_dates)}")
 print(f" missing: {missing_dates[:10].tolist()}")

 # missing 
            if len(missing_dates) > 0:
                missing_df = pd.DataFrame({'missing_date': missing_dates})
                missing_df['year'] = missing_df['missing_date'].dt.year
                missing_by_year = missing_df['year'].value_counts().sort_index()

 print(f" yearstatsmissingdays:")
                for year, count in missing_by_year.items():
 print(f" {year}: {count} ")
        else:
 print(f" colsmissing")

 # cols missingvalue
 print(f"\n colsmissingvalue:")
        missing_cols = df.isnull().sum()
        missing_cols = missing_cols[missing_cols > 0].sort_values(ascending=False)

        if len(missing_cols) > 0:
 print(f" hasmissingvalue cols: {len(missing_cols)}")
 print(f" missingvalue 10 cols:")
            for col, missing_count in missing_cols.head(10).items():
                missing_pct = (missing_count / len(df)) * 100
                print(f"    {col}: {missing_count} ({missing_pct:.1f}%)")

 # data
 print(f"\ndata:")
        price_cols = [col for col in df.columns if
                      any(region in str(col) for region in ['UNI', 'CNI', 'LNI', 'USI', 'LSI'])]
        weather_cols = [col for col in df.columns if
                        any(weather in col for weather in ['Temperature', 'Wind', 'Humidity'])]

 print(f" price cols: {len(price_cols)}")
 print(f" weather cols: {len(weather_cols)}")
 print(f" its cols: {df.shape[1] - len(price_cols) - len(weather_cols)}")

        if price_cols:
 print(f" price cols: {price_cols[:5]}")
        if weather_cols:
 print(f" weather cols: {weather_cols[:5]}")

    except Exception as e:
 print(f"mergedata: {e}")


def suggest_fixes():
 """"""

    print("\n" + "=" * 60)
 print("")
    print("=" * 60)

 print("\ncan :")
 print("1. 3 price filesastest")
 print("2. datafilecanhas")
 print("3. year datafilecanmissing")
 print("4. datamergecan")

 print("\n:")
 print("1. ishasyear(2014-2024) datafilein")
 print("2. hasfilenotis3")
 print("3. datamergehasdata")
 print("4. valrawdatafile ")


def create_improved_loader():
 """ dataload"""

    print("\n" + "=" * 60)
 print(" dataload")
    print("=" * 60)

 print("\ninloaddatahasfile...")

    price_files = glob.glob(os.path.join(DATA_FOLDER, '*FinalEnergyPrices*.csv'))
    print(f"Found {len(price_files)}  price files")

    all_prices = []

    for i, file in enumerate(sorted(price_files)):
        filename = os.path.basename(file)
 print(f" [{i + 1}/{len(price_files)}] : {filename}")

        try:
            df = pd.read_csv(file)
            df['TradingDate'] = pd.to_datetime(df['TradingDate'])

 # 
            daily_prices = df.groupby(['TradingDate', 'PointOfConnection'])[
                'DollarsPerMegawattHour'].mean().reset_index()
            all_prices.append(daily_prices)

            print(
 f" ok: {daily_prices['TradingDate'].nunique()} , {daily_prices['PointOfConnection'].nunique()} ")

        except Exception as e:
 print(f" error: {e}")

    if all_prices:
 print(f"\nmergehasdata...")
        combined_prices = pd.concat(all_prices, ignore_index=True)

 print(f"merge: {len(combined_prices)}")
 print(f": {combined_prices['TradingDate'].nunique()}")
 print(f": {combined_prices['PointOfConnection'].nunique()}")

 # 
        price_pivot = combined_prices.pivot(index='TradingDate',
                                            columns='PointOfConnection',
                                            values='DollarsPerMegawattHour')

 print(f"data: {price_pivot.shape}")
        print(f"Time range: {price_pivot.index.min()} to {price_pivot.index.max()}")
 print(f" cols: {price_pivot.columns.tolist()}")

 # savedata
        price_output = os.path.join(DATA_FOLDER, 'complete_price_data.csv')
        price_pivot.to_csv(price_output)
 print(f"dataalreadysaveto: {price_output}")

        return price_pivot

    return pd.DataFrame()


def main():
 """function"""

 print("data - ashas4018 rows")

 # 1. datarange
    diagnose_data_coverage()

 # 2. mergedata
    analyze_merged_data()

 # 3. 
    suggest_fixes()

 # 4. is dataload
 print(f"\nis rows dataload? (y/n)")
    response = input().lower().strip()

    if response in ['y', 'yes']:
        complete_data = create_improved_loader()
        if not complete_data.empty:
 print(f"\nokdata: {complete_data.shape}")
        else:
 print("datafailed")


if __name__ == "__main__":
    main()