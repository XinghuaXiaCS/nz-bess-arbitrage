# data.py
import pandas as pd

def load_market_data(dcfg):
    path = dcfg["csv_path"]
    ts_col = dcfg.get("ts_col", "Timestamp")
 ref_col = dcfg.get("ref_price_col", "RTP_5m") # 5min
 set_col = dcfg.get("settle_price_col", "FinalPrice_30m")# 30min

    df = pd.read_csv(path)
    df = df.rename(columns={
        ts_col: "timestamp",
        ref_col: "ref_price",
        set_col: "settle_price"
    })
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

 # hours0..47will5minashours
    df["date"] = df["timestamp"].dt.date
    df["tp30"] = ((df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute) // 30).astype(int)

 # as“inhourshours”pricecannotshift
    df["settle_price_prev"] = df["settle_price"].shift(1).bfill()

 # 
    n = len(df)
    val_ratio = float(dcfg.get("val_ratio", 0.1))
    test_ratio = float(dcfg.get("test_ratio", 0.1))
    n_test = int(n * test_ratio)
    n_val  = int(n * val_ratio)
    splits = {
        "train_slice": slice(0, n - n_val - n_test),
        "val_slice":   slice(n - n_val - n_test, n - n_test),
        "test_slice":  slice(n - n_test, n)
    }
    return df, splits
