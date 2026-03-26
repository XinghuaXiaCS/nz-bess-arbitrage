# debug_nan.py
import pandas as pd
import numpy as np

df = pd.read_csv("F:/MPS in Data Science/Data Science_Research Project_DATACSI 791/Energy Arbitrage/work/monthly/nz_hourly_features_with_tft_pred.csv")

# filter2024 CNIdata
df['timestamp'] = pd.to_datetime(df['timestamp'])
df = df[(df['timestamp'] >= '2024-01-01') &
        (df['timestamp'] < '2025-01-01') &
        (df['region'] == 'CNI')]

price_col = 'price_NZ$/MWh'
pred_col = 'tft_pred'

print("="*70)
print("🔍 pricedata")
print("="*70)

prices = df[price_col].dropna()
preds = df[pred_col].dropna()

print(f"\nPrice statistics:")
print(f" value: ${prices.mean():.2f}")
print(f" median: ${prices.median():.2f}")
print(f" value: ${prices.min():.2f}")
print(f" value: ${prices.max():.2f}")
print(f"  Std deviation: ${prices.std():.2f}")

# 🔑 value
extreme_high = prices[prices > 1000]
extreme_low = prices[prices < 10]
zero_prices = prices[prices <= 0]

print(f"\n⚠️ value:")
print(f" price > $1000: {len(extreme_high)} ({len(extreme_high)/len(prices)*100:.2f}%)")
if len(extreme_high) > 0:
 print(f" range: ${extreme_high.min():.2f} - ${extreme_high.max():.2f}")
 print(f" avg: ${extreme_high.mean():.2f}")

print(f" price < $10: {len(extreme_low)} ({len(extreme_low)/len(prices)*100:.2f}%)")
print(f" price ≤ $0: {len(zero_prices)} ")

# 🔑 forecastvalue
print(f"\nforecastvaluestats:")
print(f" value: ${preds.mean():.2f}")
print(f" value: ${preds.min():.2f}")
print(f" value: ${preds.max():.2f}")

# 🔑 computeinrange
capacity = 150.0
power = 50.0
eta = 0.95

max_charge_cost = power / eta * prices.max() # charge
max_discharge_revenue = power * eta * prices.max() # dischargerevenue

print(f"\n💰 range:")
print(f" charge: ${max_charge_cost:,.2f}")
print(f" dischargerevenue: ${max_discharge_revenue:,.2f}")
print(f" : ${max_discharge_revenue:,.2f}")

if max_discharge_revenue > 100000:
 print(f"\n🚨 warn: (${max_discharge_revenue:,.2f})")
 print(f" canQvalueNaN")
 print(f" : scale=0.001")

# ishasNaNorInf
print(f"\n🔍 data:")
print(f" priceNaN: {prices.isna().sum()}")
print(f" priceInf: {np.isinf(prices).sum()}")
print(f" forecastNaN: {preds.isna().sum()}")
print(f" forecastInf: {np.isinf(preds).sum()}")