# diagnose_battery_env.py
# batterydata

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. data
print("=" * 70)
print("📊 data")
print("=" * 70)

df = pd.read_csv(
    "F:/MPS in Data Science/Data Science_Research Project_DATACSI 791/Energy Arbitrage/work/monthly/nz_hourly_features_with_tft_pred.csv")

# filterCNI 2024data
df['timestamp'] = pd.to_datetime(df['timestamp'])
df_2024 = df[(df['timestamp'] >= '2024-01-01') &
             (df['timestamp'] < '2025-01-01') &
             (df['region'] == 'CNI')]

price_col = 'price_NZ$/MWh'
prices = df_2024[price_col].dropna()

print(f"\nPrice statistics:")
print(f" data: {len(prices)}")
print(f" value: ${prices.mean():.2f}/MWh")
print(f" median: ${prices.median():.2f}/MWh")
print(f"  Std deviation: ${prices.std():.2f}/MWh")
print(f" value: ${prices.min():.2f}/MWh")
print(f" value: ${prices.max():.2f}/MWh")
print(f" range: ${prices.max() - prices.min():.2f}/MWh")

# 2. arbitrage
print(f"\n💰 arbitrage:")
daily_min = df_2024.groupby(df_2024['timestamp'].dt.date)[price_col].min()
daily_max = df_2024.groupby(df_2024['timestamp'].dt.date)[price_col].max()
daily_spread = daily_max - daily_min

print(f" : ${daily_spread.mean():.2f}/MWh")
print(f" median: ${daily_spread.median():.2f}/MWh")
print(f" : ${daily_spread.max():.2f}/MWh")

# 3. arbitragecompute
capacity = 150.0  # MWh
power = 50.0  # MW
eta = 0.95

# forecastinchargedischarge
perfect_daily_profit = []
for date in daily_spread.index:
    spread = daily_spread[date]
 # charge50MW*1h = 50MWhefficiencyloss
 energy_charged = min(50.0, capacity) # 1hourscharge
 energy_discharged = energy_charged * eta * eta # efficiency

    min_price = daily_min[date]
    max_price = daily_max[date]

 # compute50MWh47.5MWh
    cost = energy_charged / eta * min_price
    revenue = energy_discharged * max_price
    profit = revenue - cost
    perfect_daily_profit.append(profit)

perfect_daily_profit = np.array(perfect_daily_profit)
print(f"\n🎯 strategyforecast:")
print(f"  Avg daily profit: ${perfect_daily_profit.mean():.2f}")
print(f"  Annual profit: ${perfect_daily_profit.sum():.2f}")
print(f" : ${perfect_daily_profit.max():.2f}")
print(f" : ${perfect_daily_profit.min():.2f}")

# 4. ishasarbitrage
if daily_spread.mean() < 10:
 print(f"\n⚠️ warn: (${daily_spread.mean():.2f}/MWh)")
 print(f" batteryefficiencyloss5%>10")

if perfect_daily_profit.mean() < 0:
 print(f"\n❌ : forecast")
 print(f" canpricedatahasornotarbitrage")
else:
 print(f"\n✅ hasarbitragecaninmodeltrain")

# 5. canprice
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.hist(prices, bins=50, edgecolor='black', alpha=0.7)
plt.xlabel('price ($/MWh)')
plt.ylabel('')
plt.title('price')
plt.axvline(prices.mean(), color='red', linestyle='--', label=f'value: ${prices.mean():.2f}')
plt.legend()

plt.subplot(1, 3, 2)
df_2024_sorted = df_2024.sort_values('timestamp')
plt.plot(df_2024_sorted['timestamp'], df_2024_sorted[price_col], linewidth=0.5)
plt.xlabel('')
plt.ylabel('price ($/MWh)')
plt.title('2024yearprice')
plt.xticks(rotation=45)

plt.subplot(1, 3, 3)
plt.bar(range(len(daily_spread)), daily_spread.values)
plt.xlabel('')
plt.ylabel(' ($/MWh)')
plt.title('')
plt.axhline(daily_spread.mean(), color='red', linestyle='--', label=f'value: ${daily_spread.mean():.2f}')
plt.legend()

plt.tight_layout()
plt.savefig('price_diagnosis.png', dpi=150)
print(f"\n📊 alreadysave: price_diagnosis.png")

# 6. price
if (prices < 0).any():
    neg_count = (prices < 0).sum()
 print(f"\n⚠️ Found {neg_count} pricedata")
 print(f" pricerange: ${prices[prices < 0].min():.2f} to ${prices[prices < 0].max():.2f}")