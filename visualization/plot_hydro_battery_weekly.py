#!/usr/bin/env python3
"""
weekhydrobattery rowsas
week168hours
MWh
battery/discharge
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

# 
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# configparams
# ============================================================================

# filepath
BASE_DIR = Path(r"F:\MPS in Data Science\Data Science_Research Project_DATACSI 791\Energy Arbitrage")
WORK_DIR = BASE_DIR / "work" / "monthly"
OUT_DIR = BASE_DIR / "out"

# datafile
ENERGY_DATA_FILE = WORK_DIR / "nz_hourly_features_CNI_complete_*.csv" # hydrodata
BATTERY_DATA_FILE = OUT_DIR / "dsac_cni_locfactor_quantiles" / "eval_hourly_risk0.50.csv" # batterydata
OUTPUT_FILE = OUT_DIR / "hydro_battery_weekly_comparison.png"

# week 2024year week
# 2024year1week1month1start
WEEK_START_DATE = "2024-01-01" # canas

print("=" * 70)
print("hydrobattery")
print("=" * 70)
print(f" week: {WEEK_START_DATE}")

# ============================================================================
# Step 1: readhydrodata
# ============================================================================

print("\n📊 Step 1: readhydrodata...")

import glob

# hydrodatafile
pattern = str(WORK_DIR / "nz_hourly_features_CNI_complete_*.csv")
matching_files = glob.glob(pattern)

if not matching_files:
 print(f"❌ errortodatafile")
 print(f"path: {pattern}")
    exit(1)

energy_file = sorted(matching_files)[-1]
print(f"✅ todatafile: {Path(energy_file).name}")

# readdata
energy_df = pd.read_csv(energy_file, low_memory=False)
print(f" data rows: {len(energy_df):,}")

# Convert timestamps
energy_df['timestamp'] = pd.to_datetime(energy_df['timestamp'])

# CNIregionhasregion cols
if 'region' in energy_df.columns:
    energy_df = energy_df[energy_df['region'] == 'CNI'].copy()
 print(f" CNI: {len(energy_df):,} rows")

# ishashydro cols
if 'gen_hydro_MW' not in energy_df.columns:
 print(f"❌ errordatahas gen_hydro_MW cols")
 print(f"can cols: {list(energy_df.columns)}")
    exit(1)

# ============================================================================
# Step 2: readbatterydischargedata
# ============================================================================

print("\n⚡ Step 2: readbatterydischargedata...")

try:
    battery_df = pd.read_csv(BATTERY_DATA_FILE)
 print(f"✅ readbatterydataok: {len(battery_df):,} rows")

    # Convert timestamps
    battery_df['timestamp'] = pd.to_datetime(battery_df['timestamp'])

 # cols
    required_cols = ['timestamp', 'charged_mwh', 'discharged_mwh']
    missing = [c for c in required_cols if c not in battery_df.columns]
    if missing:
 print(f"❌ error cols: {missing}")
 print(f"can cols: {list(battery_df.columns)}")
        exit(1)

 print(f" chargedata: {(battery_df['charged_mwh'] > 0).sum()} ")
 print(f" dischargedata: {(battery_df['discharged_mwh'] > 0).sum()} ")

except FileNotFoundError:
 print(f"❌ errortobatterydatafile")
 print(f"path: {BATTERY_DATA_FILE}")
    exit(1)

# ============================================================================
# Step 3: week data
# ============================================================================

print(f"\n📅 Step 3: weekdatafrom {WEEK_START_DATE} start...")

# computeweek range
week_start = pd.to_datetime(WEEK_START_DATE)
week_end = week_start + timedelta(days=7)

print(f" Time range: {week_start} {week_end}")

# hydrodata
hydro_week = energy_df[
    (energy_df['timestamp'] >= week_start) &
    (energy_df['timestamp'] < week_end)
    ].copy()

# batterydata
battery_week = battery_df[
    (battery_df['timestamp'] >= week_start) &
    (battery_df['timestamp'] < week_end)
    ].copy()

print(f" hydrodata: {len(hydro_week)} hours")
print(f" batterydata: {len(battery_week)} hours")

if len(hydro_week) == 0:
 print(f"❌ error hashydrodata")
 print(f"canTime range: {energy_df['timestamp'].min()} {energy_df['timestamp'].max()}")
    exit(1)

if len(battery_week) == 0:
 print(f"❌ error hasbatterydata")
 print(f"canTime range: {battery_df['timestamp'].min()} {battery_df['timestamp'].max()}")
    exit(1)

# mergedata
df_week = hydro_week[['timestamp', 'gen_hydro_MW']].merge(
    battery_week[['timestamp', 'charged_mwh', 'discharged_mwh']],
    on='timestamp',
    how='outer'
).sort_values('timestamp').reset_index(drop=True)

# missingvalue
df_week['gen_hydro_MW'] = df_week['gen_hydro_MW'].fillna(0)
df_week['charged_mwh'] = df_week['charged_mwh'].fillna(0)
df_week['discharged_mwh'] = df_week['discharged_mwh'].fillna(0)

print(f" mergedata: {len(df_week)} hours")

# ============================================================================
# Step 4: 
# ============================================================================

print(f"\n🔄 Step 4: ...")

# hydrodatafrom kW as MWh
# gen_hydro_MW is kW1hours = kW × 1h = kWh
# as MWh: kWh / 1000 = MWh
df_week['hydro_mwh'] = df_week['gen_hydro_MW'] / 1000

print(f" hydro: kW → MWh")
print(f" hydroavg: {df_week['hydro_mwh'].mean():.2f} MWh/h")
print(f" hydro: {df_week['hydro_mwh'].max():.2f} MWh/h")

# batterydataalreadyis MWhnot
print(f" batterychargeavg: {df_week['charged_mwh'].mean():.2f} MWh")
print(f" batterydischargeavg: {df_week['discharged_mwh'].mean():.2f} MWh")

# hoursindex0-167
df_week['hour_of_week'] = range(len(df_week))

# ============================================================================
# Step 5: datastats
# ============================================================================

print(f"\n📈 Step 5: datastats...")

hydro_total = df_week['hydro_mwh'].sum()
battery_charge_total = df_week['charged_mwh'].sum()
battery_discharge_total = df_week['discharged_mwh'].sum()

print(f"\nweekstats:")
print(f" hydro: {hydro_total:>10,.1f} MWh")
print(f" batterycharge: {battery_charge_total:>10,.1f} MWh")
print(f" batterydischarge: {battery_discharge_total:>10,.1f} MWh")
print(f" batteryNet discharge: {battery_discharge_total - battery_charge_total:>10,.1f} MWh")

# ============================================================================
# Step 6: 
# ============================================================================

print(f"\n🎨 Step 6: ...")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

hours = df_week['hour_of_week'].values

# ============================================================================
# 1: hydro
# ============================================================================

ax1.plot(hours, df_week['hydro_mwh'],
         color='#0066CC', linewidth=2, label='Hydro Generation')
ax1.fill_between(hours, 0, df_week['hydro_mwh'],
                 color='#0066CC', alpha=0.3)

ax1.set_ylabel('Hydro Generation (MWh)', fontsize=13, fontweight='bold')
ax1.set_title(f'Weekly Hydro Generation and Battery Net Power Behavior\n'
              f'{week_start.strftime("%Y-%m-%d")} to {week_end.strftime("%Y-%m-%d")}',
              fontsize=15, fontweight='bold', pad=20)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.legend(loc='upper right', fontsize=11)

# Add statistics text
stats_text1 = f'Total: {hydro_total:,.1f} MWh\nAvg: {df_week["hydro_mwh"].mean():,.1f} MWh/h'
ax1.text(0.02, 0.95, stats_text1, transform=ax1.transAxes,
         fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# ============================================================================
# 2: batterydischarge - 
# ============================================================================

# computedischargeaschargeas
df_week['net_power'] = df_week['discharged_mwh'] - df_week['charged_mwh']

# 
ax2.plot(hours, df_week['net_power'],
         color='black', linewidth=2, alpha=0.8, label='Net Power')

# valueregiondischarge
ax2.fill_between(hours, 0, df_week['net_power'],
                 where=(df_week['net_power'] >= 0),
                 color='#00CC66', alpha=0.6, label='Discharge',
                 interpolate=True)

# valueregioncharge
ax2.fill_between(hours, 0, df_week['net_power'],
                 where=(df_week['net_power'] < 0),
                 color='#FF6600', alpha=0.6, label='Charge',
                 interpolate=True)

ax2.set_xlabel('Hour of Week', fontsize=13, fontweight='bold')
ax2.set_ylabel('Battery Net Power (MWh)', fontsize=13, fontweight='bold')
ax2.axhline(y=0, color='black', linewidth=1.5, linestyle='-', alpha=0.5)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.legend(loc='upper right', fontsize=11)

# Add statistics text
stats_text2 = (f'Discharge: {battery_discharge_total:,.1f} MWh\n'
               f'Charge: {battery_charge_total:,.1f} MWh\n'
               f'Net: {battery_discharge_total - battery_charge_total:,.1f} MWh')
ax2.text(0.02, 0.95, stats_text2, transform=ax2.transAxes,
         fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# ============================================================================
# X
# ============================================================================

# 0, 24, 48, 72, 96, 120, 144
day_ticks = list(range(0, 168, 24))
day_labels = []
for i, tick in enumerate(day_ticks):
    date = week_start + timedelta(days=i)
    day_labels.append(f'{date.strftime("%a\n%m/%d")}')

ax2.set_xticks(day_ticks)
ax2.set_xticklabels(day_labels, fontsize=10)
ax2.set_xlim(-1, len(hours))

# ============================================================================
# Step 7: save
# ============================================================================

plt.tight_layout()

# Output directoryin
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches='tight', facecolor='white')
print(f"\n✅ alreadysave: {OUTPUT_FILE}")

# ============================================================================
# Step 8: 
# ============================================================================

plt.show()

print("\n" + "=" * 70)
print("✅ done")
print("=" * 70)
print(f"\n:")
print(f" ✓ hydroregion")
print(f" ✓ battery=discharge=charge")
print(f" ✓ week168hours")
print(f" ✓ MWh")
print(f" ✓ statsin")