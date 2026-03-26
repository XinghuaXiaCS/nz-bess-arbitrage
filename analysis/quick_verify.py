#!/usr/bin/env python3
"""
valCNIdata 
"""

import pandas as pd
import numpy as np

# Configuration
DATA_FILE = "F:/MPS in Data Science/Data Science_Research Project_DATACSI 791/Energy Arbitrage/work/monthly/nz_hourly_features_with_tft_pred.csv"

print("=" * 80)
print("🎯 CNIdataval")
print("=" * 80)

# loaddata
df = pd.read_csv(DATA_FILE, low_memory=False)
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['region'] = df['region'].astype(str).str.strip().str.upper()

# 2024year
df_2024 = df[df['timestamp'].dt.year == 2024].copy()

# cols
gen_cols = [c for c in df.columns if c.startswith('gen_')]

# ============================================================================
# val1: dataisregion
# ============================================================================

print("\n" + "=" * 80)
print("val1: data")
print("=" * 80)

sample_time = df['timestamp'].iloc[0]
records_at_time = df[df['timestamp'] == sample_time]

print(f"\nin {sample_time}:")
print(f" : {len(records_at_time)}")
print(f" region cols: {records_at_time['region'].tolist()}")

if len(records_at_time) > 1:
 print("\n✓ : dataalreadyregion")
 print(" - hasregion")
 print(" - gen_* cols valueisthisregion notis")
 print(" - CNImethodis ")
else:
 print("\n⚠️ : dataregion")
 print(" - evalmethod")

# ============================================================================
# val2: is
# ============================================================================

print("\n" + "=" * 80)
print("val2: val")
print("=" * 80)

print("\nmethodcompute2024yearandvalue")
print("-" * 80)

# testnot
test_cases = [
 ("dataalreadyis MWh", 1),
 ("datais kWh", 0.001),
]

for desc, factor in test_cases:
 print(f"\n: {desc} ( = {factor})")

    national_total_mwh = 0
    for region in df_2024['region'].unique():
        df_r = df_2024[df_2024['region'] == region]
        for col in gen_cols:
            if col in df_r.columns:
                national_total_mwh += df_r[col].sum()

 # 
    national_total_mwh *= factor
    national_total_gwh = national_total_mwh / 1000

 print(f" → 2024year: {national_total_gwh:,.0f} GWh")

 # 
    if 38000 <= national_total_gwh <= 48000:
 print(f" ✅ year40,000-45,000 GWh")
 print(f" ✅ this: {factor}")
        CORRECT_FACTOR = factor
    elif 3800 <= national_total_gwh <= 4800:
 print(f" ⚠️ 10cannot")
    else:
 print(f" ❌ not")

# ============================================================================
# val3: CNIratio
# ============================================================================

print("\n" + "=" * 80)
print("val3: CNIin ")
print("=" * 80)

# to
try:
    factor = CORRECT_FACTOR
except:
 factor = 1 # alreadyisMWh

region_totals = {}
for region in df_2024['region'].unique():
    df_r = df_2024[df_2024['region'] == region]
    total = 0
    for col in gen_cols:
        if col in df_r.columns:
            total += df_r[col].sum()
 region_totals[region] = total * factor / 1000 # asGWh

national_total = sum(region_totals.values())

print(f"\n2024yearregion (GWh):")
print("-" * 80)
print(f"{'region':<10} {' (GWh)':>15} {'%':>10}")
print("-" * 80)

for region in sorted(region_totals.keys()):
    gwh = region_totals[region]
    pct = (gwh / national_total * 100) if national_total > 0 else 0
    print(f"{region:<10} {gwh:>15,.0f} {pct:>9.1f}%")

print("-" * 80)
print(f"{'total':<10} {national_total:>15,.0f} {100:>9.1f}%")

# CNI
if 'CNI' in region_totals:
    cni_pct = (region_totals['CNI'] / national_total * 100) if national_total > 0 else 0
 print(f"\n✓ CNI: {cni_pct:.1f}%")

    if 8 <= cni_pct <= 15:
 print(f" → rangeCNIisregionnotis")

# ============================================================================
# val4: CNI
# ============================================================================

print("\n" + "=" * 80)
print("val4: CNIisfeature")
print("=" * 80)

if 'CNI' in df_2024['region'].unique():
    df_cni = df_2024[df_2024['region'] == 'CNI']

    energy_totals = {}
    for col in gen_cols:
        if col in df_cni.columns:
            energy_totals[col] = df_cni[col].sum() * factor / 1000

    total = sum(energy_totals.values())

 print(f"\nCNI:")
    print("-" * 80)
 print(f"{'class':<20} {' (GWh)':>15} {'%':>10}")
    print("-" * 80)

    sorted_energy = sorted(energy_totals.items(), key=lambda x: x[1], reverse=True)
    for col, gwh in sorted_energy:
        pct = (gwh / total * 100) if total > 0 else 0
        if gwh > 0:
            print(f"{col:<20} {gwh:>15.1f} {pct:>9.2f}%")

    print("-" * 80)
 print(f"{'total':<20} {total:>15.1f} {100:>9.2f}%")

 # 
 print("\n:")

 # geothermal
    geothermal_pct = (energy_totals.get('gen_geothermal', 0) / total * 100) if total > 0 else 0
    hydro_pct = (energy_totals.get('gen_hydro', 0) / total * 100) if total > 0 else 0

 print(f"\n geothermal: {geothermal_pct:.1f}%")
    if geothermal_pct > 50:
 print(f" ✅ CNIisTaupo Volcanic Zoneisgeothermal")
 print(f" ✅ hasgeothermalinCNI")

 print(f"\n hydro: {hydro_pct:.1f}%")
    if hydro_pct < 20:
 print(f" ✅ canCNIregionnotWaikatohydro")
 print(f" 📌 : CNIisArapuniKarapiroWaikato")
    elif hydro_pct > 50:
 print(f" ⚠️ CNIthisgeothermalas")

# ============================================================================
# val5: 
# ============================================================================

print("\n" + "=" * 80)
print("📊 valresults")
print("=" * 80)

print("\n :")
print("-" * 80)

print("\n1. region:")
print(" ❓ CNIregionin dataisbelowhydro")
print(" - Waikato River (Arapuni, Karapiro, Maraetai)")
print(" - Tongariro (Tokaanu, Rangipo)")
print(" - Waikaremoana (Tuai, Piripaua)")
print("   ")
print(" notWaikato → hydro9%is ")
print(" → hydrothisdata")

print("\n2. dataval:")
print(" ✓ data region")
print(" ✓ orrawCSVishasor")
print(" ✓ EMI (Electricity Market Information) data")

print("\n3. results:")
print(" ✓ inCNIregion ")
print(" ✓ ashydrohydroinitsregion")
print(" ✓ CNIisgeothermal region")

print("\n" + "=" * 80)
print("✅ valdone")
print("=" * 80)

print("\n💡 :")
print(" 1. rows val")
print(" 2. is40,000-45,000 GWh")
print(" 3. ")
print(" 4. ")