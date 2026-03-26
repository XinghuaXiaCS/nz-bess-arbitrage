#!/usr/bin/env python3
"""
2024 CNI Region Monthly Energy Supply Mix Chart (With Values in Boxes)
Shows numerical values inside each energy segment
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import warnings
from pathlib import Path
import glob

warnings.filterwarnings('ignore')

# Set font
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# Configuration Parameters
# ============================================================================

print("=" * 70)
print("CNI Region Energy Supply Mix Analysis (With Values)")
print("Only Hydro + Wind + Battery")
print("=" * 70)

# Base paths
BASE_DIR = Path(r"F:\MPS in Data Science\Data Science_Research Project_DATACSI 791\Energy Arbitrage")
WORK_DIR = BASE_DIR / "work" / "monthly"
OUT_DIR = BASE_DIR / "out"

print(f"\nSearching for data files...")
print(f"  Search directory: {WORK_DIR}")

# Auto-search for CNI complete data files
pattern = str(WORK_DIR / "nz_hourly_features_CNI_complete_*.csv")
matching_files = glob.glob(pattern)

if not matching_files:
    print(f"\nError: No matching files found")
    print(f"   Search pattern: nz_hourly_features_CNI_complete_*.csv")
    print(f"\nAvailable CSV files in directory:")
    csv_files = list(WORK_DIR.glob("*.csv"))
    if csv_files:
        for f in csv_files:
            size_mb = f.stat().st_size / (1024 * 1024)
            print(f"   - {f.name} ({size_mb:.2f} MB)")
    else:
        print(f"   (No CSV files in directory)")
    exit(1)

ENERGY_DATA_FILE = sorted(matching_files)[-1]
print(f"Found data file: {Path(ENERGY_DATA_FILE).name}")

# Other file paths
BATTERY_DATA_FILE = str(OUT_DIR / "dsac_cni_locfactor_quantiles" / "monthly_power_risk0.50.csv")
OUTPUT_FILE = str(OUT_DIR / "energy_mix_CNI_2024_with_values.png")

print(f"  Data file: {Path(ENERGY_DATA_FILE).name}")
print(f"  Output file: {Path(OUTPUT_FILE).name}")

# Data configuration
TARGET_YEAR = 2024
TARGET_REGION = "CNI"

# Energy columns
ENERGY_COLUMNS = {
    'gen_hydro_MW': 'Hydro',
    'gen_wind_MW': 'Wind',
}

# Color scheme
COLORS = {
    'gen_hydro_MW': '#0066CC',  # Deep Blue
    'gen_wind_MW': '#00CC66',  # Bright Green
    'battery': '#FFD700'  # Gold (Bright Yellow)
}

# ============================================================================
# Step 1: Read and Process Energy Data
# ============================================================================

print("\nStep 1: Reading CNI complete energy data...")

try:
    # Read energy data
    energy_df = pd.read_csv(ENERGY_DATA_FILE, low_memory=False)
    print(f"Successfully read energy data: {len(energy_df):,} rows")

    # Display basic info
    print(f"\nData file information:")
    print(f"  Number of columns: {len(energy_df.columns)}")

    # Convert timestamp
    energy_df['timestamp'] = pd.to_datetime(energy_df['timestamp'])

    # Check region column
    if 'region' in energy_df.columns:
        unique_regions = energy_df['region'].unique()
        print(f"  Detected regions: {unique_regions}")
        energy_df = energy_df[energy_df['region'] == TARGET_REGION].copy()
        print(f"  Remaining after filtering: {len(energy_df):,} rows")
    else:
        print(f"  No region column in data, assuming all data is CNI")

    # Display time range
    print(f"  Data time range: {energy_df['timestamp'].min()} to {energy_df['timestamp'].max()}")

    # Filter 2024 data
    energy_df = energy_df[
        (energy_df['timestamp'].dt.year == TARGET_YEAR)
    ].copy()
    print(f"Filtered {TARGET_YEAR} data: {len(energy_df):,} rows")

    if len(energy_df) == 0:
        raise ValueError(f"No data found for year {TARGET_YEAR}!")

    # Add month column
    energy_df['month'] = energy_df['timestamp'].dt.month

    # Check if required energy columns exist
    print(f"\n✅ Checking required columns (ACTUAL UNIT: kW)...")
    available_energy_cols = []
    missing_cols = []

    for col in ENERGY_COLUMNS.keys():
        if col in energy_df.columns:
            available_energy_cols.append(col)
            non_zero = (energy_df[col] > 0).sum()
            mean_kw = energy_df[col].mean()
            mean_mw = mean_kw / 1000
            print(f"  ✓ FOUND: {col:20s}")
            print(f"      Non-zero records: {non_zero:,}")
            print(f"      Mean: {mean_kw:,.2f} kW ({mean_mw:,.2f} MW)")
        else:
            missing_cols.append(col)
            print(f"  ✗ MISSING: {col}")

    if not available_energy_cols:
        print("\n❌ Error: No energy generation columns found!")
        exit(1)

    if missing_cols:
        print(f"\n⚠️  Warning: {len(missing_cols)} columns missing")

    print(f"\n✅ Found {len(available_energy_cols)} energy types")

    # Unit conversion explanation
    print(f"\n" + "=" * 70)
    print(f"⚠️  UNIT CONVERSION NOTICE")
    print(f"=" * 70)
    print(f"  Original data unit:     kW (kilowatts)")
    print(f"  Hourly energy:          kW × 1h = kWh")
    print(f"  Monthly sum:            Σ(kWh)")
    print(f"  Conversion to GWh:      kWh ÷ 1,000,000 = GWh")
    print(f"=" * 70)

    # Data statistics check
    print(f"\nData statistics check (kW):")
    print(f"{'Column':<20} {'Mean (kW)':>15} {'Max (kW)':>15} {'Mean (MW)':>15}")
    print("-" * 70)

    for col in available_energy_cols:
        mean_kw = energy_df[col].mean()
        max_kw = energy_df[col].max()
        mean_mw = mean_kw / 1000
        print(f"{col:<20} {mean_kw:>15,.2f} {max_kw:>15,.2f} {mean_mw:>15,.2f}")

    # Monthly aggregation
    print(f"\nAggregating monthly energy data...")
    monthly_energy = energy_df.groupby('month')[available_energy_cols].sum()

    # Convert from kWh to GWh (÷ 1,000,000)
    monthly_energy = monthly_energy / 1_000_000

    print(f"Monthly energy data aggregation complete (unit: GWh)")

    # Display aggregated data range
    print(f"\nMonthly data range check (GWh):")
    for col in available_energy_cols:
        min_val = monthly_energy[col].min()
        max_val = monthly_energy[col].max()
        total_val = monthly_energy[col].sum()
        print(
            f"  {ENERGY_COLUMNS[col]:15s}: Min={min_val:>8.1f} GWh, Max={max_val:>8.1f} GWh, Annual={total_val:>10.1f} GWh")

    # Data reasonableness check
    print(f"\nData reasonableness validation:")
    total_annual = monthly_energy.sum().sum()
    print(f"  Annual total generation (Hydro + Wind): {total_annual:,.1f} GWh")

except FileNotFoundError:
    print(f"Error: File not found {ENERGY_DATA_FILE}")
    exit(1)
except Exception as e:
    print(f"Error: {e}")
    import traceback

    traceback.print_exc()
    exit(1)

# ============================================================================
# Step 2: Read Battery Data
# ============================================================================

print("\nStep 2: Reading battery data...")

try:
    battery_df = pd.read_csv(BATTERY_DATA_FILE)
    print(f"Successfully read battery data: {len(battery_df)} months")

    # Check battery data
    battery_df = battery_df.copy()
    battery_df.columns = battery_df.columns.str.strip()

    print(f"\nBattery data columns: {list(battery_df.columns)}")

    # Find battery power column
    power_col = None
    for col in battery_df.columns:
        if 'power' in col.lower() or 'discharge' in col.lower():
            power_col = col
            break

    if power_col is None:
        print(f"Warning: No battery power column found")
        battery_df['battery_gwh'] = 0
    else:
        print(f"Using battery column: {power_col}")
        # Battery data is already in GWh
        battery_df['battery_gwh'] = battery_df[power_col] / 1000

    # Check month column
    if 'month' not in battery_df.columns:
        battery_df['month'] = range(1, len(battery_df) + 1)

    battery_df = battery_df[['month', 'battery_gwh']]

    print(f"\nBattery data summary (GWh):")
    print(f"  Annual total: {battery_df['battery_gwh'].sum():.2f} GWh")
    print(f"  Monthly average: {battery_df['battery_gwh'].mean():.2f} GWh")
    print(f"  Min month: {battery_df['battery_gwh'].min():.2f} GWh")
    print(f"  Max month: {battery_df['battery_gwh'].max():.2f} GWh")

except FileNotFoundError:
    print(f"Warning: Battery data file not found: {BATTERY_DATA_FILE}")
    print("Continuing without battery data...")
    battery_df = pd.DataFrame({
        'month': range(1, 13),
        'battery_gwh': [0] * 12
    })
except Exception as e:
    print(f"Error reading battery data: {e}")
    print("Continuing without battery data...")
    battery_df = pd.DataFrame({
        'month': range(1, 13),
        'battery_gwh': [0] * 12
    })

# ============================================================================
# Step 3: Merge Data
# ============================================================================

print("\nStep 3: Merging energy and battery data...")

monthly_data = monthly_energy.reset_index()
monthly_data = monthly_data.merge(battery_df[['month', 'battery_gwh']],
                                  on='month', how='left')
monthly_data['battery_gwh'] = monthly_data['battery_gwh'].fillna(0)

print(f"Merged data complete: {len(monthly_data)} months")

# Print data summary
print("\nMonthly data summary (GWh):")
print("=" * 80)

# Header
print(f"{'Month':<8} ", end='')
for col in available_energy_cols:
    label = ENERGY_COLUMNS[col]
    print(f"{label:>12} ", end='')
print(f"{'Battery':>12} {'Total':>12}")
print("-" * 80)

# Data rows
for _, row in monthly_data.iterrows():
    month = int(row['month'])
    print(f"M{month:<7} ", end='')

    monthly_total = 0
    for col in available_energy_cols:
        val = row[col]
        monthly_total += val
        print(f"{val:>12.1f} ", end='')

    battery_val = row['battery_gwh']
    monthly_total += battery_val
    print(f"{battery_val:>12.2f} {monthly_total:>12.1f}")

print("-" * 80)

# Annual summary
print(f"{'Annual':<8} ", end='')
year_total = 0
for col in available_energy_cols:
    col_total = monthly_data[col].sum()
    year_total += col_total
    print(f"{col_total:>12.1f} ", end='')

battery_total = monthly_data['battery_gwh'].sum()
year_total += battery_total
print(f"{battery_total:>12.2f} {year_total:>12.1f}")
print("=" * 80)

# ============================================================================
# Step 4: Create Chart with Values Inside Boxes
# ============================================================================

print("\nStep 4: Creating chart with values inside boxes...")

fig, ax = plt.subplots(figsize=(16, 9))

months = monthly_data['month'].values
x = np.arange(len(months))
width = 0.65

# Prepare stacked data
bottom = np.zeros(len(months))

# Store segment information for adding labels
segment_data = []

# Draw each energy type
bars = []
labels = []

for col in available_energy_cols:
    data = monthly_data[col].values
    color = COLORS.get(col, '#666666')
    label = ENERGY_COLUMNS.get(col, col)

    bar = ax.bar(x, data, width, bottom=bottom,
                 label=label, color=color, alpha=0.85)
    bars.append(bar)
    labels.append(label)

    # Store segment info for labels
    segment_data.append({
        'name': label,
        'data': data,
        'bottom': bottom.copy(),
        'color': color
    })

    bottom += data

# Draw battery
battery_data = monthly_data['battery_gwh'].values
if battery_data.sum() > 0:
    bar = ax.bar(x, battery_data, width, bottom=bottom,
                 label='Battery Discharge',
                 color=COLORS['battery'], alpha=0.95,
                 edgecolor='none')
    bars.append(bar)
    labels.append('Battery Discharge')

    # Store battery segment info
    segment_data.append({
        'name': 'Battery',
        'data': battery_data,
        'bottom': bottom.copy(),
        'color': COLORS['battery']
    })

    bottom += battery_data

# ============================================================================
# Step 5: Add Value Labels Inside Each Segment
# ============================================================================

print("\nAdding value labels inside segments...")

# Add labels for each segment (except battery - will handle separately)
for seg_info in segment_data[:-1] if battery_data.sum() > 0 else segment_data:
    name = seg_info['name']
    data = seg_info['data']
    seg_bottom = seg_info['bottom']

    for i, value in enumerate(data):
        if value > 0:  # Only show label if value is positive
            # Calculate center position of this segment
            y_center = seg_bottom[i] + value / 2

            # Determine text color based on background
            text_color = 'white' if name in ['Hydro'] else 'black'

            # For non-battery sources, show integer value
            label_text = f'{value:.0f}\nGWh'

            # Add text in the center of the segment
            ax.text(i, y_center, label_text,
                    ha='center', va='center',
                    fontsize=9, fontweight='bold',
                    color=text_color)

# Add battery labels with both GWh value and percentage
if battery_data.sum() > 0:
    battery_pct = (battery_data / bottom * 100)
    for i, (batt, pct, total) in enumerate(zip(battery_data, battery_pct, bottom)):
        if batt > 0:
            battery_bottom = total - batt
            y_center = battery_bottom + batt / 2

            # Create label with both value and percentage
            label_text = f'{batt:.2f} GWh\n({pct:.2f}%)'

            # Add text with white background box for visibility
            ax.text(i, y_center, label_text,
                    ha='center', va='center', fontsize=9,
                    color='black', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

# ============================================================================
# Step 6: Beautify Chart
# ============================================================================

# Title and labels
ax.set_xlabel('Month', fontsize=15, fontweight='bold')
ax.set_ylabel('Energy (GWh)', fontsize=15, fontweight='bold')

title_text = (f'2024 {TARGET_REGION} Central North Island Region Monthly Energy Supply Mix\n'
              f'Hydro + Wind + Battery Storage (with Generation Values)')
ax.set_title(title_text, fontsize=17, fontweight='bold', pad=25)

# X-axis ticks
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
ax.set_xticks(x)
ax.set_xticklabels(month_names, fontsize=11)

# Legend
ax.legend(loc='lower right', fontsize=12, framealpha=0.95,
          title='Energy Type', title_fontsize=13,
          shadow=True, fancybox=True)

# Grid
ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.8)

# Y-axis range
ax.set_ylim(0, bottom.max() * 1.55)

# Add total labels on top of bars
for i, total in enumerate(bottom):
    if total > 0:
        ax.text(i, total + bottom.max() * 0.02, f'{total:.0f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

# ============================================================================
# Step 7: Add Statistics Text Box
# ============================================================================

total_energy = bottom.sum()
total_battery = battery_data.sum()
battery_contribution = (total_battery / total_energy * 100) if total_energy > 0 else 0

# Calculate energy composition
energy_composition = []
for col in available_energy_cols:
    col_total = monthly_data[col].sum()
    pct = (col_total / total_energy * 100) if total_energy > 0 else 0
    if col_total > 0:
        energy_composition.append((ENERGY_COLUMNS[col], pct, col_total))

# Sort by contribution rate
energy_composition.sort(key=lambda x: x[1], reverse=True)

# Build stats string
textstr = (f'{TARGET_REGION} Annual Statistics\n'
           f'━━━━━━━━━━━━━━━━━━━━━━━━\n'
           f'Total Generation:\n'
           f'  {total_energy:,.1f} GWh\n\n'
           f'Generation by Source:\n')
for name, pct, total_val in energy_composition:
    textstr += f'  {name:10s} {total_val:>7.1f} GWh\n'
    textstr += f'             ({pct:>5.1f}%)\n'

if total_battery > 0:
    textstr += f'\nBattery Discharge:\n'
    textstr += f'  {total_battery:>7.2f} GWh\n'
    textstr += f'  ({battery_contribution:>5.3f}%)\n'

# Add text box
props = dict(boxstyle='round', facecolor='wheat', alpha=0.90,
             edgecolor='black', linewidth=2)

# Adjust right margin
fig.subplots_adjust(right=0.82)

# Position text box
pos = ax.get_position()
fig.text(pos.x1 + 0.01, pos.y1, textstr,
         fontsize=10, va='top', ha='left',
         bbox=props, family='monospace')

# ============================================================================
# Step 8: Save and Display
# ============================================================================

plt.tight_layout()

# Ensure output directory exists
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Chart saved to: {OUTPUT_FILE}")

# Print statistical summary
print("\n" + "=" * 70)
print("Final Statistical Summary")
print("=" * 70)
print(f"Region:                     {TARGET_REGION}")
print(f"Year:                       {TARGET_YEAR}")
print(f"Data source:                {Path(ENERGY_DATA_FILE).name}")
print(f"\n⚠️  Note: Original data unit is kW, converted to GWh")
print(f"\nAnnual Total Generation:    {total_energy:>10,.1f} GWh")

print(f"\nGeneration by Source:")
for name, pct, col_total in energy_composition:
    print(f"  {name:15s}:          {col_total:>10.1f} GWh  ({pct:>5.2f}%)")

if total_battery > 0:
    print(f"\nBattery Discharge:")
    print(f"  Annual total:             {total_battery:>10.2f} GWh  ({battery_contribution:>5.3f}%)")
    print(f"  Monthly average:          {total_battery / 12:>10.2f} GWh")

print(f"\nMonthly Average Generation: {total_energy / 12:>10,.1f} GWh")

print("=" * 70)

plt.show()

print("\n" + "=" * 70)
print("Complete!")
print("=" * 70)
print("\nFeatures:")
print("  ✓ Numerical values displayed inside each segment")
print("  ✓ Only Hydro + Wind + Battery")
print("  ✓ Correct unit conversion (kW → GWh)")
print("  ✓ High contrast color scheme")
print("  ✓ Detailed statistics display")