"""
Daily Energy Throughput Analysis
=================================
Visualizes daily battery charging and discharging patterns to show
capacity utilization and arbitrage activity levels.

This shows:
- Daily MWh charged (energy input)
- Daily MWh discharged (energy output)
- Net energy flow
- Utilization patterns over time

Usage:
    python daily_energy_throughput.py --input eval_hourly_risk0.50.csv --output_dir ./throughput_analysis
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')


def load_and_prepare_data(csv_path):
    """Load evaluation data and prepare for throughput analysis."""
    print(f"📂 Loading data from: {csv_path}")

    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['date'] = pd.to_datetime(df['timestamp'].dt.date)

    # Check for energy columns
    has_energy_cols = 'charged_mwh' in df.columns and 'discharged_mwh' in df.columns

    if not has_energy_cols:
        print("⚠️  Warning: 'charged_mwh' and 'discharged_mwh' columns not found.")
        print("   Attempting to calculate from action and SOC data...")

        # Estimate energy from SOC changes if energy columns missing
        if 'soc' in df.columns and 'action' in df.columns:
            df = df.sort_values('timestamp')
            df['soc_change'] = df['soc'].diff()

            # Approximate: assuming 150 MWh capacity (adjust if needed)
            capacity_mwh = 150.0
            df['charged_mwh'] = np.where(
                df['action'] == -1,
                (df['soc_change'].abs() / 100) * capacity_mwh,
                0
            )
            df['discharged_mwh'] = np.where(
                df['action'] == 1,
                (df['soc_change'].abs() / 100) * capacity_mwh,
                0
            )
            print("   ✅ Energy columns estimated from SOC changes")
        else:
            raise ValueError(
                "Cannot calculate energy throughput without 'charged_mwh'/'discharged_mwh' or 'soc'/'action' columns")

    print(f"✅ Data loaded: {len(df)} hourly records")
    print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    return df


def plot_daily_throughput(df, output_dir, capacity_mwh=150.0):
    """
    Create comprehensive daily energy throughput visualization.
    """
    print("\n⚡ Creating Daily Energy Throughput Analysis...")

    # Aggregate to daily level
    daily = df.groupby('date').agg({
        'charged_mwh': 'sum',
        'discharged_mwh': 'sum',
        'profit': 'sum'
    }).reset_index()

    # Calculate additional metrics
    daily['net_energy'] = daily['discharged_mwh'] - daily['charged_mwh']
    daily['total_throughput'] = daily['charged_mwh'] + daily['discharged_mwh']
    daily['daily_utilization'] = (daily['total_throughput'] / (2 * capacity_mwh)) * 100

    # Statistics
    total_charged = daily['charged_mwh'].sum()
    total_discharged = daily['discharged_mwh'].sum()
    avg_daily_charged = daily['charged_mwh'].mean()
    avg_daily_discharged = daily['discharged_mwh'].mean()
    max_daily_charged = daily['charged_mwh'].max()
    max_daily_discharged = daily['discharged_mwh'].max()
    days_with_activity = ((daily['charged_mwh'] > 0) | (daily['discharged_mwh'] > 0)).sum()
    total_days = len(daily)
    activity_rate = (days_with_activity / total_days) * 100

    # Calculate cycles
    total_cycles = total_discharged / capacity_mwh

    # Create figure
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(4, 2, hspace=0.35, wspace=0.3)

    # Plot 1: Daily charged and discharged (dual bar chart)
    ax1 = fig.add_subplot(gs[0:2, :])

    x = np.arange(len(daily))
    width = 0.4

    bars1 = ax1.bar(x - width / 2, daily['charged_mwh'], width,
                    label='Energy Charged', color='green', alpha=0.7)
    bars2 = ax1.bar(x + width / 2, daily['discharged_mwh'], width,
                    label='Energy Discharged', color='red', alpha=0.7)

    # Add trend lines
    if len(daily) > 7:
        charged_ma = daily['charged_mwh'].rolling(window=7, center=True).mean()
        discharged_ma = daily['discharged_mwh'].rolling(window=7, center=True).mean()
        ax1.plot(x, charged_ma, color='darkgreen', linewidth=2, label='7-Day MA Charged')
        ax1.plot(x, discharged_ma, color='darkred', linewidth=2, label='7-Day MA Discharged')

    ax1.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Energy (MWh)', fontsize=12, fontweight='bold')
    ax1.set_title('Daily Energy Throughput - Charging vs Discharging Activity',
                  fontsize=14, fontweight='bold', pad=20)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')

    # Set x-axis labels (show every 30 days)
    tick_positions = np.arange(0, len(daily), 30)
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels([daily['date'].iloc[i].strftime('%Y-%m-%d')
                         if i < len(daily) else '' for i in tick_positions],
                        rotation=45, ha='right')

    # Plot 2: Daily utilization percentage
    ax2 = fig.add_subplot(gs[2, 0])
    ax2.bar(x, daily['daily_utilization'], color='purple', alpha=0.7)
    ax2.axhline(y=10, color='orange', linestyle='--', linewidth=1.5,
                label='10% Utilization')
    ax2.set_xlabel('Day of Year', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Daily Utilization (%)', fontsize=10, fontweight='bold')
    ax2.set_title('Daily Battery Capacity Utilization', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_xlim([0, len(daily)])

    # Plot 3: Net energy flow
    ax3 = fig.add_subplot(gs[2, 1])
    colors = ['green' if x >= 0 else 'red' for x in daily['net_energy']]
    ax3.bar(daily['date'], daily['net_energy'], color=colors, alpha=0.6, width=0.8)
    ax3.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
    ax3.set_xlabel('Date', fontsize=10, fontweight='bold')
    ax3.set_ylabel('Net Energy (MWh)', fontsize=10, fontweight='bold')
    ax3.set_title('Daily Net Energy Flow (Discharged - Charged)', fontsize=11, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)

    # Plot 4: Cumulative energy
    ax4 = fig.add_subplot(gs[3, 0])
    ax4.plot(daily['date'], daily['charged_mwh'].cumsum(),
             color='green', linewidth=2, label='Cumulative Charged')
    ax4.plot(daily['date'], daily['discharged_mwh'].cumsum(),
             color='red', linewidth=2, label='Cumulative Discharged')
    ax4.set_xlabel('Date', fontsize=10, fontweight='bold')
    ax4.set_ylabel('Cumulative Energy (MWh)', fontsize=10, fontweight='bold')
    ax4.set_title('Cumulative Energy Throughput Over Time', fontsize=11, fontweight='bold')
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(axis='x', rotation=45)

    # Plot 5: Statistics box
    ax5 = fig.add_subplot(gs[3, 1])
    ax5.axis('off')

    stats_text = f"""
    ⚡ ENERGY THROUGHPUT STATISTICS
    {'=' * 45}

    TOTAL ENERGY FLOW
    Total Charged:          {total_charged:>12,.1f} MWh
    Total Discharged:       {total_discharged:>12,.1f} MWh
    Net Energy:             {total_discharged - total_charged:>12,.1f} MWh

    DAILY AVERAGES
    Avg Daily Charged:      {avg_daily_charged:>12,.2f} MWh
    Avg Daily Discharged:   {avg_daily_discharged:>12,.2f} MWh

    PEAK ACTIVITY
    Max Daily Charged:      {max_daily_charged:>12,.2f} MWh
    Max Daily Discharged:   {max_daily_discharged:>12,.2f} MWh

    UTILIZATION
    Total Cycles:           {total_cycles:>15,.2f}
    Avg Cycles/Day:         {total_cycles / total_days:>15,.3f}
    Days with Activity:     {days_with_activity:>12} / {total_days}
    Activity Rate:          {activity_rate:>14,.1f}%

    Battery Capacity:       {capacity_mwh:>15,.0f} MWh
    {'=' * 45}
    """

    ax5.text(0.1, 0.5, stats_text, transform=ax5.transAxes,
             fontsize=9, verticalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

    fig.suptitle('Battery Energy Throughput Analysis',
                 fontsize=16, fontweight='bold', y=0.995)

    # Save figure
    output_path = output_dir / 'daily_energy_throughput.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    # Save daily data
    daily_csv_path = output_dir / 'daily_energy_data.csv'
    daily.to_csv(daily_csv_path, index=False)
    print(f"   ✅ Saved: {daily_csv_path}")

    plt.close()

    return daily


def plot_throughput_patterns(df, daily, output_dir):
    """Create additional pattern analysis plots."""
    print("\n📊 Creating Throughput Pattern Analysis...")

    # Add time features
    daily['month'] = daily['date'].dt.month
    daily['day_of_week'] = daily['date'].dt.dayofweek

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Energy Throughput Pattern Analysis', fontsize=16, fontweight='bold')

    # Monthly throughput
    ax1 = axes[0, 0]
    monthly = daily.groupby('month').agg({
        'charged_mwh': 'sum',
        'discharged_mwh': 'sum'
    })

    x = monthly.index
    width = 0.35
    ax1.bar(x - width / 2, monthly['charged_mwh'], width, label='Charged', color='green', alpha=0.7)
    ax1.bar(x + width / 2, monthly['discharged_mwh'], width, label='Discharged', color='red', alpha=0.7)
    ax1.set_xlabel('Month', fontweight='bold')
    ax1.set_ylabel('Total Energy (MWh)', fontweight='bold')
    ax1.set_title('Monthly Energy Throughput', fontweight='bold')
    ax1.set_xticks(range(1, 13))
    ax1.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                         'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # Day of week pattern
    ax2 = axes[0, 1]
    dow = daily.groupby('day_of_week').agg({
        'charged_mwh': 'mean',
        'discharged_mwh': 'mean'
    })

    x = dow.index
    width = 0.35
    ax2.bar(x - width / 2, dow['charged_mwh'], width, label='Charged', color='green', alpha=0.7)
    ax2.bar(x + width / 2, dow['discharged_mwh'], width, label='Discharged', color='red', alpha=0.7)
    ax2.set_xlabel('Day of Week', fontweight='bold')
    ax2.set_ylabel('Average Energy (MWh)', fontweight='bold')
    ax2.set_title('Average Energy by Day of Week', fontweight='bold')
    ax2.set_xticks(range(7))
    ax2.set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # Throughput distribution
    ax3 = axes[1, 0]
    ax3.hist(daily['charged_mwh'], bins=30, alpha=0.6, label='Charged', color='green', edgecolor='black')
    ax3.hist(daily['discharged_mwh'], bins=30, alpha=0.6, label='Discharged', color='red', edgecolor='black')
    ax3.set_xlabel('Energy (MWh)', fontweight='bold')
    ax3.set_ylabel('Frequency (Days)', fontweight='bold')
    ax3.set_title('Daily Energy Distribution', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    # Scatter: charged vs discharged
    ax4 = axes[1, 1]
    ax4.scatter(daily['charged_mwh'], daily['discharged_mwh'],
                alpha=0.5, color='steelblue', s=30)

    # Add diagonal line (perfect balance)
    max_val = max(daily['charged_mwh'].max(), daily['discharged_mwh'].max())
    ax4.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Balance')

    ax4.set_xlabel('Charged (MWh)', fontweight='bold')
    ax4.set_ylabel('Discharged (MWh)', fontweight='bold')
    ax4.set_title('Daily Charged vs Discharged', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save
    output_path = output_dir / 'throughput_patterns.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Daily Energy Throughput Analysis for Battery Trading'
    )

    parser.add_argument('--input', '-i', required=True,
                        help='Path to eval_hourly CSV file')
    parser.add_argument('--output_dir', '-o', default='./throughput_analysis',
                        help='Output directory for visualizations')
    parser.add_argument('--capacity_mwh', type=float, default=150.0,
                        help='Battery capacity in MWh (default: 150)')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("⚡ DAILY ENERGY THROUGHPUT ANALYSIS")
    print("=" * 70)
    print(f"\nBattery Capacity: {args.capacity_mwh} MWh")

    # Load and analyze
    df = load_and_prepare_data(args.input)
    daily = plot_daily_throughput(df, output_dir, args.capacity_mwh)
    plot_throughput_patterns(df, daily, output_dir)

    print("\n" + "=" * 70)
    print("✅ THROUGHPUT ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Results saved to: {output_dir.absolute()}")
    print("\nGenerated files:")
    print("   1. daily_energy_throughput.png - Main throughput visualization")
    print("   2. throughput_patterns.png - Pattern analysis")
    print("   3. daily_energy_data.csv - Daily energy metrics")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()