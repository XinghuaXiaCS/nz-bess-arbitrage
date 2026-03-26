"""
Battery Trading System Performance Analysis
============================================
Comprehensive visualization toolkit for analyzing NZ electricity market
battery trading system performance metrics.

This script provides three key analyses:
1. Daily Profit Time-Series Analysis
2. SOC (State of Charge) Trajectory Analysis
3. Action Frequency/Intensity Analysis

Usage:
    python battery_performance_analysis.py --input eval_hourly_risk0.50.csv --output_dir ./analysis_results
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# Set style for professional-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def load_and_prepare_data(csv_path):
    """
    Load evaluation data and prepare for analysis.

    Args:
        csv_path: Path to the eval_hourly CSV file

    Returns:
        DataFrame with parsed timestamps and computed fields
    """
    print(f"📂 Loading data from: {csv_path}")

    df = pd.read_csv(csv_path)

    # Parse timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Ensure we have required columns
    required_cols = ['timestamp', 'profit', 'soc', 'action']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Create date column if not exists
    if 'day' in df.columns:
        df['date'] = pd.to_datetime(df['day'])
    else:
        df['date'] = df['timestamp'].dt.date
        df['date'] = pd.to_datetime(df['date'])

    # Extract time features
    df['hour'] = df['timestamp'].dt.hour
    df['dayofweek'] = df['timestamp'].dt.dayofweek
    df['week'] = df['timestamp'].dt.isocalendar().week
    df['month'] = df['timestamp'].dt.month
    df['month_name'] = df['timestamp'].dt.strftime('%B')

    # Categorize actions
    df['action_label'] = df['action'].map({
        -1: 'Charge',
        0: 'Idle',
        1: 'Discharge'
    })

    print(f"✅ Data loaded: {len(df)} hourly records")
    print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"   Total days: {df['date'].nunique()}")

    return df


def plot_daily_profit_analysis(df, output_dir):
    """
    Visualization 1: Daily Profit Time-Series Analysis

    Creates a comprehensive daily profit visualization showing:
    - Daily profit trend over the year
    - 7-day moving average for smoothing
    - Cumulative profit progression
    - Statistical summary box
    """
    print("\n📊 Creating Daily Profit Analysis...")

    # Aggregate to daily level
    daily_df = df.groupby('date').agg({
        'profit': 'sum',
        'timestamp': 'count'
    }).reset_index()
    daily_df.columns = ['date', 'daily_profit', 'n_hours']

    # Calculate moving averages
    daily_df['ma_7d'] = daily_df['daily_profit'].rolling(window=7, center=True).mean()
    daily_df['ma_30d'] = daily_df['daily_profit'].rolling(window=30, center=True).mean()
    daily_df['cumulative_profit'] = daily_df['daily_profit'].cumsum()

    # Calculate statistics
    mean_profit = daily_df['daily_profit'].mean()
    std_profit = daily_df['daily_profit'].std()
    total_profit = daily_df['daily_profit'].sum()
    max_profit = daily_df['daily_profit'].max()
    min_profit = daily_df['daily_profit'].min()
    positive_days = (daily_df['daily_profit'] > 0).sum()
    total_days = len(daily_df)
    win_rate = positive_days / total_days * 100

    # Calculate Sharpe ratio (annualized)
    sharpe_ratio = (mean_profit / std_profit) * np.sqrt(365) if std_profit > 0 else 0

    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

    # Main plot: Daily profit with moving average
    ax1 = fig.add_subplot(gs[0:2, :])

    # Plot daily profits as bars
    colors = ['green' if x > 0 else 'red' for x in daily_df['daily_profit']]
    ax1.bar(daily_df['date'], daily_df['daily_profit'],
            color=colors, alpha=0.6, width=0.8, label='Daily Profit')

    # Plot moving averages
    ax1.plot(daily_df['date'], daily_df['ma_7d'],
             color='blue', linewidth=2, label='7-Day MA')
    ax1.plot(daily_df['date'], daily_df['ma_30d'],
             color='purple', linewidth=2, label='30-Day MA')

    # Add zero line
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=0.5, alpha=0.5)

    # Add mean line
    ax1.axhline(y=mean_profit, color='orange', linestyle='--',
                linewidth=1.5, label=f'Mean: ${mean_profit:,.0f}')

    ax1.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Daily Profit (NZ$)', fontsize=12, fontweight='bold')
    ax1.set_title('Daily Profit Time-Series Analysis\nBattery Trading Performance Over 2024',
                  fontsize=14, fontweight='bold', pad=20)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)

    # Format y-axis with thousand separators
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    # Subplot 2: Cumulative profit
    ax2 = fig.add_subplot(gs[2, 0])
    ax2.plot(daily_df['date'], daily_df['cumulative_profit'],
             color='darkgreen', linewidth=2)
    ax2.fill_between(daily_df['date'], 0, daily_df['cumulative_profit'],
                     alpha=0.3, color='green')
    ax2.set_xlabel('Date', fontsize=10)
    ax2.set_ylabel('Cumulative Profit (NZ$)', fontsize=10)
    ax2.set_title('Cumulative Profit Over Time', fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    # Subplot 3: Statistical summary box
    ax3 = fig.add_subplot(gs[2, 1])
    ax3.axis('off')

    stats_text = f"""
    📈 DAILY PROFIT STATISTICS
    {'=' * 40}

    Total Profit:        ${total_profit:>12,.2f}
    Mean Daily:          ${mean_profit:>12,.2f}
    Std Deviation:       ${std_profit:>12,.2f}

    Best Day:            ${max_profit:>12,.2f}
    Worst Day:           ${min_profit:>12,.2f}

    Profitable Days:     {positive_days:>12} / {total_days}
    Win Rate:            {win_rate:>11.1f}%

    Sharpe Ratio:        {sharpe_ratio:>15.3f}
    {'=' * 40}
    """

    ax3.text(0.1, 0.5, stats_text, transform=ax3.transAxes,
             fontsize=10, verticalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    # Save figure
    output_path = output_dir / 'daily_profit_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    # Also save the daily data
    daily_csv_path = output_dir / 'daily_profit_data.csv'
    daily_df.to_csv(daily_csv_path, index=False)
    print(f"   ✅ Saved: {daily_csv_path}")

    plt.close()

    return daily_df


def plot_soc_trajectory(df, output_dir):
    """
    Visualization 2: SOC (State of Charge) Trajectory Analysis

    Creates detailed SOC visualization showing:
    - Full year SOC trajectory
    - Sample week detailed view
    - SOC distribution
    - Cycling patterns
    """
    print("\n🔋 Creating SOC Trajectory Analysis...")

    # Calculate SOC statistics
    mean_soc = df['soc'].mean()
    std_soc = df['soc'].std()
    min_soc = df['soc'].min()
    max_soc = df['soc'].max()

    # Calculate depth of discharge (DoD) events
    soc_range = df['soc'].max() - df['soc'].min()

    # Find cycling events (local minima and maxima)
    soc_diff = df['soc'].diff()
    charge_to_discharge = ((soc_diff.shift(1) > 0) & (soc_diff < 0)).sum()
    discharge_to_charge = ((soc_diff.shift(1) < 0) & (soc_diff > 0)).sum()
    cycle_count = min(charge_to_discharge, discharge_to_charge)

    # Create figure
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(4, 2, hspace=0.35, wspace=0.3)

    # Plot 1: Full year SOC trajectory
    ax1 = fig.add_subplot(gs[0:2, :])
    ax1.plot(df['timestamp'], df['soc'], linewidth=0.8, color='steelblue', alpha=0.7)
    ax1.fill_between(df['timestamp'], 0, df['soc'], alpha=0.2, color='steelblue')

    # Add mean line
    ax1.axhline(y=mean_soc, color='red', linestyle='--',
                linewidth=1.5, label=f'Mean SOC: {mean_soc:.1f}%')

    ax1.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax1.set_ylabel('State of Charge (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Battery State of Charge (SOC) Trajectory - Full Year 2024',
                  fontsize=14, fontweight='bold', pad=20)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 100])
    ax1.tick_params(axis='x', rotation=45)

    # Plot 2: Sample week detailed view (pick a week with activity)
    # Find a week with good variation
    df['week_num'] = df['timestamp'].dt.isocalendar().week
    weekly_variance = df.groupby('week_num')['soc'].var()
    most_active_week = weekly_variance.idxmax()

    week_data = df[df['week_num'] == most_active_week].copy()

    ax2 = fig.add_subplot(gs[2, :])
    ax2.plot(week_data['timestamp'], week_data['soc'],
             linewidth=2, color='darkblue', marker='o', markersize=3)
    ax2.fill_between(week_data['timestamp'], 0, week_data['soc'],
                     alpha=0.3, color='lightblue')

    # Highlight charging and discharging periods
    charging = week_data[week_data['action'] == -1]
    discharging = week_data[week_data['action'] == 1]

    ax2.scatter(charging['timestamp'], charging['soc'],
                color='green', s=50, marker='^', label='Charging', zorder=5)
    ax2.scatter(discharging['timestamp'], discharging['soc'],
                color='red', s=50, marker='v', label='Discharging', zorder=5)

    ax2.set_xlabel('Date/Time', fontsize=11, fontweight='bold')
    ax2.set_ylabel('State of Charge (%)', fontsize=11, fontweight='bold')
    ax2.set_title(f'Detailed SOC View - Week {most_active_week} (Most Active Week)',
                  fontsize=12, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 100])
    ax2.tick_params(axis='x', rotation=45)

    # Plot 3: SOC distribution histogram
    ax3 = fig.add_subplot(gs[3, 0])
    ax3.hist(df['soc'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax3.axvline(x=mean_soc, color='red', linestyle='--',
                linewidth=2, label=f'Mean: {mean_soc:.1f}%')
    ax3.axvline(x=50, color='orange', linestyle='--',
                linewidth=1.5, label='Target: 50%')
    ax3.set_xlabel('State of Charge (%)', fontsize=10)
    ax3.set_ylabel('Frequency (Hours)', fontsize=10)
    ax3.set_title('SOC Distribution', fontsize=11, fontweight='bold')
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y')

    # Plot 4: Statistics box
    ax4 = fig.add_subplot(gs[3, 1])
    ax4.axis('off')

    stats_text = f"""
    🔋 SOC STATISTICS
    {'=' * 35}

    Mean SOC:           {mean_soc:>10.2f}%
    Std Deviation:      {std_soc:>10.2f}%

    Minimum SOC:        {min_soc:>10.2f}%
    Maximum SOC:        {max_soc:>10.2f}%
    Operating Range:    {soc_range:>10.2f}%

    Estimated Cycles:   {cycle_count:>10}
    Avg Cycles/Day:     {cycle_count / 365:>10.2f}

    Time at SOC>80%:    {(df['soc'] > 80).sum() / len(df) * 100:>9.1f}%
    Time at SOC<20%:    {(df['soc'] < 20).sum() / len(df) * 100:>9.1f}%
    {'=' * 35}
    """

    ax4.text(0.1, 0.5, stats_text, transform=ax4.transAxes,
             fontsize=9.5, verticalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    # Save figure
    output_path = output_dir / 'soc_trajectory_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def plot_action_frequency_analysis(df, output_dir):
    """
    Visualization 3: Action Frequency/Intensity Analysis

    Creates comprehensive action analysis showing:
    - Action distribution over time
    - Hourly action patterns
    - Daily action intensity heatmap
    - Action statistics
    """
    print("\n⚡ Creating Action Frequency Analysis...")

    # Calculate action statistics
    action_counts = df['action_label'].value_counts()
    total_hours = len(df)

    charge_pct = action_counts.get('Charge', 0) / total_hours * 100
    discharge_pct = action_counts.get('Discharge', 0) / total_hours * 100
    idle_pct = action_counts.get('Idle', 0) / total_hours * 100

    # Create figure
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(4, 2, hspace=0.35, wspace=0.3)

    # Plot 1: Action time series - stacked area chart
    ax1 = fig.add_subplot(gs[0:2, :])

    # Resample to daily for clearer visualization
    daily_actions = df.groupby(['date', 'action_label']).size().unstack(fill_value=0)

    # Ensure all action types exist
    for action in ['Charge', 'Idle', 'Discharge']:
        if action not in daily_actions.columns:
            daily_actions[action] = 0

    ax1.fill_between(daily_actions.index, 0, daily_actions['Charge'],
                     label='Charging', color='green', alpha=0.6)
    ax1.fill_between(daily_actions.index, daily_actions['Charge'],
                     daily_actions['Charge'] + daily_actions['Idle'],
                     label='Idle', color='gray', alpha=0.6)
    ax1.fill_between(daily_actions.index,
                     daily_actions['Charge'] + daily_actions['Idle'],
                     daily_actions['Charge'] + daily_actions['Idle'] + daily_actions['Discharge'],
                     label='Discharging', color='red', alpha=0.6)

    ax1.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Hours per Day', fontsize=12, fontweight='bold')
    ax1.set_title('Daily Action Distribution - Battery Operation Patterns',
                  fontsize=14, fontweight='bold', pad=20)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim([0, 24])
    ax1.tick_params(axis='x', rotation=45)

    # Plot 2: Hourly action pattern (averaged over all days)
    ax2 = fig.add_subplot(gs[2, 0])

    hourly_actions = df.groupby(['hour', 'action_label']).size().unstack(fill_value=0)
    hourly_actions = hourly_actions / df.groupby('hour').size().values[:, None] * 100

    # Ensure all action types exist
    for action in ['Charge', 'Idle', 'Discharge']:
        if action not in hourly_actions.columns:
            hourly_actions[action] = 0

    x = hourly_actions.index
    width = 0.8

    ax2.bar(x, hourly_actions['Charge'], width, label='Charging',
            color='green', alpha=0.7)
    ax2.bar(x, hourly_actions['Idle'], width,
            bottom=hourly_actions['Charge'],
            label='Idle', color='gray', alpha=0.7)
    ax2.bar(x, hourly_actions['Discharge'], width,
            bottom=hourly_actions['Charge'] + hourly_actions['Idle'],
            label='Discharging', color='red', alpha=0.7)

    ax2.set_xlabel('Hour of Day', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Action Frequency (%)', fontsize=10, fontweight='bold')
    ax2.set_title('Average Hourly Action Pattern', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_ylim([0, 100])

    # Plot 3: Action pie chart
    ax3 = fig.add_subplot(gs[2, 1])

    colors_pie = {'Charge': 'green', 'Idle': 'gray', 'Discharge': 'red'}
    colors = [colors_pie.get(label, 'blue') for label in action_counts.index]

    wedges, texts, autotexts = ax3.pie(action_counts.values,
                                       labels=action_counts.index,
                                       autopct='%1.1f%%',
                                       colors=colors,
                                       startangle=90)

    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(10)

    ax3.set_title('Overall Action Distribution', fontsize=11, fontweight='bold')

    # Plot 4: Heatmap of actions by hour and day of week
    ax4 = fig.add_subplot(gs[3, 0])

    # Create pivot table for heatmap - use action as numeric
    heatmap_data = df.groupby(['dayofweek', 'hour'])['action'].apply(
        lambda x: (x == 1).sum() - (x == -1).sum()  # Net discharge intensity
    ).unstack(fill_value=0)

    im = ax4.imshow(heatmap_data, cmap='RdYlGn_r', aspect='auto', vmin=-5, vmax=5)

    ax4.set_xlabel('Hour of Day', fontsize=10, fontweight='bold')
    ax4.set_ylabel('Day of Week', fontsize=10, fontweight='bold')
    ax4.set_title('Action Intensity Heatmap\n(Red=Net Discharge, Green=Net Charge)',
                  fontsize=11, fontweight='bold')
    ax4.set_xticks(range(0, 24, 2))
    ax4.set_xticklabels(range(0, 24, 2))
    ax4.set_yticks(range(7))
    ax4.set_yticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax4)
    cbar.set_label('Net Action Count', rotation=270, labelpad=15)

    # Plot 5: Statistics box
    ax5 = fig.add_subplot(gs[3, 1])
    ax5.axis('off')

    # Calculate additional statistics
    avg_charge_per_event = df[df['action'] == -1].groupby('date').size().mean() if (df['action'] == -1).any() else 0
    avg_discharge_per_event = df[df['action'] == 1].groupby('date').size().mean() if (df['action'] == 1).any() else 0

    stats_text = f"""
    ⚡ ACTION STATISTICS
    {'=' * 35}

    Total Hours:        {total_hours:>10}

    Charging Hours:     {action_counts.get('Charge', 0):>10}
    Charging %:         {charge_pct:>9.1f}%
    Avg Charge/Day:     {avg_charge_per_event:>9.1f}h

    Discharging Hours:  {action_counts.get('Discharge', 0):>10}
    Discharging %:      {discharge_pct:>9.1f}%
    Avg Discharge/Day:  {avg_discharge_per_event:>9.1f}h

    Idle Hours:         {action_counts.get('Idle', 0):>10}
    Idle %:             {idle_pct:>9.1f}%

    Activity Rate:      {(100 - idle_pct):>9.1f}%
    {'=' * 35}
    """

    ax5.text(0.1, 0.5, stats_text, transform=ax5.transAxes,
             fontsize=9.5, verticalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))

    # Save figure
    output_path = output_dir / 'action_frequency_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    # Save detailed action data
    action_summary = df.groupby(['date', 'action_label']).size().unstack(fill_value=0)
    action_csv_path = output_dir / 'daily_action_summary.csv'
    action_summary.to_csv(action_csv_path)
    print(f"   ✅ Saved: {action_csv_path}")

    plt.close()


def generate_combined_summary(df, daily_df, output_dir):
    """
    Generate a comprehensive summary report combining all analyses.
    """
    print("\n📋 Generating Combined Summary Report...")

    # Create a single comprehensive figure
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # Plot 1: Daily profit trend
    ax1 = fig.add_subplot(gs[0, :])
    colors = ['green' if x > 0 else 'red' for x in daily_df['daily_profit']]
    ax1.bar(daily_df['date'], daily_df['daily_profit'],
            color=colors, alpha=0.6, width=0.8)
    ax1.plot(daily_df['date'], daily_df['ma_7d'],
             color='blue', linewidth=2, label='7-Day MA')
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
    ax1.set_ylabel('Daily Profit (NZ$)', fontsize=10, fontweight='bold')
    ax1.set_title('Daily Profit Trend', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    # Plot 2: SOC trajectory sample
    ax2 = fig.add_subplot(gs[1, 0])
    # Sample first 30 days for clarity
    sample_df = df[df['date'] <= df['date'].min() + timedelta(days=30)]
    ax2.plot(sample_df['timestamp'], sample_df['soc'],
             linewidth=1, color='steelblue')
    ax2.fill_between(sample_df['timestamp'], 0, sample_df['soc'],
                     alpha=0.3, color='steelblue')
    ax2.set_ylabel('SOC (%)', fontsize=10, fontweight='bold')
    ax2.set_title('SOC Trajectory (First 30 Days)', fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 100])
    ax2.tick_params(axis='x', rotation=45)

    # Plot 3: Action distribution
    ax3 = fig.add_subplot(gs[1, 1])
    action_counts = df['action_label'].value_counts()
    colors_pie = {'Charge': 'green', 'Idle': 'gray', 'Discharge': 'red'}
    colors = [colors_pie.get(label, 'blue') for label in action_counts.index]
    ax3.pie(action_counts.values, labels=action_counts.index,
            autopct='%1.1f%%', colors=colors, startangle=90)
    ax3.set_title('Action Distribution', fontsize=11, fontweight='bold')

    # Plot 4: Key metrics summary
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.axis('off')

    total_profit = daily_df['daily_profit'].sum()
    mean_profit = daily_df['daily_profit'].mean()
    mean_soc = df['soc'].mean()
    active_pct = (1 - action_counts.get('Idle', 0) / len(df)) * 100

    summary_text = f"""
    📊 PERFORMANCE SUMMARY
    {'=' * 30}

    💰 Financial
    Total Profit:  ${total_profit:>9,.0f}
    Avg Daily:     ${mean_profit:>9,.0f}

    🔋 Battery
    Avg SOC:       {mean_soc:>9.1f}%
    Activity:      {active_pct:>9.1f}%

    ⚡ Operations
    Charging:      {action_counts.get('Charge', 0):>9}h
    Discharging:   {action_counts.get('Discharge', 0):>9}h
    Idle:          {action_counts.get('Idle', 0):>9}h
    {'=' * 30}
    """

    ax4.text(0.1, 0.5, summary_text, transform=ax4.transAxes,
             fontsize=11, verticalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))

    fig.suptitle('Battery Trading System - Performance Dashboard',
                 fontsize=16, fontweight='bold', y=0.98)

    # Save
    output_path = output_dir / 'performance_dashboard.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Battery Trading System Performance Analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--input', '-i', required=True,
                        help='Path to eval_hourly CSV file')
    parser.add_argument('--output_dir', '-o', default='./analysis_results',
                        help='Output directory for visualizations (default: ./analysis_results)')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("🔋 BATTERY TRADING SYSTEM PERFORMANCE ANALYSIS")
    print("=" * 70)

    # Load data
    df = load_and_prepare_data(args.input)

    # Generate all visualizations
    daily_df = plot_daily_profit_analysis(df, output_dir)
    plot_soc_trajectory(df, output_dir)
    plot_action_frequency_analysis(df, output_dir)
    generate_combined_summary(df, daily_df, output_dir)

    print("\n" + "=" * 70)
    print("✅ ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\n📁 All results saved to: {output_dir.absolute()}")
    print("\nGenerated files:")
    print("   1. daily_profit_analysis.png - Daily profit time-series")
    print("   2. soc_trajectory_analysis.png - SOC trajectory analysis")
    print("   3. action_frequency_analysis.png - Action frequency analysis")
    print("   4. performance_dashboard.png - Combined summary dashboard")
    print("   5. daily_profit_data.csv - Daily profit metrics")
    print("   6. daily_action_summary.csv - Daily action statistics")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()