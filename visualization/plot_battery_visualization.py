#!/usr/bin/env python3
"""
Battery Operation Analysis - Price vs Battery Action vs Demand
Visualizes the relationship between electricity price, battery discharge/charge/idle status, and demand
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse

# Set plotting style
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_and_prepare_data(eval_csv, frame_csv, price_col='price_NZ$/MWh'):
    """
    Load evaluation results and training frame data
    """
    print(f"📂 Loading data...")

    # Load hourly evaluation results (battery actions)
    df_eval = pd.read_csv(eval_csv)
    df_eval['timestamp'] = pd.to_datetime(df_eval['timestamp'])
    print(f"   ✅ Evaluation data: {len(df_eval)} hours")

    # Load training frame (price data)
    df_frame = pd.read_csv(frame_csv)
    df_frame['timestamp'] = pd.to_datetime(df_frame['timestamp'])
    print(f"   ✅ Training frame: {len(df_frame)} hours")

    # Merge data
    df = df_eval.merge(df_frame[['timestamp', price_col]], on='timestamp', how='left')

    # Calculate demand proxy if we have generation data in frame
    if 'gen_hydro_MW' in df_frame.columns or 'total_demand_MW' in df_frame.columns:
        demand_col = 'total_demand_MW' if 'total_demand_MW' in df_frame.columns else None
        if demand_col:
            df = df.merge(df_frame[['timestamp', demand_col]], on='timestamp', how='left')

    # Create action labels
    df['action_label'] = df['action'].map({-1: 'Discharge', 0: 'Idle', 1: 'Charge'})

    print(f"   ✅ Combined data: {len(df)} hours")
    print(f"\nAction distribution:")
    print(df['action_label'].value_counts().sort_index())

    return df, price_col


def create_comprehensive_chart(df, price_col, output_path, sample_days=7):
    """
    Create a comprehensive multi-panel chart showing price, battery actions, and demand
    """
    print(f"\n📊 Creating comprehensive chart...")

    # Take a representative sample (first N days for clarity)
    df_sample = df.head(sample_days * 24).copy()

    # Create figure with 4 subplots
    fig, axes = plt.subplots(4, 1, figsize=(18, 12))
    fig.suptitle(f'Battery Operation Analysis: Price vs Battery Action vs Demand\n'
                 f'Sample Period: {df_sample["timestamp"].min().strftime("%Y-%m-%d")} to '
                 f'{df_sample["timestamp"].max().strftime("%Y-%m-%d")}',
                 fontsize=16, fontweight='bold', y=0.995)

    # Color scheme
    colors = {
        'Discharge': '#FF6B6B',  # Red
        'Charge': '#4ECDC4',  # Teal/Cyan
        'Idle': '#95A5A6'  # Gray
    }

    # ============================================================================
    # Panel 1: Electricity Price
    # ============================================================================
    ax1 = axes[0]
    ax1.plot(df_sample['timestamp'], df_sample[price_col],
             color='#2C3E50', linewidth=2, label='Price')
    ax1.fill_between(df_sample['timestamp'], df_sample[price_col],
                     alpha=0.3, color='#3498DB')

    ax1.set_ylabel('Price (NZ$/MWh)', fontsize=12, fontweight='bold')
    ax1.set_title('Electricity Price', fontsize=13, fontweight='bold', pad=10)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='upper right')

    # Add price statistics
    price_mean = df_sample[price_col].mean()
    price_max = df_sample[price_col].max()
    price_min = df_sample[price_col].min()
    ax1.axhline(y=price_mean, color='red', linestyle='--', alpha=0.5, label=f'Mean: ${price_mean:.2f}')

    # ============================================================================
    # Panel 2: Battery Actions (Categorical)
    # ============================================================================
    ax2 = axes[1]

    # Create action bars
    action_numeric = df_sample['action'].values
    for i, action_name in enumerate(['Discharge', 'Idle', 'Charge']):
        action_val = i - 1  # -1, 0, 1
        mask = action_numeric == action_val
        if mask.any():
            ax2.bar(df_sample.loc[mask, 'timestamp'],
                    np.ones(mask.sum()),
                    width=0.04,
                    color=colors[action_name],
                    label=action_name,
                    alpha=0.8)

    ax2.set_ylabel('Battery Action', fontsize=12, fontweight='bold')
    ax2.set_title('Battery Discharge/Charge/Idle Status', fontsize=13, fontweight='bold', pad=10)
    ax2.set_yticks([])
    ax2.legend(loc='upper right', ncol=3)
    ax2.grid(True, alpha=0.3, linestyle='--', axis='x')

    # ============================================================================
    # Panel 3: Battery Power (MWh)
    # ============================================================================
    ax3 = axes[2]

    # Discharge (negative) and Charge (positive)
    discharge_mask = df_sample['action'] == -1
    charge_mask = df_sample['action'] == 1

    ax3.bar(df_sample.loc[discharge_mask, 'timestamp'],
            -df_sample.loc[discharge_mask, 'discharged_mwh'],
            width=0.04,
            color=colors['Discharge'],
            label='Discharging',
            alpha=0.8)

    ax3.bar(df_sample.loc[charge_mask, 'timestamp'],
            df_sample.loc[charge_mask, 'charged_mwh'],
            width=0.04,
            color=colors['Charge'],
            label='Charging',
            alpha=0.8)

    ax3.axhline(y=0, color='black', linewidth=1, linestyle='-')
    ax3.set_ylabel('Power (MWh)', fontsize=12, fontweight='bold')
    ax3.set_title('Battery Discharging/Charging Power', fontsize=13, fontweight='bold', pad=10)
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3, linestyle='--')

    # ============================================================================
    # Panel 4: State of Discharge (SOC)
    # ============================================================================
    ax4 = axes[3]
    ax4.plot(df_sample['timestamp'], df_sample['soc'] * 100,
             color='#9B59B6', linewidth=2, label='SOC')
    ax4.fill_between(df_sample['timestamp'], df_sample['soc'] * 100,
                     alpha=0.3, color='#9B59B6')

    ax4.set_ylabel('SOC (%)', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Time', fontsize=12, fontweight='bold')
    ax4.set_title('Battery State of Discharge', fontsize=13, fontweight='bold', pad=10)
    ax4.set_ylim([0, 100])
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.legend(loc='upper right')

    # Format x-axis for all panels
    for ax in axes:
        ax.tick_params(axis='x', rotation=45)
        ax.margins(x=0.01)

    plt.tight_layout()

    # Save figure
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   ✅ Chart saved: {output_path}")

    return fig


def create_price_vs_action_scatter(df, price_col, output_path):
    """
    Create scatter plot showing relationship between price and battery action
    """
    print(f"\n📊 Creating price vs action scatter plot...")

    fig, ax = plt.subplots(figsize=(12, 8))

    colors = {
        'Discharge': '#FF6B6B',
        'Charge': '#4ECDC4',
        'Idle': '#95A5A6'
    }

    for action_name in ['Discharge', 'Idle', 'Charge']:
        mask = df['action_label'] == action_name
        if mask.any():
            ax.scatter(df.loc[mask, price_col],
                       df.loc[mask, 'soc'] * 100,
                       c=colors[action_name],
                       label=action_name,
                       alpha=0.6,
                       s=50,
                       edgecolors='black',
                       linewidth=0.5)

    ax.set_xlabel('Price (NZ$/MWh)', fontsize=13, fontweight='bold')
    ax.set_ylabel('State of Discharge (%)', fontsize=13, fontweight='bold')
    ax.set_title('Battery Action Decision: Price vs SOC',
                 fontsize=15, fontweight='bold', pad=15)
    ax.legend(title='Battery Action', fontsize=11, title_fontsize=12)
    ax.grid(True, alpha=0.3, linestyle='--')

    # Add statistics text
    stats_text = f"Data Summary:\n"
    stats_text += f"Total Hours: {len(df)}\n"
    stats_text += f"Avg Price: ${df[price_col].mean():.2f}/MWh\n"
    stats_text += f"Discharge: {(df['action'] == -1).sum()} hrs\n"
    stats_text += f"Charge: {(df['action'] == 1).sum()} hrs\n"
    stats_text += f"Idle: {(df['action'] == 0).sum()} hrs"

    ax.text(0.02, 0.98, stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   ✅ Scatter plot saved: {output_path}")

    return fig


def create_hourly_pattern_chart(df, price_col, output_path):
    """
    Create chart showing hourly patterns of price and battery actions
    """
    print(f"\n📊 Creating hourly pattern chart...")

    df['hour'] = df['timestamp'].dt.hour

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle('Hourly Patterns: Price and Battery Operations',
                 fontsize=16, fontweight='bold')

    # ============================================================================
    # Panel 1: Average price by hour
    # ============================================================================
    ax1 = axes[0]
    hourly_price = df.groupby('hour')[price_col].mean()

    ax1.bar(hourly_price.index, hourly_price.values,
            color='#3498DB', alpha=0.7, edgecolor='black', linewidth=1)
    ax1.set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Average Price (NZ$/MWh)', fontsize=12, fontweight='bold')
    ax1.set_title('Average Hourly Price Pattern', fontsize=13, fontweight='bold', pad=10)
    ax1.set_xticks(range(24))
    ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

    # ============================================================================
    # Panel 2: Battery action distribution by hour
    # ============================================================================
    ax2 = axes[1]

    # Count actions by hour
    hourly_actions = df.groupby(['hour', 'action_label']).size().unstack(fill_value=0)

    colors_list = ['#FF6B6B', '#95A5A6', '#4ECDC4']  # Discharge, Idle, Charge
    hourly_actions.plot(kind='bar', stacked=True, ax=ax2,
                        color=colors_list, alpha=0.8, width=0.8)

    ax2.set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Number of Hours', fontsize=12, fontweight='bold')
    ax2.set_title('Battery Action Distribution by Hour', fontsize=13, fontweight='bold', pad=10)
    ax2.set_xticklabels(range(24), rotation=0)
    ax2.legend(title='Action', fontsize=10, title_fontsize=11)
    ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   ✅ Hourly pattern chart saved: {output_path}")

    return fig


def create_profit_analysis_chart(df, price_col, output_path):
    """
    Create chart analyzing profit relationship with price and actions
    """
    print(f"\n📊 Creating profit analysis chart...")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Profit Analysis: Price, Actions, and Returns',
                 fontsize=16, fontweight='bold')

    # ============================================================================
    # Panel 1: Cumulative Profit
    # ============================================================================
    ax1 = axes[0, 0]
    df['cumulative_profit'] = df['profit'].cumsum()
    ax1.plot(df['timestamp'], df['cumulative_profit'],
             color='#27AE60', linewidth=2)
    ax1.fill_between(df['timestamp'], df['cumulative_profit'],
                     alpha=0.3, color='#27AE60')
    ax1.set_ylabel('Cumulative Profit (NZ$)', fontsize=11, fontweight='bold')
    ax1.set_title('Cumulative Profit Over Time', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.tick_params(axis='x', rotation=45)

    # ============================================================================
    # Panel 2: Profit by Action Type
    # ============================================================================
    ax2 = axes[0, 1]
    profit_by_action = df.groupby('action_label')['profit'].sum()
    colors_list = ['#FF6B6B', '#4ECDC4', '#95A5A6']
    bars = ax2.bar(profit_by_action.index, profit_by_action.values,
                   color=colors_list, alpha=0.8, edgecolor='black', linewidth=1)
    ax2.set_ylabel('Total Profit (NZ$)', fontsize=11, fontweight='bold')
    ax2.set_title('Total Profit by Action Type', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height,
                 f'${height:,.0f}',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    # ============================================================================
    # Panel 3: Price vs Profit Scatter
    # ============================================================================
    ax3 = axes[1, 0]
    colors_map = {'Discharge': '#FF6B6B', 'Charge': '#4ECDC4', 'Idle': '#95A5A6'}

    for action_name in ['Discharge', 'Charge', 'Idle']:
        mask = df['action_label'] == action_name
        if mask.any():
            ax3.scatter(df.loc[mask, price_col], df.loc[mask, 'profit'],
                        c=colors_map[action_name], label=action_name,
                        alpha=0.5, s=30)

    ax3.set_xlabel('Price (NZ$/MWh)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Profit (NZ$)', fontsize=11, fontweight='bold')
    ax3.set_title('Price vs Profit by Action', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)

    # ============================================================================
    # Panel 4: Daily Profit
    # ============================================================================
    ax4 = axes[1, 1]
    df['date'] = df['timestamp'].dt.date
    daily_profit = df.groupby('date')['profit'].sum()

    ax4.bar(range(len(daily_profit)), daily_profit.values,
            color='#3498DB', alpha=0.7, edgecolor='black', linewidth=1)
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax4.set_xlabel('Day', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Daily Profit (NZ$)', fontsize=11, fontweight='bold')
    ax4.set_title('Daily Profit Distribution', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, linestyle='--', axis='y')

    # Add statistics
    avg_daily = daily_profit.mean()
    ax4.axhline(y=avg_daily, color='red', linestyle='--',
                linewidth=2, label=f'Avg: ${avg_daily:.2f}')
    ax4.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   ✅ Profit analysis chart saved: {output_path}")

    return fig


def main():
    parser = argparse.ArgumentParser(description='Visualize battery operation vs price and demand')
    parser.add_argument('--eval_csv', required=True,
                        help='Path to eval_hourly_*.csv file')
    parser.add_argument('--frame_csv', required=True,
                        help='Path to training_frame.csv file')
    parser.add_argument('--output_dir', required=True,
                        help='Output directory for charts')
    parser.add_argument('--price_col', default='price_NZ$/MWh',
                        help='Name of price column')
    parser.add_argument('--sample_days', type=int, default=7,
                        help='Number of days to show in time series chart')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Battery Operation Analysis")
    print("=" * 70)

    # Load data
    df, price_col = load_and_prepare_data(args.eval_csv, args.frame_csv, args.price_col)

    # Create visualizations
    print("\n" + "=" * 70)
    print("Creating Visualizations")
    print("=" * 70)

    # 1. Comprehensive time series chart
    create_comprehensive_chart(df, price_col,
                               output_dir / 'battery_operation_comprehensive.png',
                               sample_days=args.sample_days)

    # 2. Price vs Action scatter plot
    create_price_vs_action_scatter(df, price_col,
                                   output_dir / 'price_vs_action_scatter.png')

    # 3. Hourly pattern analysis
    create_hourly_pattern_chart(df, price_col,
                                output_dir / 'hourly_pattern_analysis.png')

    # 4. Profit analysis
    create_profit_analysis_chart(df, price_col,
                                 output_dir / 'profit_analysis.png')

    # Summary statistics
    print("\n" + "=" * 70)
    print("Summary Statistics")
    print("=" * 70)

    print(f"\n📊 Price Statistics:")
    print(f"   Average: ${df[price_col].mean():.2f}/MWh")
    print(f"   Min: ${df[price_col].min():.2f}/MWh")
    print(f"   Max: ${df[price_col].max():.2f}/MWh")
    print(f"   Std Dev: ${df[price_col].std():.2f}/MWh")

    print(f"\n⚡ Battery Operations:")
    action_counts = df['action_label'].value_counts()
    total_hours = len(df)
    for action in ['Discharge', 'Charge', 'Idle']:
        count = action_counts.get(action, 0)
        pct = (count / total_hours) * 100
        print(f"   {action}: {count} hours ({pct:.1f}%)")

    print(f"\n💰 Profit Statistics:")
    print(f"   Total Profit: ${df['profit'].sum():,.2f}")
    print(f"   Average Hourly: ${df['profit'].mean():.2f}")
    print(f"   Average Daily: ${df.groupby(df['timestamp'].dt.date)['profit'].sum().mean():.2f}")

    print(f"\n🔋 Battery Statistics:")
    print(f"   Average SOC: {df['soc'].mean() * 100:.1f}%")
    print(f"   Total Charged: {df['discharged_mwh'].sum():.1f} MWh")
    print(f"   Total Discharged: {df['charged_mwh'].sum():.1f} MWh")

    print("\n" + "=" * 70)
    print("✅ All charts created successfully!")
    print(f"📁 Output directory: {output_dir.absolute()}")
    print("=" * 70)


if __name__ == "__main__":
    main()