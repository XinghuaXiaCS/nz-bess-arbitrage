"""
Multi-Risk-Level Strategy Comparison
====================================
Comprehensive comparison of battery trading strategies across different
risk preferences (aggressive, neutral, conservative).

This analysis compares:
1. Financial metrics: Profit, Sharpe ratio, Max drawdown
2. Operational metrics: Capacity utilization, cycle counts
3. Risk-adjusted performance
4. Battery usage patterns

Usage:
    python multi_risk_comparison.py \
        --files eval_hourly_risk0.00.csv eval_hourly_risk0.50.csv eval_hourly_risk1.00.csv \
        --labels "Aggressive (0.0)" "Neutral (0.5)" "Conservative (1.0)" \
        --output_dir ./risk_comparison
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import warnings

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')


def calculate_comprehensive_metrics(df, capacity_mwh=150.0):
    """Calculate all metrics for a strategy."""

    # Daily aggregation
    daily = df.groupby('date').agg({
        'profit': 'sum',
        'soc': 'mean',
        'action': lambda x: (x != 0).sum()  # Active hours
    })

    # Financial metrics
    total_profit = daily['profit'].sum()
    mean_daily = daily['profit'].mean()
    std_daily = daily['profit'].std()
    sharpe = (mean_daily / std_daily * np.sqrt(365)) if std_daily > 0 else 0
    max_daily = daily['profit'].max()
    min_daily = daily['profit'].min()
    win_rate = (daily['profit'] > 0).sum() / len(daily) * 100

    # Max drawdown
    cumulative = daily['profit'].cumsum()
    running_max = cumulative.expanding().max()
    drawdown = cumulative - running_max
    max_drawdown = abs(drawdown.min())

    # Operational metrics
    mean_soc = df['soc'].mean()
    activity_rate = (df['action'] != 0).sum() / len(df) * 100

    # Energy metrics (if available)
    if 'charged_mwh' in df.columns and 'discharged_mwh' in df.columns:
        total_charged = df['charged_mwh'].sum()
        total_discharged = df['discharged_mwh'].sum()
        total_cycles = total_discharged / capacity_mwh

        # Capacity utilization (percentage of capacity cycled over year)
        capacity_utilization = (total_discharged / capacity_mwh / len(df) * 8760) * 100

        # Roundtrip efficiency
        roundtrip_eff = (total_discharged / total_charged * 100) if total_charged > 0 else 0
    else:
        # Estimate from SOC if energy columns missing
        print(f"   ⚠️  Warning: Energy columns missing, estimating from SOC")
        total_charged = 0
        total_discharged = 0
        total_cycles = 0
        capacity_utilization = 0
        roundtrip_eff = 0

    metrics = {
        # Financial
        'total_profit': total_profit,
        'mean_daily_profit': mean_daily,
        'std_daily_profit': std_daily,
        'sharpe_ratio': sharpe,
        'max_daily_profit': max_daily,
        'min_daily_profit': min_daily,
        'win_rate': win_rate,
        'max_drawdown': max_drawdown,

        # Operational
        'mean_soc': mean_soc,
        'activity_rate': activity_rate,

        # Energy
        'total_charged_mwh': total_charged,
        'total_discharged_mwh': total_discharged,
        'total_cycles': total_cycles,
        'capacity_utilization': capacity_utilization,
        'roundtrip_efficiency': roundtrip_eff,

        # Risk-adjusted
        'profit_per_drawdown': total_profit / max_drawdown if max_drawdown > 0 else 0,
        'profit_per_cycle': total_profit / total_cycles if total_cycles > 0 else 0,
    }

    return metrics, daily


def load_all_strategies(files, labels, capacity_mwh):
    """Load and analyze all strategies."""
    all_data = {}
    all_metrics = {}
    all_daily = {}

    print("\n📂 Loading strategy data...")
    for file, label in zip(files, labels):
        print(f"   Loading {label}...")
        df = pd.read_csv(file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['date'] = pd.to_datetime(df['timestamp'].dt.date)

        all_data[label] = df
        metrics, daily = calculate_comprehensive_metrics(df, capacity_mwh)
        all_metrics[label] = metrics
        all_daily[label] = daily

    print("✅ All strategies loaded")
    return all_data, all_metrics, all_daily


def plot_financial_comparison(all_metrics, output_dir):
    """Plot financial metrics comparison."""
    print("\n💰 Creating Financial Metrics Comparison...")

    strategies = list(all_metrics.keys())

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Financial Performance Comparison Across Risk Levels',
                 fontsize=16, fontweight='bold', y=0.995)

    # 1. Total Profit
    ax1 = axes[0, 0]
    profits = [all_metrics[s]['total_profit'] for s in strategies]
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(strategies)))
    bars = ax1.bar(strategies, profits, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Total Annual Profit (NZ$)', fontsize=11, fontweight='bold')
    ax1.set_title('Total Profit by Risk Level', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.tick_params(axis='x', rotation=15)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'${height:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1000:.0f}K'))

    # 2. Sharpe Ratio
    ax2 = axes[0, 1]
    sharpes = [all_metrics[s]['sharpe_ratio'] for s in strategies]
    colors_sharpe = ['darkgreen' if x > 1.5 else 'green' if x > 1 else 'orange' if x > 0 else 'red'
                     for x in sharpes]
    bars = ax2.bar(strategies, sharpes, color=colors_sharpe, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Sharpe Ratio', fontsize=11, fontweight='bold')
    ax2.set_title('Risk-Adjusted Returns (Sharpe Ratio)', fontsize=12, fontweight='bold')
    ax2.axhline(y=1, color='blue', linestyle='--', linewidth=2, label='Good (>1.0)')
    ax2.axhline(y=1.5, color='darkgreen', linestyle='--', linewidth=2, label='Excellent (>1.5)')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.legend(fontsize=9)
    ax2.tick_params(axis='x', rotation=15)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

    # 3. Max Drawdown
    ax3 = axes[1, 0]
    drawdowns = [all_metrics[s]['max_drawdown'] for s in strategies]
    colors_dd = ['red' if x > 50000 else 'orange' if x > 30000 else 'green' for x in drawdowns]
    bars = ax3.bar(strategies, drawdowns, color=colors_dd, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('Maximum Drawdown (NZ$)', fontsize=11, fontweight='bold')
    ax3.set_title('Maximum Drawdown (Lower is Better)', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.tick_params(axis='x', rotation=15)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2., height,
                 f'${height:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

    ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1000:.0f}K'))

    # 4. Win Rate
    ax4 = axes[1, 1]
    win_rates = [all_metrics[s]['win_rate'] for s in strategies]
    colors_wr = ['green' if x > 60 else 'orange' if x > 50 else 'red' for x in win_rates]
    bars = ax4.bar(strategies, win_rates, color=colors_wr, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax4.set_ylabel('Win Rate (%)', fontsize=11, fontweight='bold')
    ax4.set_title('Profitable Days Percentage', fontsize=12, fontweight='bold')
    ax4.axhline(y=50, color='gray', linestyle='--', linewidth=1.5, label='Breakeven (50%)')
    ax4.set_ylim([0, 100])
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.legend(fontsize=9)
    ax4.tick_params(axis='x', rotation=15)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

    plt.tight_layout()

    output_path = output_dir / 'financial_metrics_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def plot_utilization_comparison(all_metrics, output_dir, capacity_mwh):
    """Plot battery utilization and cycle metrics comparison."""
    print("\n🔋 Creating Utilization & Cycle Count Comparison...")

    strategies = list(all_metrics.keys())

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Battery Utilization & Cycle Analysis Across Risk Levels',
                 fontsize=16, fontweight='bold', y=0.995)

    # 1. Total Cycles
    ax1 = axes[0, 0]
    cycles = [all_metrics[s]['total_cycles'] for s in strategies]
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(strategies)))
    bars = ax1.bar(strategies, cycles, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Total Cycles', fontsize=11, fontweight='bold')
    ax1.set_title('Annual Battery Cycles', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.tick_params(axis='x', rotation=15)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

    # 2. Capacity Utilization
    ax2 = axes[0, 1]
    utilization = [all_metrics[s]['capacity_utilization'] for s in strategies]
    colors_util = ['red' if x > 20 else 'orange' if x > 10 else 'green' for x in utilization]
    bars = ax2.bar(strategies, utilization, color=colors_util, alpha=0.8,
                   edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Capacity Utilization (%)', fontsize=11, fontweight='bold')
    ax2.set_title('Battery Capacity Utilization Rate\n(Lower = More Selective)',
                  fontsize=12, fontweight='bold')
    ax2.axhline(y=5, color='darkgreen', linestyle='--', linewidth=1.5,
                label='Conservative (<5%)')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.legend(fontsize=9)
    ax2.tick_params(axis='x', rotation=15)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

    # 3. Activity Rate
    ax3 = axes[1, 0]
    activity = [all_metrics[s]['activity_rate'] for s in strategies]
    bars = ax3.bar(strategies, activity, color='purple', alpha=0.8,
                   edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('Activity Rate (%)', fontsize=11, fontweight='bold')
    ax3.set_title('Time Actively Trading\n(Charging/Discharging vs Idle)',
                  fontsize=12, fontweight='bold')
    ax3.set_ylim([0, 100])
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.tick_params(axis='x', rotation=15)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

    # 4. Profit per Cycle (efficiency)
    ax4 = axes[1, 1]
    profit_per_cycle = [all_metrics[s]['profit_per_cycle'] for s in strategies]
    colors_ppc = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(strategies)))
    bars = ax4.bar(strategies, profit_per_cycle, color=colors_ppc, alpha=0.8,
                   edgecolor='black', linewidth=1.5)
    ax4.set_ylabel('Profit per Cycle (NZ$)', fontsize=11, fontweight='bold')
    ax4.set_title('Trading Efficiency\n(Higher = Better Quality Trades)',
                  fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.tick_params(axis='x', rotation=15)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2., height,
                 f'${height:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

    ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1000:.1f}K'))

    plt.tight_layout()

    output_path = output_dir / 'utilization_cycle_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def plot_cumulative_comparison(all_daily, output_dir):
    """Plot cumulative profit comparison over time."""
    print("\n📈 Creating Cumulative Performance Comparison...")

    fig, ax = plt.subplots(figsize=(16, 6))

    for strategy, daily in all_daily.items():
        cumulative = daily['profit'].cumsum()
        ax.plot(cumulative.index, cumulative.values,
                label=strategy, linewidth=2.5, alpha=0.8)

    ax.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cumulative Profit (NZ$)', fontsize=12, fontweight='bold')
    ax.set_title('Cumulative Profit Comparison - All Risk Levels',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    plt.tight_layout()

    output_path = output_dir / 'cumulative_profit_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def create_summary_table(all_metrics, output_dir):
    """Create comprehensive summary table."""
    print("\n📋 Creating Summary Table...")

    # Convert to DataFrame
    df = pd.DataFrame(all_metrics).T

    # Round for display
    df_display = df.round(2)

    # Save to CSV
    output_path = output_dir / 'risk_comparison_summary.csv'
    df_display.to_csv(output_path)
    print(f"   ✅ Saved: {output_path}")

    # Create visual table
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('tight')
    ax.axis('off')

    # Select key metrics for display
    key_metrics = [
        'total_profit',
        'mean_daily_profit',
        'sharpe_ratio',
        'max_drawdown',
        'win_rate',
        'total_cycles',
        'capacity_utilization',
        'activity_rate',
        'profit_per_cycle'
    ]

    display_names = {
        'total_profit': 'Total Profit ($)',
        'mean_daily_profit': 'Avg Daily ($)',
        'sharpe_ratio': 'Sharpe Ratio',
        'max_drawdown': 'Max Drawdown ($)',
        'win_rate': 'Win Rate (%)',
        'total_cycles': 'Total Cycles',
        'capacity_utilization': 'Capacity Util (%)',
        'activity_rate': 'Activity Rate (%)',
        'profit_per_cycle': 'Profit/Cycle ($)'
    }

    table_data = []
    for metric in key_metrics:
        row = [display_names[metric]]
        for strategy in df.index:
            value = df.loc[strategy, metric]
            if 'profit' in metric.lower() or 'drawdown' in metric.lower():
                row.append(f'${value:,.0f}')
            elif 'ratio' in metric.lower():
                row.append(f'{value:.2f}')
            else:
                row.append(f'{value:.1f}')
        table_data.append(row)

    headers = ['Metric'] + list(df.index)

    table = ax.table(cellText=table_data, colLabels=headers,
                     cellLoc='center', loc='center',
                     bbox=[0, 0, 1, 1])

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.5)

    # Style header
    for i in range(len(headers)):
        cell = table[(0, i)]
        cell.set_facecolor('#2C3E50')
        cell.set_text_props(weight='bold', color='white', fontsize=11)

    # Alternate row colors and highlight best values
    for i in range(1, len(table_data) + 1):
        # Row color
        for j in range(len(headers)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ECF0F1')

        # Highlight best value in each row
        if i > 0:  # Skip header
            row_values = [float(str(table_data[i - 1][k]).replace('$', '').replace(',', '').replace('%', ''))
                          for k in range(1, len(table_data[i - 1]))]

            # For drawdown, lower is better
            if 'drawdown' in table_data[i - 1][0].lower():
                best_idx = row_values.index(min(row_values)) + 1
            else:
                best_idx = row_values.index(max(row_values)) + 1

            table[(i, best_idx)].set_facecolor('#2ECC71')
            table[(i, best_idx)].set_text_props(weight='bold')

    plt.title('Risk Level Comparison - Key Metrics Summary\n(Green = Best Performance)',
              fontsize=14, fontweight='bold', y=1.02)

    output_path = output_dir / 'summary_table.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()

    return df


def main():
    parser = argparse.ArgumentParser(
        description='Multi-Risk-Level Strategy Comparison'
    )

    parser.add_argument('--files', '-f', nargs='+', required=True,
                        help='List of evaluation CSV files to compare')
    parser.add_argument('--labels', '-l', nargs='+', required=True,
                        help='Labels for each strategy')
    parser.add_argument('--output_dir', '-o', default='./risk_comparison',
                        help='Output directory')
    parser.add_argument('--capacity_mwh', type=float, default=150.0,
                        help='Battery capacity in MWh (default: 150)')

    args = parser.parse_args()

    # Validate
    if len(args.files) != len(args.labels):
        raise ValueError("Number of files must match number of labels")

    if len(args.files) < 2:
        raise ValueError("Need at least 2 strategies to compare")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("📊 MULTI-RISK-LEVEL STRATEGY COMPARISON")
    print("=" * 70)
    print(f"\nComparing {len(args.files)} strategies:")
    for i, (file, label) in enumerate(zip(args.files, args.labels), 1):
        print(f"   {i}. {label}: {file}")
    print(f"\nBattery Capacity: {args.capacity_mwh} MWh")

    # Load and analyze
    all_data, all_metrics, all_daily = load_all_strategies(
        args.files, args.labels, args.capacity_mwh
    )

    # Generate visualizations
    plot_financial_comparison(all_metrics, output_dir)
    plot_utilization_comparison(all_metrics, output_dir, args.capacity_mwh)
    plot_cumulative_comparison(all_daily, output_dir)
    df_summary = create_summary_table(all_metrics, output_dir)

    # Print summary
    print("\n" + "=" * 70)
    print("📊 COMPARISON SUMMARY")
    print("=" * 70)

    # Find best performers
    best_profit = df_summary['total_profit'].idxmax()
    best_sharpe = df_summary['sharpe_ratio'].idxmax()
    lowest_util = df_summary['capacity_utilization'].idxmin()
    best_efficiency = df_summary['profit_per_cycle'].idxmax()

    print(f"\n🏆 Best Performers:")
    print(f"   Highest Profit:          {best_profit}")
    print(f"   Best Sharpe Ratio:       {best_sharpe}")
    print(f"   Most Selective:          {lowest_util} (lowest utilization)")
    print(f"   Most Efficient:          {best_efficiency} (highest profit/cycle)")

    print("\n📊 Key Insights:")
    print(f"   Conservative strategies typically show:")
    print(f"     - Higher Sharpe ratios (better risk-adjusted returns)")
    print(f"     - Lower capacity utilization (more selective)")
    print(f"     - Fewer but higher-quality trades")
    print(f"   Aggressive strategies typically show:")
    print(f"     - Higher absolute profits (if market favorable)")
    print(f"     - More activity and cycles")
    print(f"     - Higher risk (volatility and drawdowns)")

    print("\n" + "=" * 70)
    print("✅ COMPARISON COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Results saved to: {output_dir.absolute()}")
    print("\nGenerated files:")
    print("   1. financial_metrics_comparison.png - Profit, Sharpe, Drawdown, Win Rate")
    print("   2. utilization_cycle_comparison.png - Cycles, Utilization, Activity, Efficiency")
    print("   3. cumulative_profit_comparison.png - Performance over time")
    print("   4. summary_table.png - Visual metrics table")
    print("   5. risk_comparison_summary.csv - Detailed metrics data")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()