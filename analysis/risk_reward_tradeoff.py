"""
Risk-Reward Tradeoff Analysis
=============================
Visualizes the risk-return tradeoff across different battery trading strategies.

Creates scatter plots showing:
- Annual Profit vs Volatility
- Annual Profit vs Maximum Drawdown
- Sharpe Ratio vs Volatility
- Risk-return efficiency frontier

Usage:
    python risk_reward_tradeoff.py \
        --files eval_hourly_risk0.00.csv eval_hourly_risk0.50.csv eval_hourly_risk1.00.csv \
        --labels "Aggressive (0.0)" "Neutral (0.5)" "Conservative (1.0)" \
        --output_dir ./risk_reward_analysis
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


def calculate_risk_return_metrics(df):
    """Calculate comprehensive risk and return metrics."""

    # Daily aggregation
    df['date'] = pd.to_datetime(df['timestamp']).dt.date
    daily = df.groupby('date')['profit'].sum()

    # Return metrics
    total_profit = daily.sum()
    mean_daily = daily.mean()
    annualized_return = mean_daily * 365

    # Risk metrics
    std_daily = daily.std()
    annualized_volatility = std_daily * np.sqrt(365)

    # Downside risk (semi-deviation)
    negative_returns = daily[daily < 0]
    downside_deviation = negative_returns.std() if len(negative_returns) > 0 else 0
    annualized_downside_vol = downside_deviation * np.sqrt(365)

    # Sharpe ratio
    sharpe = (mean_daily / std_daily * np.sqrt(365)) if std_daily > 0 else 0

    # Sortino ratio (using downside deviation)
    sortino = (mean_daily / downside_deviation * np.sqrt(365)) if downside_deviation > 0 else 0

    # Maximum drawdown
    cumulative = daily.cumsum()
    running_max = cumulative.expanding().max()
    drawdown = cumulative - running_max
    max_drawdown = abs(drawdown.min())

    # Value at Risk (95%)
    var_95 = np.percentile(daily, 5)

    # Conditional VaR (CVaR / Expected Shortfall)
    cvar_95 = daily[daily <= var_95].mean() if len(daily[daily <= var_95]) > 0 else var_95

    # Win rate
    win_rate = (daily > 0).sum() / len(daily) * 100

    # Profit factor (sum of wins / abs(sum of losses))
    wins = daily[daily > 0].sum()
    losses = abs(daily[daily < 0].sum())
    profit_factor = wins / losses if losses > 0 else np.inf

    # Calmar ratio (return / max drawdown)
    calmar = annualized_return / max_drawdown if max_drawdown > 0 else 0

    metrics = {
        'total_profit': total_profit,
        'annualized_return': annualized_return,
        'mean_daily_profit': mean_daily,
        'std_daily_profit': std_daily,
        'annualized_volatility': annualized_volatility,
        'downside_volatility': annualized_downside_vol,
        'sharpe_ratio': sharpe,
        'sortino_ratio': sortino,
        'max_drawdown': max_drawdown,
        'var_95': var_95,
        'cvar_95': cvar_95,
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'calmar_ratio': calmar,
    }

    return metrics


def load_all_strategies(files, labels):
    """Load all strategies and calculate metrics."""
    all_data = {}
    all_metrics = {}

    print("\n📂 Loading strategy data...")
    for file, label in zip(files, labels):
        print(f"   Loading {label}...")
        df = pd.read_csv(file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        all_data[label] = df
        all_metrics[label] = calculate_risk_return_metrics(df)

    print("✅ All strategies loaded")
    return all_data, all_metrics


def plot_risk_reward_scatter(all_metrics, output_dir):
    """Create risk-reward scatter plots."""
    print("\n📊 Creating Risk-Reward Tradeoff Plots...")

    strategies = list(all_metrics.keys())

    # Extract metrics for plotting
    profits = [all_metrics[s]['total_profit'] for s in strategies]
    volatilities = [all_metrics[s]['annualized_volatility'] for s in strategies]
    drawdowns = [all_metrics[s]['max_drawdown'] for s in strategies]
    sharpes = [all_metrics[s]['sharpe_ratio'] for s in strategies]
    sortinos = [all_metrics[s]['sortino_ratio'] for s in strategies]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Risk-Reward Tradeoff Analysis', fontsize=16, fontweight='bold', y=0.995)

    # Define colors for each strategy
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(strategies)))

    # 1. Profit vs Volatility
    ax1 = axes[0, 0]
    for i, strategy in enumerate(strategies):
        ax1.scatter(volatilities[i], profits[i], s=300, alpha=0.7,
                    c=[colors[i]], edgecolor='black', linewidth=2, label=strategy)
        ax1.annotate(strategy, (volatilities[i], profits[i]),
                     fontsize=9, ha='center', va='bottom', fontweight='bold')

    ax1.set_xlabel('Annualized Volatility (Std Dev, NZ$)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Total Annual Profit (NZ$)', fontsize=11, fontweight='bold')
    ax1.set_title('Return vs Risk (Volatility)\n← Lower Risk | Higher Risk →',
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1000:.0f}K'))
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1000:.0f}K'))

    # Add quadrant lines
    if len(profits) > 0 and len(volatilities) > 0:
        ax1.axvline(x=np.mean(volatilities), color='gray', linestyle='--', alpha=0.5)
        ax1.axhline(y=np.mean(profits), color='gray', linestyle='--', alpha=0.5)

    # 2. Profit vs Max Drawdown
    ax2 = axes[0, 1]
    for i, strategy in enumerate(strategies):
        ax2.scatter(drawdowns[i], profits[i], s=300, alpha=0.7,
                    c=[colors[i]], edgecolor='black', linewidth=2, label=strategy)
        ax2.annotate(strategy, (drawdowns[i], profits[i]),
                     fontsize=9, ha='center', va='bottom', fontweight='bold')

    ax2.set_xlabel('Maximum Drawdown (NZ$)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Total Annual Profit (NZ$)', fontsize=11, fontweight='bold')
    ax2.set_title('Return vs Risk (Max Drawdown)\n← Lower Risk | Higher Risk →',
                  fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1000:.0f}K'))
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1000:.0f}K'))

    if len(profits) > 0 and len(drawdowns) > 0:
        ax2.axvline(x=np.mean(drawdowns), color='gray', linestyle='--', alpha=0.5)
        ax2.axhline(y=np.mean(profits), color='gray', linestyle='--', alpha=0.5)

    # 3. Sharpe Ratio vs Volatility
    ax3 = axes[1, 0]
    for i, strategy in enumerate(strategies):
        ax3.scatter(volatilities[i], sharpes[i], s=300, alpha=0.7,
                    c=[colors[i]], edgecolor='black', linewidth=2, label=strategy)
        ax3.annotate(strategy, (volatilities[i], sharpes[i]),
                     fontsize=9, ha='center', va='bottom', fontweight='bold')

    ax3.set_xlabel('Annualized Volatility (NZ$)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Sharpe Ratio', fontsize=11, fontweight='bold')
    ax3.set_title('Risk-Adjusted Returns vs Volatility\n(Higher Sharpe = Better)',
                  fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1000:.0f}K'))

    # Add Sharpe quality zones
    ax3.axhline(y=1.0, color='orange', linestyle='--', alpha=0.5, label='Good (>1.0)')
    ax3.axhline(y=1.5, color='green', linestyle='--', alpha=0.5, label='Excellent (>1.5)')
    ax3.legend(loc='best', fontsize=9)

    # 4. Risk-Return Efficiency Frontier
    ax4 = axes[1, 1]
    ax4.axis('off')

    # Create summary text
    summary_text = "📊 RISK-REWARD TRADEOFF SUMMARY\n"
    summary_text += "=" * 45 + "\n\n"

    for i, strategy in enumerate(strategies):
        m = all_metrics[strategy]
        summary_text += f"{strategy}\n"
        summary_text += f"  Return:      ${m['total_profit']:>12,.0f}\n"
        summary_text += f"  Volatility:  ${m['annualized_volatility']:>12,.0f}\n"
        summary_text += f"  Max DD:      ${m['max_drawdown']:>12,.0f}\n"
        summary_text += f"  Sharpe:      {m['sharpe_ratio']:>15.2f}\n"
        summary_text += f"  Sortino:     {m['sortino_ratio']:>15.2f}\n"
        summary_text += f"  Win Rate:    {m['win_rate']:>14.1f}%\n"
        summary_text += "\n"

    # Find optimal strategies
    best_sharpe_idx = np.argmax(sharpes)
    best_profit_idx = np.argmax(profits)
    lowest_dd_idx = np.argmin(drawdowns)

    summary_text += "🏆 BEST PERFORMERS\n"
    summary_text += f"Best Sharpe:     {strategies[best_sharpe_idx]}\n"
    summary_text += f"Highest Profit:  {strategies[best_profit_idx]}\n"
    summary_text += f"Lowest Risk:     {strategies[lowest_dd_idx]}\n"
    summary_text += "\n"

    summary_text += "💡 INTERPRETATION\n"
    summary_text += "• Top-right: High return, high risk\n"
    summary_text += "• Top-left: High return, low risk (ideal)\n"
    summary_text += "• Bottom-left: Low return, low risk\n"
    summary_text += "• Bottom-right: Low return, high risk (avoid)\n"

    ax4.text(0.05, 0.5, summary_text, transform=ax4.transAxes,
             fontsize=9, verticalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    plt.tight_layout()

    # Save
    output_path = output_dir / 'risk_reward_tradeoff.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def plot_efficient_frontier(all_metrics, output_dir):
    """Plot the efficient frontier."""
    print("\n📈 Creating Efficient Frontier Plot...")

    strategies = list(all_metrics.keys())

    # Extract metrics
    returns = [all_metrics[s]['total_profit'] for s in strategies]
    volatilities = [all_metrics[s]['annualized_volatility'] for s in strategies]
    sharpes = [all_metrics[s]['sharpe_ratio'] for s in strategies]

    fig, ax = plt.subplots(figsize=(12, 8))

    # Create scatter with color based on Sharpe ratio
    scatter = ax.scatter(volatilities, returns, s=400, alpha=0.7,
                         c=sharpes, cmap='RdYlGn', edgecolor='black',
                         linewidth=2, vmin=0, vmax=2)

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Sharpe Ratio', rotation=270, labelpad=20, fontsize=11, fontweight='bold')

    # Annotate points
    for i, strategy in enumerate(strategies):
        ax.annotate(strategy, (volatilities[i], returns[i]),
                    fontsize=11, ha='center', va='bottom', fontweight='bold')

    # Try to fit an efficient frontier curve if we have enough points
    if len(returns) >= 3:
        # Sort by volatility
        sorted_indices = np.argsort(volatilities)
        sorted_vols = [volatilities[i] for i in sorted_indices]
        sorted_returns = [returns[i] for i in sorted_indices]

        # Fit polynomial
        z = np.polyfit(sorted_vols, sorted_returns, min(2, len(returns) - 1))
        p = np.poly1d(z)

        # Plot curve
        x_curve = np.linspace(min(volatilities), max(volatilities), 100)
        y_curve = p(x_curve)
        ax.plot(x_curve, y_curve, 'b--', linewidth=2, alpha=0.5, label='Efficient Frontier')

    ax.set_xlabel('Risk (Annualized Volatility, NZ$)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Return (Total Annual Profit, NZ$)', fontsize=12, fontweight='bold')
    ax.set_title('Efficient Frontier: Risk-Return Tradeoff\n(Color = Sharpe Ratio)',
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=11)

    # Format axes
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1000:.0f}K'))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x / 1000:.0f}K'))

    # Add quadrant labels
    if len(returns) > 0 and len(volatilities) > 0:
        ax.axvline(x=np.mean(volatilities), color='gray', linestyle='--', alpha=0.3)
        ax.axhline(y=np.mean(returns), color='gray', linestyle='--', alpha=0.3)

        # Add text labels for quadrants
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        ax.text(xlim[0] + (xlim[1] - xlim[0]) * 0.1, ylim[1] - (ylim[1] - ylim[0]) * 0.1,
                'Ideal\n(High Return,\nLow Risk)', fontsize=9, alpha=0.5,
                bbox=dict(boxstyle='round', facecolor='green', alpha=0.2))
        ax.text(xlim[1] - (xlim[1] - xlim[0]) * 0.15, ylim[0] + (ylim[1] - ylim[0]) * 0.1,
                'Avoid\n(Low Return,\nHigh Risk)', fontsize=9, alpha=0.5,
                bbox=dict(boxstyle='round', facecolor='red', alpha=0.2))

    plt.tight_layout()

    # Save
    output_path = output_dir / 'efficient_frontier.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def create_risk_metrics_table(all_metrics, output_dir):
    """Create comprehensive risk metrics table."""
    print("\n📋 Creating Risk Metrics Table...")

    df = pd.DataFrame(all_metrics).T
    df = df.round(2)

    output_path = output_dir / 'risk_reward_metrics.csv'
    df.to_csv(output_path)
    print(f"   ✅ Saved: {output_path}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description='Risk-Reward Tradeoff Analysis'
    )

    parser.add_argument('--files', '-f', nargs='+', required=True,
                        help='List of evaluation CSV files')
    parser.add_argument('--labels', '-l', nargs='+', required=True,
                        help='Labels for each strategy')
    parser.add_argument('--output_dir', '-o', default='./risk_reward_analysis',
                        help='Output directory')

    args = parser.parse_args()

    if len(args.files) != len(args.labels):
        raise ValueError("Number of files must match number of labels")

    if len(args.files) < 2:
        raise ValueError("Need at least 2 strategies to compare")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("📊 RISK-REWARD TRADEOFF ANALYSIS")
    print("=" * 70)
    print(f"\nAnalyzing {len(args.files)} strategies:")
    for i, (file, label) in enumerate(zip(args.files, args.labels), 1):
        print(f"   {i}. {label}")

    # Load and analyze
    all_data, all_metrics = load_all_strategies(args.files, args.labels)

    # Generate visualizations
    plot_risk_reward_scatter(all_metrics, output_dir)
    plot_efficient_frontier(all_metrics, output_dir)
    df_metrics = create_risk_metrics_table(all_metrics, output_dir)

    # Print summary
    print("\n" + "=" * 70)
    print("📊 RISK-REWARD SUMMARY")
    print("=" * 70)

    strategies = list(all_metrics.keys())
    sharpes = [all_metrics[s]['sharpe_ratio'] for s in strategies]
    profits = [all_metrics[s]['total_profit'] for s in strategies]

    best_sharpe_idx = np.argmax(sharpes)
    best_profit_idx = np.argmax(profits)

    print(f"\n🏆 Best Risk-Adjusted Returns:")
    print(f"   {strategies[best_sharpe_idx]} (Sharpe: {sharpes[best_sharpe_idx]:.2f})")

    print(f"\n💰 Highest Absolute Profit:")
    print(f"   {strategies[best_profit_idx]} (${profits[best_profit_idx]:,.0f})")

    print("\n📊 Risk-Return Profile:")
    for strategy in strategies:
        m = all_metrics[strategy]
        print(f"\n   {strategy}:")
        print(f"      Return:     ${m['total_profit']:>10,.0f}")
        print(f"      Volatility: ${m['annualized_volatility']:>10,.0f}")
        print(f"      Sharpe:     {m['sharpe_ratio']:>13.2f}")
        print(f"      Max DD:     ${m['max_drawdown']:>10,.0f}")

    print("\n" + "=" * 70)
    print("✅ ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Results saved to: {output_dir.absolute()}")
    print("\nGenerated files:")
    print("   1. risk_reward_tradeoff.png - Scatter plots of risk vs return")
    print("   2. efficient_frontier.png - Efficient frontier visualization")
    print("   3. risk_reward_metrics.csv - Detailed metrics")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()