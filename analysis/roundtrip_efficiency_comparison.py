"""
Round-Trip Efficiency Analysis by Risk Level
============================================
Compares battery round-trip efficiency across different risk strategies.

Round-trip efficiency = (Total discharged / Total charged) * 100%
Theoretical limit for this system: ~90.25% (based on charge efficiency 95% * discharge 95%)

This analysis shows:
- Efficiency comparison bars across risk levels
- Comparison with theoretical maximum
- Partial cycle impact on efficiency
- Energy loss analysis

Usage:
    python roundtrip_efficiency_comparison.py \
        --files eval_hourly_risk0.00.csv eval_hourly_risk0.50.csv eval_hourly_risk1.00.csv \
        --labels "Aggressive (0.0)" "Neutral (0.5)" "Conservative (1.0)" \
        --output_dir ./efficiency_analysis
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


def calculate_efficiency_metrics(df):
    """Calculate comprehensive efficiency metrics."""

    total_charged = df['charged_mwh'].sum()
    total_discharged = df['discharged_mwh'].sum()

    # Overall round-trip efficiency
    if total_charged > 0:
        roundtrip_eff = (total_discharged / total_charged) * 100
    else:
        roundtrip_eff = 0

    # Energy loss
    energy_loss = total_charged - total_discharged
    loss_percentage = (energy_loss / total_charged * 100) if total_charged > 0 else 0

    # Count full vs partial cycles
    # Approximate: full cycle = charge or discharge > 80% of max possible in one hour
    df_sorted = df.sort_values('timestamp')
    charge_events = df_sorted[df_sorted['charged_mwh'] > 0]
    discharge_events = df_sorted[df_sorted['discharged_mwh'] > 0]

    # Consider "significant" events (more than 10 MWh)
    significant_charges = (df['charged_mwh'] > 10).sum()
    significant_discharges = (df['discharged_mwh'] > 10).sum()

    total_charge_events = (df['charged_mwh'] > 0).sum()
    total_discharge_events = (df['discharged_mwh'] > 0).sum()

    # Average energy per event
    avg_charge_per_event = df[df['charged_mwh'] > 0]['charged_mwh'].mean() if total_charge_events > 0 else 0
    avg_discharge_per_event = df[df['discharged_mwh'] > 0]['discharged_mwh'].mean() if total_discharge_events > 0 else 0

    metrics = {
        'total_charged_mwh': total_charged,
        'total_discharged_mwh': total_discharged,
        'roundtrip_efficiency': roundtrip_eff,
        'energy_loss_mwh': energy_loss,
        'loss_percentage': loss_percentage,
        'charge_events': total_charge_events,
        'discharge_events': total_discharge_events,
        'significant_charges': significant_charges,
        'significant_discharges': significant_discharges,
        'avg_charge_per_event': avg_charge_per_event,
        'avg_discharge_per_event': avg_discharge_per_event,
    }

    return metrics


def load_all_strategies(files, labels):
    """Load all strategies and calculate efficiency metrics."""
    all_data = {}
    all_metrics = {}

    print("\n📂 Loading strategy data...")
    for file, label in zip(files, labels):
        print(f"   Loading {label}...")
        df = pd.read_csv(file)

        # Check for energy columns
        if 'charged_mwh' not in df.columns or 'discharged_mwh' not in df.columns:
            raise ValueError(f"Missing energy columns in {file}. Need 'charged_mwh' and 'discharged_mwh'")

        all_data[label] = df
        all_metrics[label] = calculate_efficiency_metrics(df)

    print("✅ All strategies loaded")
    return all_data, all_metrics


def plot_efficiency_comparison(all_metrics, output_dir):
    """Create comprehensive efficiency comparison visualization."""
    print("\n⚡ Creating Round-Trip Efficiency Comparison...")

    strategies = list(all_metrics.keys())
    theoretical_max = 90.25  # 0.95 * 0.95 * 100

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Round-Trip Efficiency Analysis Across Risk Levels',
                 fontsize=16, fontweight='bold', y=0.995)

    # 1. Round-trip efficiency comparison
    ax1 = axes[0, 0]
    efficiencies = [all_metrics[s]['roundtrip_efficiency'] for s in strategies]

    # Color based on proximity to theoretical max
    colors = ['darkgreen' if abs(e - theoretical_max) < 1 else 'green' if abs(e - theoretical_max) < 2 else 'orange'
              for e in efficiencies]

    bars = ax1.bar(strategies, efficiencies, color=colors, alpha=0.8,
                   edgecolor='black', linewidth=1.5)

    # Add theoretical maximum line
    ax1.axhline(y=theoretical_max, color='red', linestyle='--', linewidth=2,
                label=f'Theoretical Max: {theoretical_max:.2f}%')

    # Add acceptable range
    ax1.axhspan(88, 91, alpha=0.1, color='green', label='Target Range (88-91%)')

    ax1.set_ylabel('Round-Trip Efficiency (%)', fontsize=11, fontweight='bold')
    ax1.set_title('Battery Round-Trip Efficiency\n(Higher = Less Energy Loss)',
                  fontsize=12, fontweight='bold')
    ax1.set_ylim([85, 95])
    ax1.legend(fontsize=9, loc='lower right')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.tick_params(axis='x', rotation=15)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

    # 2. Energy loss comparison
    ax2 = axes[0, 1]
    losses = [all_metrics[s]['energy_loss_mwh'] for s in strategies]
    loss_pcts = [all_metrics[s]['loss_percentage'] for s in strategies]

    bars = ax2.bar(strategies, losses, color='red', alpha=0.7, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Energy Loss (MWh)', fontsize=11, fontweight='bold')
    ax2.set_title('Total Energy Lost to Inefficiency', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.tick_params(axis='x', rotation=15)

    # Add value labels with percentage
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.1f} MWh\n({loss_pcts[i]:.2f}%)',
                 ha='center', va='bottom', fontweight='bold', fontsize=9)

    # 3. Average energy per event (partial vs full cycles indicator)
    ax3 = axes[1, 0]
    x = np.arange(len(strategies))
    width = 0.35

    avg_charges = [all_metrics[s]['avg_charge_per_event'] for s in strategies]
    avg_discharges = [all_metrics[s]['avg_discharge_per_event'] for s in strategies]

    bars1 = ax3.bar(x - width / 2, avg_charges, width, label='Avg Charge/Event',
                    color='green', alpha=0.7, edgecolor='black')
    bars2 = ax3.bar(x + width / 2, avg_discharges, width, label='Avg Discharge/Event',
                    color='red', alpha=0.7, edgecolor='black')

    ax3.set_ylabel('Average Energy per Event (MWh)', fontsize=10, fontweight='bold')
    ax3.set_title('Average Energy per Charging/Discharging Event\n(Lower = More Partial Cycles)',
                  fontsize=11, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(strategies, rotation=15)
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. Statistics table
    ax4 = axes[1, 1]
    ax4.axis('off')

    # Find best and worst
    best_eff_idx = np.argmax(efficiencies)
    worst_eff_idx = np.argmin(efficiencies)

    stats_text = f"""
    ⚡ EFFICIENCY STATISTICS
    {'=' * 40}

    THEORETICAL MAXIMUM
    Target Efficiency:       {theoretical_max:>10.2f}%
    (95% charge × 95% discharge)

    ACHIEVED EFFICIENCIES
    Best:  {strategies[best_eff_idx]:<15} {efficiencies[best_eff_idx]:>7.2f}%
    Worst: {strategies[worst_eff_idx]:<15} {efficiencies[worst_eff_idx]:>7.2f}%
    Range: {max(efficiencies) - min(efficiencies):>25.2f}%

    ENERGY STATISTICS
    Total Charged (all):    {sum(all_metrics[s]['total_charged_mwh'] for s in strategies):>10,.0f} MWh
    Total Discharged (all): {sum(all_metrics[s]['total_discharged_mwh'] for s in strategies):>10,.0f} MWh
    Total Loss (all):       {sum(all_metrics[s]['energy_loss_mwh'] for s in strategies):>10,.0f} MWh

    NOTE: Partial cycles may slightly
    reduce realized efficiency vs.
    theoretical maximum.
    {'=' * 40}
    """

    ax4.text(0.1, 0.5, stats_text, transform=ax4.transAxes,
             fontsize=9, verticalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

    plt.tight_layout()

    # Save
    output_path = output_dir / 'roundtrip_efficiency_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def plot_detailed_efficiency_analysis(all_data, all_metrics, output_dir):
    """Create detailed efficiency breakdown."""
    print("\n📊 Creating Detailed Efficiency Analysis...")

    strategies = list(all_metrics.keys())

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Detailed Efficiency Breakdown', fontsize=16, fontweight='bold', y=0.995)

    # 1. Number of charge/discharge events
    ax1 = axes[0, 0]
    x = np.arange(len(strategies))
    width = 0.35

    charge_events = [all_metrics[s]['charge_events'] for s in strategies]
    discharge_events = [all_metrics[s]['discharge_events'] for s in strategies]

    bars1 = ax1.bar(x - width / 2, charge_events, width, label='Charge Events',
                    color='green', alpha=0.7)
    bars2 = ax1.bar(x + width / 2, discharge_events, width, label='Discharge Events',
                    color='red', alpha=0.7)

    ax1.set_ylabel('Number of Events', fontweight='bold')
    ax1.set_title('Total Charging/Discharging Events', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(strategies, rotation=15)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # 2. Energy throughput vs loss
    ax2 = axes[0, 1]
    charged = [all_metrics[s]['total_charged_mwh'] for s in strategies]
    discharged = [all_metrics[s]['total_discharged_mwh'] for s in strategies]

    x_pos = np.arange(len(strategies))
    width = 0.25

    ax2.bar(x_pos - width, charged, width, label='Charged', color='blue', alpha=0.7)
    ax2.bar(x_pos, discharged, width, label='Discharged', color='orange', alpha=0.7)
    ax2.bar(x_pos + width, [all_metrics[s]['energy_loss_mwh'] for s in strategies],
            width, label='Loss', color='red', alpha=0.7)

    ax2.set_ylabel('Energy (MWh)', fontweight='bold')
    ax2.set_title('Energy Flow Breakdown', fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(strategies, rotation=15)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # 3. Efficiency vs number of cycles
    ax3 = axes[1, 0]
    efficiencies = [all_metrics[s]['roundtrip_efficiency'] for s in strategies]
    total_events = [all_metrics[s]['charge_events'] + all_metrics[s]['discharge_events']
                    for s in strategies]

    scatter = ax3.scatter(total_events, efficiencies, s=200, alpha=0.6,
                          c=range(len(strategies)), cmap='viridis')

    for i, strategy in enumerate(strategies):
        ax3.annotate(strategy, (total_events[i], efficiencies[i]),
                     fontsize=9, ha='center', va='bottom')

    ax3.set_xlabel('Total Events (Charges + Discharges)', fontweight='bold')
    ax3.set_ylabel('Round-Trip Efficiency (%)', fontweight='bold')
    ax3.set_title('Efficiency vs Activity Level', fontweight='bold')
    ax3.grid(True, alpha=0.3)

    # Add theoretical max line
    ax3.axhline(y=90.25, color='red', linestyle='--', linewidth=1.5, alpha=0.5)

    # 4. Comparison table
    ax4 = axes[1, 1]
    ax4.axis('off')

    table_data = []
    for strategy in strategies:
        m = all_metrics[strategy]
        row = [
            strategy,
            f"{m['roundtrip_efficiency']:.2f}%",
            f"{m['energy_loss_mwh']:.0f}",
            f"{m['charge_events']}",
            f"{m['avg_charge_per_event']:.1f}"
        ]
        table_data.append(row)

    headers = ['Strategy', 'Efficiency', 'Loss (MWh)', 'Events', 'Avg MWh/Event']

    table = ax4.table(cellText=table_data, colLabels=headers,
                      cellLoc='center', loc='center',
                      bbox=[0, 0.2, 1, 0.7])

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)

    # Style header
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#2C3E50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Alternate row colors
    for i in range(1, len(table_data) + 1):
        for j in range(len(headers)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ECF0F1')

    ax4.set_title('Efficiency Metrics Summary', fontsize=12, fontweight='bold',
                  y=0.95, pad=10)

    plt.tight_layout()

    # Save
    output_path = output_dir / 'detailed_efficiency_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def create_efficiency_summary(all_metrics, output_dir):
    """Create CSV summary of efficiency metrics."""
    print("\n📋 Creating Efficiency Summary Table...")

    df = pd.DataFrame(all_metrics).T
    df = df.round(2)

    output_path = output_dir / 'efficiency_comparison_summary.csv'
    df.to_csv(output_path)
    print(f"   ✅ Saved: {output_path}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description='Round-Trip Efficiency Comparison Across Risk Levels'
    )

    parser.add_argument('--files', '-f', nargs='+', required=True,
                        help='List of evaluation CSV files')
    parser.add_argument('--labels', '-l', nargs='+', required=True,
                        help='Labels for each strategy')
    parser.add_argument('--output_dir', '-o', default='./efficiency_analysis',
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
    print("⚡ ROUND-TRIP EFFICIENCY COMPARISON")
    print("=" * 70)
    print(f"\nComparing {len(args.files)} strategies:")
    for i, (file, label) in enumerate(zip(args.files, args.labels), 1):
        print(f"   {i}. {label}")

    # Load and analyze
    all_data, all_metrics = load_all_strategies(args.files, args.labels)

    # Generate visualizations
    plot_efficiency_comparison(all_metrics, output_dir)
    plot_detailed_efficiency_analysis(all_data, all_metrics, output_dir)
    df_summary = create_efficiency_summary(all_metrics, output_dir)

    # Print summary
    print("\n" + "=" * 70)
    print("📊 EFFICIENCY SUMMARY")
    print("=" * 70)

    print("\nRound-Trip Efficiency by Strategy:")
    for strategy in all_metrics.keys():
        eff = all_metrics[strategy]['roundtrip_efficiency']
        loss = all_metrics[strategy]['loss_percentage']
        print(f"   {strategy:<25} {eff:>6.2f}% (Loss: {loss:.2f}%)")

    print(f"\n💡 Key Findings:")
    print(f"   Theoretical Maximum: 90.25% (95% × 95%)")

    efficiencies = [all_metrics[s]['roundtrip_efficiency'] for s in all_metrics.keys()]
    avg_eff = np.mean(efficiencies)
    print(f"   Average Achieved: {avg_eff:.2f}%")
    print(f"   Best: {max(efficiencies):.2f}%")
    print(f"   Worst: {min(efficiencies):.2f}%")
    print(f"   Range: {max(efficiencies) - min(efficiencies):.2f}%")

    if max(efficiencies) - min(efficiencies) < 0.5:
        print(f"\n   ✅ All strategies achieve similar efficiency (~90%)")
        print(f"      Minor differences likely due to partial cycle patterns")

    print("\n" + "=" * 70)
    print("✅ ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Results saved to: {output_dir.absolute()}")
    print("\nGenerated files:")
    print("   1. roundtrip_efficiency_comparison.png - Main efficiency comparison")
    print("   2. detailed_efficiency_analysis.png - Detailed breakdown")
    print("   3. efficiency_comparison_summary.csv - Metrics data")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()