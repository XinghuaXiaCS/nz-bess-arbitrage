"""
Quantile Prediction Calibration Analysis
========================================
Evaluates the calibration of TFT quantile predictions.

For well-calibrated predictions:
- ~10% of actual prices should fall below q10 prediction
- ~50% of actual prices should fall below q50 prediction
- ~90% of actual prices should fall below q90 prediction

If actual coverage differs significantly from nominal coverage, the uncertainty
estimates may be too conservative or too optimistic.

Usage:
    python calibration_analysis.py \
        --input eval_hourly_risk0.50.csv \
        --training_frame training_frame.csv \
        --output_dir ./calibration_analysis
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


def calculate_calibration_metrics(df):
    """Calculate calibration metrics for quantile predictions."""

    # Check required columns
    required_cols = ['price_NZ$/MWh', 'tft_q10', 'tft_q50', 'tft_q90']
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Calculate empirical coverage for each quantile
    coverage = {}

    # q10: ideally 10% of actuals should be below this
    below_q10 = (df['price_NZ$/MWh'] < df['tft_q10']).sum()
    coverage['q10'] = {
        'nominal': 10.0,
        'empirical': (below_q10 / len(df)) * 100,
        'count': below_q10,
        'total': len(df)
    }

    # q50: ideally 50% of actuals should be below this
    below_q50 = (df['price_NZ$/MWh'] < df['tft_q50']).sum()
    coverage['q50'] = {
        'nominal': 50.0,
        'empirical': (below_q50 / len(df)) * 100,
        'count': below_q50,
        'total': len(df)
    }

    # q90: ideally 90% of actuals should be below this
    below_q90 = (df['price_NZ$/MWh'] < df['tft_q90']).sum()
    coverage['q90'] = {
        'nominal': 90.0,
        'empirical': (below_q90 / len(df)) * 100,
        'count': below_q90,
        'total': len(df)
    }

    # Additional quantiles (if we want to create more detailed calibration curve)
    # We can calculate coverage for intermediate quantiles by interpolation
    quantiles_to_check = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    calibration_curve = []

    for q in quantiles_to_check:
        if q == 0.10:
            predicted_quantile = df['tft_q10']
        elif q == 0.50:
            predicted_quantile = df['tft_q50']
        elif q == 0.90:
            predicted_quantile = df['tft_q90']
        else:
            # Interpolate between available quantiles
            if q < 0.10:
                # Extrapolate below q10
                predicted_quantile = df['tft_q10']
            elif q < 0.50:
                # Interpolate between q10 and q50
                alpha = (q - 0.10) / (0.50 - 0.10)
                predicted_quantile = df['tft_q10'] + alpha * (df['tft_q50'] - df['tft_q10'])
            elif q < 0.90:
                # Interpolate between q50 and q90
                alpha = (q - 0.50) / (0.90 - 0.50)
                predicted_quantile = df['tft_q50'] + alpha * (df['tft_q90'] - df['tft_q50'])
            else:
                # Extrapolate above q90
                predicted_quantile = df['tft_q90']

        below = (df['price_NZ$/MWh'] < predicted_quantile).sum()
        empirical = (below / len(df)) * 100

        calibration_curve.append({
            'nominal_quantile': q * 100,
            'empirical_coverage': empirical,
            'deviation': empirical - (q * 100)
        })

    return coverage, calibration_curve


def calculate_interval_statistics(df):
    """Calculate statistics for prediction intervals."""

    # 80% interval (q10 to q90)
    interval_80_width = df['tft_q90'] - df['tft_q10']
    inside_80 = ((df['price_NZ$/MWh'] >= df['tft_q10']) &
                 (df['price_NZ$/MWh'] <= df['tft_q90']))
    coverage_80 = (inside_80.sum() / len(df)) * 100

    # 40% interval (q30 to q70) - approximated
    q30_approx = df['tft_q10'] + 0.5 * (df['tft_q50'] - df['tft_q10'])
    q70_approx = df['tft_q50'] + 0.5 * (df['tft_q90'] - df['tft_q50'])
    interval_40_width = q70_approx - q30_approx
    inside_40 = ((df['price_NZ$/MWh'] >= q30_approx) &
                 (df['price_NZ$/MWh'] <= q70_approx))
    coverage_40 = (inside_40.sum() / len(df)) * 100

    return {
        'interval_80': {
            'nominal_coverage': 80.0,
            'empirical_coverage': coverage_80,
            'mean_width': interval_80_width.mean(),
            'median_width': interval_80_width.median(),
            'inside_count': inside_80.sum()
        },
        'interval_40': {
            'nominal_coverage': 40.0,
            'empirical_coverage': coverage_40,
            'mean_width': interval_40_width.mean(),
            'median_width': interval_40_width.median(),
            'inside_count': inside_40.sum()
        }
    }


def plot_calibration_analysis(coverage, calibration_curve, interval_stats, output_dir):
    """Create comprehensive calibration visualization."""
    print("\n📊 Creating Calibration Analysis...")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Quantile Prediction Calibration Analysis',
                 fontsize=16, fontweight='bold', y=0.995)

    # 1. Main quantile coverage comparison
    ax1 = axes[0, 0]

    quantiles = ['q10', 'q50', 'q90']
    nominal = [coverage[q]['nominal'] for q in quantiles]
    empirical = [coverage[q]['empirical'] for q in quantiles]

    x = np.arange(len(quantiles))
    width = 0.35

    bars1 = ax1.bar(x - width / 2, nominal, width, label='Nominal (Target)',
                    color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax1.bar(x + width / 2, empirical, width, label='Empirical (Actual)',
                    color='orange', alpha=0.8, edgecolor='black', linewidth=1.5)

    ax1.set_xlabel('Quantile', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Coverage (%)', fontsize=11, fontweight='bold')
    ax1.set_title('Quantile Coverage: Nominal vs Empirical\n(Closer = Better Calibration)',
                  fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['10th Percentile\n(q10)', '50th Percentile\n(q50)',
                         '90th Percentile\n(q90)'])
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=9)

    for bar in bars2:
        height = bar.get_height()
        color = 'green' if abs(height - nominal[list(bars2).index(bar)]) < 5 else 'red'
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.1f}%', ha='center', va='bottom', fontweight='bold',
                 fontsize=9, color=color)

    # 2. Calibration curve (reliability diagram)
    ax2 = axes[0, 1]

    cal_df = pd.DataFrame(calibration_curve)
    ax2.plot(cal_df['nominal_quantile'], cal_df['empirical_coverage'],
             'o-', linewidth=2.5, markersize=10, color='darkblue',
             label='Empirical Coverage', alpha=0.8)
    ax2.plot([0, 100], [0, 100], '--', linewidth=2, color='red',
             label='Perfect Calibration', alpha=0.7)

    # Add shaded acceptable region (±5%)
    ax2.fill_between([0, 100], [0, 100], [5, 105], alpha=0.1, color='green')
    ax2.fill_between([0, 100], [-5, 95], [0, 100], alpha=0.1, color='green')

    ax2.set_xlabel('Nominal Quantile (%)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Empirical Coverage (%)', fontsize=11, fontweight='bold')
    ax2.set_title('Calibration Curve\n(On diagonal = Perfect)', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10, loc='upper left')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 100])
    ax2.set_ylim([0, 100])

    # 3. Calibration deviation by quantile
    ax3 = axes[1, 0]

    deviations = [empirical[i] - nominal[i] for i in range(len(quantiles))]
    colors_dev = ['green' if abs(d) < 5 else 'orange' if abs(d) < 10 else 'red'
                  for d in deviations]

    bars = ax3.bar(quantiles, deviations, color=colors_dev, alpha=0.8,
                   edgecolor='black', linewidth=1.5)
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=2)
    ax3.axhline(y=5, color='orange', linestyle='--', linewidth=1.5, alpha=0.5)
    ax3.axhline(y=-5, color='orange', linestyle='--', linewidth=1.5, alpha=0.5)

    ax3.set_xlabel('Quantile', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Calibration Error (%)', fontsize=11, fontweight='bold')
    ax3.set_title('Calibration Deviation from Target\n(Closer to 0 = Better)',
                  fontsize=12, fontweight='bold')
    ax3.set_xticklabels(['q10\n(10%)', 'q50\n(50%)', 'q90\n(90%)'])
    ax3.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        va = 'bottom' if height > 0 else 'top'
        ax3.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:+.1f}%', ha='center', va=va, fontweight='bold', fontsize=10)

    # 4. Statistics summary
    ax4 = axes[1, 1]
    ax4.axis('off')

    # Calibration quality assessment
    max_error = max(abs(d) for d in deviations)
    if max_error < 5:
        quality = "EXCELLENT"
        quality_color = "green"
    elif max_error < 10:
        quality = "GOOD"
        quality_color = "orange"
    else:
        quality = "NEEDS IMPROVEMENT"
        quality_color = "red"

    stats_text = f"""
    📊 CALIBRATION STATISTICS
    {'=' * 42}

    QUANTILE COVERAGE
    q10 (Target 10%):    {coverage['q10']['empirical']:>10.2f}%
       Deviation:        {coverage['q10']['empirical'] - 10:>+10.2f}%

    q50 (Target 50%):    {coverage['q50']['empirical']:>10.2f}%
       Deviation:        {coverage['q50']['empirical'] - 50:>+10.2f}%

    q90 (Target 90%):    {coverage['q90']['empirical']:>10.2f}%
       Deviation:        {coverage['q90']['empirical'] - 90:>+10.2f}%

    PREDICTION INTERVALS
    80% Interval (q10-q90):
       Target Coverage:  {interval_stats['interval_80']['nominal_coverage']:>10.1f}%
       Actual Coverage:  {interval_stats['interval_80']['empirical_coverage']:>10.1f}%
       Mean Width:       ${interval_stats['interval_80']['mean_width']:>9.2f}/MWh

    40% Interval (approx):
       Target Coverage:  {interval_stats['interval_40']['nominal_coverage']:>10.1f}%
       Actual Coverage:  {interval_stats['interval_40']['empirical_coverage']:>10.1f}%
       Mean Width:       ${interval_stats['interval_40']['mean_width']:>9.2f}/MWh

    OVERALL CALIBRATION: {quality:>15}
    Max Error:           {max_error:>15.2f}%

    INTERPRETATION
    • Error <5%: Well calibrated
    • Error 5-10%: Acceptable
    • Error >10%: Needs improvement
    {'=' * 42}
    """

    ax4.text(0.05, 0.5, stats_text, transform=ax4.transAxes,
             fontsize=8.5, verticalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor=quality_color, alpha=0.2))

    plt.tight_layout()

    # Save
    output_path = output_dir / 'quantile_calibration_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def plot_conditional_calibration(df, output_dir):
    """Analyze calibration by price level and time."""
    print("\n📈 Creating Conditional Calibration Analysis...")

    # Add time features
    df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
    df['month'] = pd.to_datetime(df['timestamp']).dt.month

    # Create price bins
    df['price_bin'] = pd.cut(df['price_NZ$/MWh'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Conditional Calibration Analysis', fontsize=16, fontweight='bold', y=0.995)

    # 1. Calibration by price level
    ax1 = axes[0, 0]

    calibration_by_price = []
    for price_bin in ['Very Low', 'Low', 'Medium', 'High', 'Very High']:
        subset = df[df['price_bin'] == price_bin]
        if len(subset) > 0:
            below_q50 = (subset['price_NZ$/MWh'] < subset['tft_q50']).sum()
            coverage = (below_q50 / len(subset)) * 100
            calibration_by_price.append(coverage)
        else:
            calibration_by_price.append(0)

    price_bins = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
    colors = ['green' if abs(c - 50) < 10 else 'orange' for c in calibration_by_price]

    bars = ax1.bar(price_bins, calibration_by_price, color=colors, alpha=0.8, edgecolor='black')
    ax1.axhline(y=50, color='red', linestyle='--', linewidth=2, label='Target (50%)')
    ax1.set_xlabel('Price Level', fontweight='bold')
    ax1.set_ylabel('q50 Coverage (%)', fontweight='bold')
    ax1.set_title('Calibration by Price Level\n(Should be ~50% across all levels)', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.tick_params(axis='x', rotation=45)

    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{height:.1f}%', ha='center', va='bottom', fontsize=8)

    # 2. Calibration by hour of day
    ax2 = axes[0, 1]

    hourly_coverage = []
    hours = range(24)
    for hour in hours:
        subset = df[df['hour'] == hour]
        if len(subset) > 0:
            below_q50 = (subset['price_NZ$/MWh'] < subset['tft_q50']).sum()
            coverage = (below_q50 / len(subset)) * 100
            hourly_coverage.append(coverage)
        else:
            hourly_coverage.append(50)

    ax2.plot(hours, hourly_coverage, 'o-', linewidth=2, markersize=6, color='darkblue')
    ax2.axhline(y=50, color='red', linestyle='--', linewidth=2, label='Target (50%)')
    ax2.fill_between(hours, 45, 55, alpha=0.2, color='green', label='±5% band')
    ax2.set_xlabel('Hour of Day', fontweight='bold')
    ax2.set_ylabel('q50 Coverage (%)', fontweight='bold')
    ax2.set_title('Calibration by Hour\n(Should be stable across day)', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 23])
    ax2.set_xticks(range(0, 24, 3))

    # 3. 80% Interval coverage by month
    ax3 = axes[1, 0]

    monthly_coverage_80 = []
    months = range(1, 13)
    for month in months:
        subset = df[df['month'] == month]
        if len(subset) > 0:
            inside = ((subset['price_NZ$/MWh'] >= subset['tft_q10']) &
                      (subset['price_NZ$/MWh'] <= subset['tft_q90'])).sum()
            coverage = (inside / len(subset)) * 100
            monthly_coverage_80.append(coverage)
        else:
            monthly_coverage_80.append(80)

    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    bars = ax3.bar(month_labels, monthly_coverage_80, color='steelblue', alpha=0.8, edgecolor='black')
    ax3.axhline(y=80, color='red', linestyle='--', linewidth=2, label='Target (80%)')
    ax3.fill_between(range(12), 75, 85, alpha=0.2, color='green')
    ax3.set_xlabel('Month', fontweight='bold')
    ax3.set_ylabel('80% Interval Coverage (%)', fontweight='bold')
    ax3.set_title('Seasonal Calibration Stability', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.tick_params(axis='x', rotation=45)

    # 4. Sharpness (interval width) vs Coverage trade-off
    ax4 = axes[1, 1]

    df['interval_width'] = df['tft_q90'] - df['tft_q10']
    df['inside_interval'] = ((df['price_NZ$/MWh'] >= df['tft_q10']) &
                             (df['price_NZ$/MWh'] <= df['tft_q90']))

    # Bin by interval width
    width_bins = pd.qcut(df['interval_width'], q=10, duplicates='drop')
    bin_stats = df.groupby(width_bins).agg({
        'interval_width': 'mean',
        'inside_interval': lambda x: (x.sum() / len(x) * 100)
    })

    ax4.scatter(bin_stats['interval_width'], bin_stats['inside_interval'],
                s=100, alpha=0.7, color='purple', edgecolor='black', linewidth=1.5)
    ax4.axhline(y=80, color='red', linestyle='--', linewidth=2, label='Target Coverage')
    ax4.set_xlabel('Mean Interval Width (NZ$/MWh)', fontweight='bold')
    ax4.set_ylabel('Coverage (%)', fontweight='bold')
    ax4.set_title('Sharpness vs Coverage Trade-off\n(Wider intervals → Higher coverage)',
                  fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save
    output_path = output_dir / 'conditional_calibration_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def create_calibration_report(coverage, calibration_curve, interval_stats, output_dir):
    """Create detailed calibration report."""
    print("\n📋 Creating Calibration Report...")

    # Create DataFrame
    report_data = []

    for q in ['q10', 'q50', 'q90']:
        report_data.append({
            'quantile': q,
            'nominal_coverage': coverage[q]['nominal'],
            'empirical_coverage': coverage[q]['empirical'],
            'deviation': coverage[q]['empirical'] - coverage[q]['nominal'],
            'samples_below': coverage[q]['count'],
            'total_samples': coverage[q]['total']
        })

    df_report = pd.DataFrame(report_data)
    df_report = df_report.round(2)

    output_path = output_dir / 'calibration_report.csv'
    df_report.to_csv(output_path, index=False)
    print(f"   ✅ Saved: {output_path}")

    # Save calibration curve
    df_curve = pd.DataFrame(calibration_curve)
    curve_path = output_dir / 'calibration_curve_data.csv'
    df_curve.to_csv(curve_path, index=False)
    print(f"   ✅ Saved: {curve_path}")

    return df_report


def main():
    parser = argparse.ArgumentParser(
        description='Quantile Prediction Calibration Analysis'
    )

    parser.add_argument('--input', '-i', required=True,
                        help='Path to evaluation CSV file')
    parser.add_argument('--training_frame', '-t', default=None,
                        help='Path to training_frame.csv (optional)')
    parser.add_argument('--output_dir', '-o', default='./calibration_analysis',
                        help='Output directory')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("📊 QUANTILE CALIBRATION ANALYSIS")
    print("=" * 70)

    # Load data
    print("\n📂 Loading data...")
    df = pd.read_csv(args.input)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Try to merge with training frame if provided
    if args.training_frame and Path(args.training_frame).exists():
        df_train = pd.read_csv(args.training_frame)
        df_train['timestamp'] = pd.to_datetime(df_train['timestamp'])
        df = df.merge(df_train[['timestamp', 'price_NZ$/MWh', 'tft_q10', 'tft_q50', 'tft_q90']],
                      on='timestamp', how='left')

    print(f"   ✅ Loaded {len(df)} records")

    # Check for required columns
    required = ['price_NZ$/MWh', 'tft_q10', 'tft_q50', 'tft_q90']
    if not all(col in df.columns for col in required):
        print("\n❌ Missing required columns for calibration analysis")
        print("   Need: price_NZ$/MWh, tft_q10, tft_q50, tft_q90")
        print("   Provide training_frame.csv with prediction columns")
        return

    # Calculate metrics
    print("\n🎯 Calculating calibration metrics...")
    coverage, calibration_curve = calculate_calibration_metrics(df)
    interval_stats = calculate_interval_statistics(df)

    # Generate visualizations
    plot_calibration_analysis(coverage, calibration_curve, interval_stats, output_dir)
    plot_conditional_calibration(df, output_dir)
    df_report = create_calibration_report(coverage, calibration_curve, interval_stats, output_dir)

    # Print summary
    print("\n" + "=" * 70)
    print("📊 CALIBRATION SUMMARY")
    print("=" * 70)

    print("\n🎯 Quantile Coverage:")
    for q in ['q10', 'q50', 'q90']:
        nom = coverage[q]['nominal']
        emp = coverage[q]['empirical']
        dev = emp - nom
        status = "✅" if abs(dev) < 5 else "⚠️" if abs(dev) < 10 else "❌"
        print(f"   {status} {q}: {emp:.1f}% (target {nom:.0f}%, deviation {dev:+.1f}%)")

    print("\n📏 Prediction Intervals:")
    for interval_name, stats in interval_stats.items():
        nom = stats['nominal_coverage']
        emp = stats['empirical_coverage']
        dev = emp - nom
        status = "✅" if abs(dev) < 5 else "⚠️" if abs(dev) < 10 else "❌"
        print(
            f"   {status} {interval_name.replace('_', ' ').title()}: {emp:.1f}% (target {nom:.0f}%, deviation {dev:+.1f}%)")

    # Overall assessment
    max_error = max(abs(coverage[q]['empirical'] - coverage[q]['nominal']) for q in ['q10', 'q50', 'q90'])
    print(f"\n📊 Overall Calibration Quality:")
    if max_error < 5:
        print(f"   ✅ EXCELLENT - Maximum error: {max_error:.1f}%")
        print(f"      Predictions are well-calibrated")
    elif max_error < 10:
        print(f"   ⚠️  GOOD - Maximum error: {max_error:.1f}%")
        print(f"      Predictions are acceptably calibrated")
    else:
        print(f"   ❌ NEEDS IMPROVEMENT - Maximum error: {max_error:.1f}%")
        print(f"      Uncertainty estimates may need adjustment")

    print("\n" + "=" * 70)
    print("✅ CALIBRATION ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Results saved to: {output_dir.absolute()}")
    print("\nGenerated files:")
    print("   1. quantile_calibration_analysis.png - Main calibration plots")
    print("   2. conditional_calibration_analysis.png - Conditional analysis")
    print("   3. calibration_report.csv - Detailed metrics")
    print("   4. calibration_curve_data.csv - Calibration curve data")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()