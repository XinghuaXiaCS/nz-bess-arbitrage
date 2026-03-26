"""
Price Prediction vs Actual Analysis
===================================
Comprehensive analysis of prediction quality for the battery trading system.

Analyzes TFT model predictions (q10, q50, q90 quantiles) against actual prices.

Visualization types:
1. Time-Series Overlay - Actual vs predicted prices with uncertainty bands
2. Quantile Band / Fan Chart - Distribution of predictions
3. Prediction Error Heatmap - Systematic bias patterns

Usage:
    python price_prediction_analysis.py \
        --input eval_hourly_risk0.50.csv \
        --training_frame training_frame.csv \
        --output_dir ./prediction_analysis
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


def load_data(eval_path, training_path=None):
    """Load evaluation and training data."""
    print(f"\n📂 Loading data...")

    # Load evaluation data
    df_eval = pd.read_csv(eval_path)
    df_eval['timestamp'] = pd.to_datetime(df_eval['timestamp'])
    print(f"   ✅ Loaded evaluation data: {len(df_eval)} records")

    # Try to load training frame (has price and predictions)
    if training_path and Path(training_path).exists():
        df_train = pd.read_csv(training_path)
        df_train['timestamp'] = pd.to_datetime(df_train['timestamp'])
        print(f"   ✅ Loaded training frame: {len(df_train)} records")

        # Merge to get prices and predictions
        df = df_eval.merge(df_train[['timestamp', 'price_NZ$/MWh', 'tft_q10', 'tft_q50', 'tft_q90']],
                           on='timestamp', how='left')
    else:
        print("   ⚠️  No training_frame.csv provided or found")
        print("   Note: For best results, provide training_frame.csv")
        df = df_eval

    # Check required columns
    has_price = 'price_NZ$/MWh' in df.columns
    has_predictions = all(col in df.columns for col in ['tft_q10', 'tft_q50', 'tft_q90'])

    if not has_price:
        raise ValueError("Missing 'price_NZ$/MWh' column. Provide training_frame.csv with price data.")

    if not has_predictions:
        print("   ⚠️  Missing TFT prediction columns (tft_q10, tft_q50, tft_q90)")
        print("   Will skip prediction quality analysis")

    # Add time features
    df['hour'] = df['timestamp'].dt.hour
    df['dayofweek'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    df['date'] = df['timestamp'].dt.date

    return df, has_predictions


def plot_time_series_overlay(df, output_dir, n_days=30):
    """Plot actual vs predicted prices with uncertainty bands."""
    print("\n📊 Creating Time-Series Overlay...")

    # Select a representative period
    start_date = df['timestamp'].min()
    sample_df = df[df['timestamp'] < start_date + pd.Timedelta(days=n_days)].copy()

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    fig.suptitle(f'Price Prediction Quality - {n_days} Day Sample',
                 fontsize=16, fontweight='bold', y=0.995)

    # Plot 1: Full period
    ax1 = axes[0]

    # Plot uncertainty band
    ax1.fill_between(sample_df['timestamp'],
                     sample_df['tft_q10'],
                     sample_df['tft_q90'],
                     alpha=0.2, color='blue', label='80% Prediction Interval (q10-q90)')

    # Plot predicted median
    ax1.plot(sample_df['timestamp'], sample_df['tft_q50'],
             color='blue', linewidth=2, label='Predicted (q50)', alpha=0.8)

    # Plot actual price
    ax1.plot(sample_df['timestamp'], sample_df['price_NZ$/MWh'],
             color='red', linewidth=1.5, label='Actual Price', alpha=0.8)

    ax1.set_ylabel('Price (NZ$/MWh)', fontsize=11, fontweight='bold')
    ax1.set_title('Actual vs Predicted Prices with Uncertainty Bands',
                  fontsize=12, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Prediction error over time
    ax2 = axes[1]

    sample_df['prediction_error'] = sample_df['price_NZ$/MWh'] - sample_df['tft_q50']
    sample_df['abs_error'] = sample_df['prediction_error'].abs()

    # Plot error
    colors = ['red' if x > 0 else 'green' for x in sample_df['prediction_error']]
    ax2.bar(sample_df['timestamp'], sample_df['prediction_error'],
            color=colors, alpha=0.6, width=pd.Timedelta(hours=0.8))
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=1)

    # Add MAE line
    rolling_mae = sample_df['abs_error'].rolling(window=24, center=True).mean()
    ax3 = ax2.twinx()
    ax3.plot(sample_df['timestamp'], rolling_mae,
             color='purple', linewidth=2, label='24h Rolling MAE')
    ax3.set_ylabel('Rolling MAE (NZ$/MWh)', fontsize=10, fontweight='bold', color='purple')
    ax3.tick_params(axis='y', labelcolor='purple')
    ax3.legend(loc='upper right', fontsize=9)

    ax2.set_xlabel('Date/Time', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Prediction Error (NZ$/MWh)', fontsize=11, fontweight='bold')
    ax2.set_title('Prediction Error (Actual - Predicted)\nRed = Underpredicted, Green = Overpredicted',
                  fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.tick_params(axis='x', rotation=45)

    plt.tight_layout()

    # Save
    output_path = output_dir / 'timeseries_actual_vs_predicted.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()

    # Calculate statistics
    mae = sample_df['abs_error'].mean()
    rmse = np.sqrt((sample_df['prediction_error'] ** 2).mean())
    mape = (sample_df['abs_error'] / sample_df['price_NZ$/MWh'] * 100).mean()

    print(f"   📈 Prediction Quality Metrics ({n_days} days):")
    print(f"      MAE:  ${mae:.2f}/MWh")
    print(f"      RMSE: ${rmse:.2f}/MWh")
    print(f"      MAPE: {mape:.2f}%")


def plot_fan_chart(df, output_dir, n_days=7):
    """Create quantile band (fan chart) for a shorter period."""
    print("\n🌈 Creating Quantile Fan Chart...")

    # Select one week
    start_date = df['timestamp'].min()
    week_df = df[(df['timestamp'] >= start_date) &
                 (df['timestamp'] < start_date + pd.Timedelta(days=n_days))].copy()

    fig, ax = plt.subplots(figsize=(16, 6))

    # Create fan chart with multiple bands
    # If we only have q10, q50, q90, create interpolated quantiles for visual effect
    quantiles = [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]

    # Interpolate additional quantiles for smoother fan
    q10 = week_df['tft_q10'].values
    q50 = week_df['tft_q50'].values
    q90 = week_df['tft_q90'].values

    # Create smooth bands
    bands = {}
    bands[0.1] = q10
    bands[0.25] = q10 + (q50 - q10) * 0.375
    bands[0.4] = q10 + (q50 - q10) * 0.75
    bands[0.5] = q50
    bands[0.6] = q50 + (q90 - q50) * 0.25
    bands[0.75] = q50 + (q90 - q50) * 0.625
    bands[0.9] = q90

    # Plot bands from outside to inside
    colors = plt.cm.Blues(np.linspace(0.3, 0.8, len(quantiles) // 2 + 1))

    # Plot symmetric bands
    for i in range(len(quantiles) // 2):
        lower_q = quantiles[i]
        upper_q = quantiles[-(i + 1)]

        ax.fill_between(week_df['timestamp'],
                        bands[lower_q],
                        bands[upper_q],
                        alpha=0.3,
                        color=colors[i],
                        label=f'{int(lower_q * 100)}-{int(upper_q * 100)}th Percentile')

    # Plot median
    ax.plot(week_df['timestamp'], q50,
            color='darkblue', linewidth=2, label='Predicted Median (q50)', zorder=5)

    # Plot actual
    ax.plot(week_df['timestamp'], week_df['price_NZ$/MWh'],
            color='red', linewidth=2.5, label='Actual Price', zorder=6)

    # Mark when actual falls outside prediction band
    outside_band = (week_df['price_NZ$/MWh'] < week_df['tft_q10']) | \
                   (week_df['price_NZ$/MWh'] > week_df['tft_q90'])

    if outside_band.any():
        ax.scatter(week_df[outside_band]['timestamp'],
                   week_df[outside_band]['price_NZ$/MWh'],
                   color='orange', s=100, marker='X',
                   label='Outside 80% Interval', zorder=7, edgecolor='black', linewidth=1)

    ax.set_xlabel('Date/Time', fontsize=12, fontweight='bold')
    ax.set_ylabel('Price (NZ$/MWh)', fontsize=12, fontweight='bold')
    ax.set_title(f'Price Prediction Fan Chart - {n_days} Day Detail\nShowing Distribution of Predicted Prices',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()

    # Save
    output_path = output_dir / 'fan_chart_quantile_bands.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    # Calculate coverage
    inside_band = ~outside_band
    coverage = inside_band.sum() / len(week_df) * 100
    print(f"   📊 80% Prediction Interval Coverage: {coverage:.1f}%")
    print(f"      (Target: 80%, Actual: {coverage:.1f}%)")

    plt.close()


def plot_error_heatmaps(df, output_dir):
    """Create prediction error heatmaps."""
    print("\n🔥 Creating Prediction Error Heatmaps...")

    # Calculate errors
    df['prediction_error'] = df['price_NZ$/MWh'] - df['tft_q50']
    df['percentage_error'] = (df['prediction_error'] / df['price_NZ$/MWh'] * 100)
    df['abs_percentage_error'] = df['percentage_error'].abs()

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Prediction Error Analysis - Systematic Patterns',
                 fontsize=16, fontweight='bold', y=0.995)

    # 1. Error by hour and month
    ax1 = axes[0, 0]
    error_pivot = df.pivot_table(values='prediction_error',
                                 index='month',
                                 columns='hour',
                                 aggfunc='mean')

    im1 = ax1.imshow(error_pivot, cmap='RdYlGn_r', aspect='auto', vmin=-30, vmax=30)
    ax1.set_xlabel('Hour of Day', fontweight='bold')
    ax1.set_ylabel('Month', fontweight='bold')
    ax1.set_title('Mean Prediction Error by Hour & Month\n(Red = Underpredicted)',
                  fontweight='bold')
    ax1.set_xticks(range(0, 24, 2))
    ax1.set_xticklabels(range(0, 24, 2))
    ax1.set_yticks(range(12))
    ax1.set_yticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                         'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    plt.colorbar(im1, ax=ax1, label='Error (NZ$/MWh)')

    # 2. Absolute percentage error by hour and month
    ax2 = axes[0, 1]
    mape_pivot = df.pivot_table(values='abs_percentage_error',
                                index='month',
                                columns='hour',
                                aggfunc='mean')

    im2 = ax2.imshow(mape_pivot, cmap='YlOrRd', aspect='auto', vmin=0, vmax=20)
    ax2.set_xlabel('Hour of Day', fontweight='bold')
    ax2.set_ylabel('Month', fontweight='bold')
    ax2.set_title('Mean Absolute % Error by Hour & Month\n(Darker = Higher Error)',
                  fontweight='bold')
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_xticklabels(range(0, 24, 2))
    ax2.set_yticks(range(12))
    ax2.set_yticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                         'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    plt.colorbar(im2, ax=ax2, label='Abs % Error')

    # 3. Actual price heatmap
    ax3 = axes[1, 0]
    price_pivot = df.pivot_table(values='price_NZ$/MWh',
                                 index='month',
                                 columns='hour',
                                 aggfunc='mean')

    im3 = ax3.imshow(price_pivot, cmap='viridis', aspect='auto')
    ax3.set_xlabel('Hour of Day', fontweight='bold')
    ax3.set_ylabel('Month', fontweight='bold')
    ax3.set_title('Actual Mean Price Pattern\n(For Comparison)', fontweight='bold')
    ax3.set_xticks(range(0, 24, 2))
    ax3.set_xticklabels(range(0, 24, 2))
    ax3.set_yticks(range(12))
    ax3.set_yticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                         'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    plt.colorbar(im3, ax=ax3, label='Price (NZ$/MWh)')

    # 4. Error by day of week and hour
    ax4 = axes[1, 1]
    dow_error = df.pivot_table(values='prediction_error',
                               index='dayofweek',
                               columns='hour',
                               aggfunc='mean')

    im4 = ax4.imshow(dow_error, cmap='RdYlGn_r', aspect='auto', vmin=-30, vmax=30)
    ax4.set_xlabel('Hour of Day', fontweight='bold')
    ax4.set_ylabel('Day of Week', fontweight='bold')
    ax4.set_title('Mean Error by Day of Week & Hour\n(Red = Underpredicted)',
                  fontweight='bold')
    ax4.set_xticks(range(0, 24, 2))
    ax4.set_xticklabels(range(0, 24, 2))
    ax4.set_yticks(range(7))
    ax4.set_yticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
    plt.colorbar(im4, ax=ax4, label='Error (NZ$/MWh)')

    plt.tight_layout()

    # Save
    output_path = output_dir / 'prediction_error_heatmaps.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()

    # Print bias analysis
    overall_bias = df['prediction_error'].mean()
    print(f"\n   📊 Bias Analysis:")
    print(f"      Overall Bias: ${overall_bias:.2f}/MWh")
    if overall_bias > 5:
        print(f"      → Systematic underprediction (predicts too low)")
    elif overall_bias < -5:
        print(f"      → Systematic overprediction (predicts too high)")
    else:
        print(f"      → No significant systematic bias")


def plot_error_distribution(df, output_dir):
    """Plot error distribution and diagnostics."""
    print("\n📊 Creating Error Distribution Analysis...")

    df['prediction_error'] = df['price_NZ$/MWh'] - df['tft_q50']
    df['abs_error'] = df['prediction_error'].abs()
    df['percentage_error'] = (df['prediction_error'] / df['price_NZ$/MWh'] * 100)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Prediction Error Distribution & Diagnostics',
                 fontsize=16, fontweight='bold', y=0.995)

    # 1. Error histogram
    ax1 = axes[0, 0]
    ax1.hist(df['prediction_error'], bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Perfect Prediction')
    ax1.axvline(x=df['prediction_error'].mean(), color='orange', linestyle='--',
                linewidth=2, label=f"Mean Error: ${df['prediction_error'].mean():.2f}")
    ax1.set_xlabel('Prediction Error (NZ$/MWh)', fontweight='bold')
    ax1.set_ylabel('Frequency', fontweight='bold')
    ax1.set_title('Error Distribution', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # 2. Q-Q plot for normality check
    ax2 = axes[0, 1]
    from scipy import stats as scipy_stats
    scipy_stats.probplot(df['prediction_error'].dropna(), dist="norm", plot=ax2)
    ax2.set_title('Q-Q Plot (Normality Check)', fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # 3. Error vs actual price (heteroscedasticity check)
    ax3 = axes[1, 0]
    ax3.scatter(df['price_NZ$/MWh'], df['prediction_error'],
                alpha=0.3, s=10, color='steelblue')
    ax3.axhline(y=0, color='red', linestyle='--', linewidth=1)
    ax3.set_xlabel('Actual Price (NZ$/MWh)', fontweight='bold')
    ax3.set_ylabel('Prediction Error (NZ$/MWh)', fontweight='bold')
    ax3.set_title('Error vs Actual Price\n(Check for Heteroscedasticity)', fontweight='bold')
    ax3.grid(True, alpha=0.3)

    # 4. Statistics box
    ax4 = axes[1, 1]
    ax4.axis('off')

    mae = df['abs_error'].mean()
    rmse = np.sqrt((df['prediction_error'] ** 2).mean())
    mape = (df['abs_error'] / df['price_NZ$/MWh'] * 100).mean()
    bias = df['prediction_error'].mean()
    std_error = df['prediction_error'].std()

    # Calculate R-squared
    ss_res = ((df['prediction_error']) ** 2).sum()
    ss_tot = ((df['price_NZ$/MWh'] - df['price_NZ$/MWh'].mean()) ** 2).sum()
    r_squared = 1 - (ss_res / ss_tot)

    # Coverage of 80% interval
    inside_band = (df['price_NZ$/MWh'] >= df['tft_q10']) & (df['price_NZ$/MWh'] <= df['tft_q90'])
    coverage = inside_band.sum() / len(df) * 100

    stats_text = f"""
    📊 PREDICTION QUALITY METRICS
    {'=' * 40}

    ACCURACY METRICS
    MAE (Mean Absolute Error):  ${mae:>8.2f}/MWh
    RMSE (Root Mean Sq Error):  ${rmse:>8.2f}/MWh
    MAPE (Mean Abs % Error):    {mape:>11.2f}%

    BIAS & VARIANCE
    Mean Bias:                  ${bias:>8.2f}/MWh
    Std Dev of Error:           ${std_error:>8.2f}/MWh

    MODEL FIT
    R-squared:                  {r_squared:>14.4f}

    UNCERTAINTY CALIBRATION
    80% Interval Coverage:      {coverage:>11.1f}%
    (Target: 80%, Ideal if 75-85%)

    INTERPRETATION
    • MAE < $15: Good prediction
    • MAPE < 10%: Acceptable
    • Coverage ≈ 80%: Well-calibrated
    {'=' * 40}
    """

    ax4.text(0.05, 0.5, stats_text, transform=ax4.transAxes,
             fontsize=9, verticalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))

    plt.tight_layout()

    # Save
    output_path = output_dir / 'error_distribution_diagnostics.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Price Prediction Quality Analysis'
    )

    parser.add_argument('--input', '-i', required=True,
                        help='Path to eval_hourly CSV file')
    parser.add_argument('--training_frame', '-t', default=None,
                        help='Path to training_frame.csv (optional but recommended)')
    parser.add_argument('--output_dir', '-o', default='./prediction_analysis',
                        help='Output directory')
    parser.add_argument('--sample_days', type=int, default=30,
                        help='Number of days for time-series sample (default: 30)')
    parser.add_argument('--fan_days', type=int, default=7,
                        help='Number of days for fan chart (default: 7)')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("📊 PRICE PREDICTION QUALITY ANALYSIS")
    print("=" * 70)

    # Load data
    df, has_predictions = load_data(args.input, args.training_frame)

    if not has_predictions:
        print("\n❌ Cannot perform prediction analysis without TFT quantile columns")
        print("   Please provide training_frame.csv with prediction columns")
        return

    # Generate visualizations
    plot_time_series_overlay(df, output_dir, args.sample_days)
    plot_fan_chart(df, output_dir, args.fan_days)
    plot_error_heatmaps(df, output_dir)
    plot_error_distribution(df, output_dir)

    print("\n" + "=" * 70)
    print("✅ PREDICTION ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Results saved to: {output_dir.absolute()}")
    print("\nGenerated files:")
    print("   1. timeseries_actual_vs_predicted.png - Time-series overlay")
    print("   2. fan_chart_quantile_bands.png - Quantile fan chart")
    print("   3. prediction_error_heatmaps.png - Error pattern heatmaps")
    print("   4. error_distribution_diagnostics.png - Error distribution analysis")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()