#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Performance Benchmark Comparison - FIXED VERSION (3.3 — No Sharpe)
==================================================================

Sharpe/Sortino removed: no longer computed, displayed, or written to CSV.
Still retained:
- frequency: --sharpe_freq {D,W,M}this“value”stats
- Annualization periods: auto-set to 365/52/12 for D/W/M (overridable with --annual_days)
- Complete Perfect / Naive / DSAC loading with causal constraints and power/efficiency limits
- Visualization: total profit, per-period mean, percentage of Perfect, text ranking (by total profit)

Date: 2025-10-22
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')


# ---------------------- Utilities ----------------------

def safe_ratio(num, den):
    try:
        num = float(num); den = float(den)
    except Exception:
        return np.nan
    if den == 0:
        return np.inf if num > 0 else (0.0 if num == 0 else -np.inf)
    return num / den


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize key columns: timestamp, price_NZ$/MWh."""
    d = df.copy()
    d.columns = [c.strip() for c in d.columns]

    # timestamp
    ts_candidates = [c for c in d.columns if c.lower().replace(' ', '') in {'timestamp', 'time', 'datetime'}]
    if not ts_candidates:
        raise ValueError("Column 'timestamp' (or 'time'/'datetime') not found in price data.")
    if ts_candidates[0] != 'timestamp':
        d = d.rename(columns={ts_candidates[0]: 'timestamp'})
    d['timestamp'] = pd.to_datetime(d['timestamp'], errors='coerce')
    d = d.dropna(subset=['timestamp'])

    # price
    canonical = 'price_NZ$/MWh'
    lowset = {c.lower().replace(' ', ''): c for c in d.columns}
    candidates = []
    for key, orig in lowset.items():
        if key in {'price_nz$/mwh', 'pricenz$/mwh', 'price', 'spotprice', 'spot_pricenz$/mwh'}:
            candidates.append(orig)
    if not candidates and canonical not in d.columns:
        candidates = [c for c in d.columns if 'price' in c.lower()]
    if canonical not in d.columns:
        if not candidates:
            raise ValueError("Price column not found. Expected something like 'price_NZ$/MWh'.")
        d = d.rename(columns={candidates[0]: canonical})
    return d


def weighted_block_value(hours_df: pd.DataFrame,
                         needed_mwh: float,
                         power_rate: float,
                         price_col: str,
                         ascending: bool) -> (float, float):
    """
    Accumulate value (cost or revenue) with per-hour power cap.
    Returns (value, realized_mwh).
    """
    df = hours_df.sort_values(price_col, ascending=ascending)
    mwh_left = needed_mwh
    value = 0.0
    for _, row in df.iterrows():
        if mwh_left <= 0:
            break
        take = min(mwh_left, power_rate)
        value += take * float(row[price_col])
        mwh_left -= take
    realized = needed_mwh - mwh_left
    return value, realized


def aggregate_series(values: np.ndarray, dates, freq_code: str):
    """
    Aggregate value series by dates to D/W/M frequency using pandas resample.
    freq_code: 'D', 'W', 'M'
    Returns aggregated values and corresponding period-end dates.
    """
    if freq_code == 'D':
        return np.asarray(values, dtype=float), pd.to_datetime(dates)
    s = pd.Series(values, index=pd.to_datetime(dates))
    g = s.resample(freq_code).sum()
    return g.values.astype(float), g.index


def annual_periods_default(freq_code: str) -> int:
    if freq_code == 'W':
        return 52
    if freq_code == 'M':
        return 12
    return 365  # 'D'


# ---------------------- Metrics (no Sharpe) ----------------------

def compute_basic_stats(values: np.ndarray,
                        dates,
                        annualize_by: str,
                        annual_periods: int,
                        freq_code: str) -> dict:
    """
    Return only totals and plain dispersion metrics (no Sharpe/Sortino).
    """
    profits = np.asarray(values, dtype=float)
    periods = len(profits)
    active = int(np.sum(profits != 0))
    mean_profit = float(np.mean(profits)) if periods else 0.0
    std_profit = float(np.std(profits, ddof=0)) if periods > 1 else 0.0

    return dict(
        total_profit=float(np.sum(profits)),
        mean_period_profit=mean_profit,
        std_period_profit=std_profit,
        frequency=freq_code,
        annual_periods=annual_periods,
        active_periods=active,
    )


# ---------------------- Benchmarks ----------------------

def calculate_perfect_foresight_benchmark(prices: pd.DataFrame,
                                          capacity_mwh: float = 150.0,
                                          charge_rate: float = 50.0,
                                          rte: float = 0.95,
                                          price_col: str = 'price_NZ$/MWh',
                                          annualize_by: str = 'calendar',
                                          annual_periods: int = 365,
                                          freq_code: str = 'D',
                                          debug: bool = False):
    """
    Best-within-day profit with causality & limits. One charge block and one
    discharge block. Uses partial-hour weighting.
    """
    df = prices.copy()
    df['date'] = pd.to_datetime(df['timestamp']).dt.date

    daily_profits = []
    daily_dates = []
    unique_dates = sorted(df['date'].unique())

    if debug:
        print(f"\n[DEBUG] Perfect Foresight Processing {len(unique_dates)} days...")

    k = int(np.ceil(capacity_mwh / charge_rate))

    for idx, date in enumerate(unique_dates):
        day = df[df['date'] == date].sort_values('timestamp').reset_index(drop=True)
        T = len(day)
        if T < max(2, 2 * k):
            daily_profits.append(0.0); daily_dates.append(pd.to_datetime(date))
            continue

        left = day.iloc[:(T - k)]
        right = day.iloc[k:]
        if len(left) < k or len(right) < k:
            daily_profits.append(0.0); daily_dates.append(pd.to_datetime(date))
            continue

        charge_cand = left.nsmallest(k, price_col)
        discharge_cand = right.nlargest(k, price_col)

        # If causality violated, slide cut-point
        if charge_cand['timestamp'].max() >= discharge_cand['timestamp'].min():
            prof_best = 0.0
            found = False
            for cut in range(k, T - k + 1):
                left2 = day.iloc[:cut]; right2 = day.iloc[cut:]
                if len(left2) < k or len(right2) < k:
                    continue
                c_block = left2.nsmallest(k, price_col)
                d_block = right2.nlargest(k, price_col)
                cost, e_in = weighted_block_value(c_block, capacity_mwh, charge_rate, price_col, ascending=True)
                e_out = e_in * rte
                rev, e_out_realized = weighted_block_value(d_block, e_out, charge_rate, price_col, ascending=False)
                profit = rev - cost
                if profit > prof_best:
                    prof_best = profit; found = True
            daily_profits.append(max(0.0, prof_best if found else 0.0))
            daily_dates.append(pd.to_datetime(date))
            continue

        cost, e_in = weighted_block_value(charge_cand, capacity_mwh, charge_rate, price_col, ascending=True)
        e_out = e_in * rte
        rev, e_out_realized = weighted_block_value(discharge_cand, e_out, charge_rate, price_col, ascending=False)
        profit = rev - cost
        daily_profits.append(max(0.0, profit))
        daily_dates.append(pd.to_datetime(date))

        if debug and idx < 5:
            avg_c = cost / e_in if e_in > 0 else np.nan
            avg_d = rev / e_out_realized if e_out_realized > 0 else np.nan
            print(f"  Day {idx + 1}: E_in={e_in:.1f}MWh @ ${avg_c:.2f}, "
                  f"E_out={e_out_realized:.1f}MWh @ ${avg_d:.2f}, Profit=${profit:.2f}")

    # Aggregate to D/W/M before stats
    profits_use, dates_use = aggregate_series(daily_profits, daily_dates, freq_code)
    stats = compute_basic_stats(profits_use, dates_use, annualize_by, annual_periods, freq_code)
    stats['strategy'] = 'Perfect Foresight'
    return stats


def calculate_naive_arbitrage_benchmark(prices: pd.DataFrame,
                                        capacity_mwh: float = 150.0,
                                        charge_rate: float = 50.0,
                                        rte: float = 0.95,
                                        price_col: str = 'price_NZ$/MWh',
                                        annualize_by: str = 'calendar',
                                        annual_periods: int = 365,
                                        freq_code: str = 'D',
                                        debug: bool = False):
    """
    Naive per-day one-hour cycle at min/max if causality & spread allow.
    """
    df = prices.copy()
    df['date'] = pd.to_datetime(df['timestamp']).dt.date

    daily_profits = []
    daily_dates = []
    unique_dates = sorted(df['date'].unique())

    if debug:
        print(f"\n[DEBUG] Naive Arbitrage Processing {len(unique_dates)} days...")

    for idx, date in enumerate(unique_dates):
        day = df[df['date'] == date].sort_values('timestamp').reset_index(drop=True)
        if len(day) < 2:
            daily_profits.append(0.0); daily_dates.append(pd.to_datetime(date))
            continue

        min_idx = int(day[price_col].idxmin()); max_idx = int(day[price_col].idxmax())
        min_price = float(day.loc[min_idx, price_col]); max_price = float(day.loc[max_idx, price_col])
        spread = max_price - min_price
        min_spread_threshold = min_price * (1.0 / rte - 1.0) + 5.0  # buffer

        if (min_idx < max_idx) and (spread > min_spread_threshold) and (max_price > min_price / rte):
            charge_mwh = min(charge_rate, capacity_mwh)
            discharge_mwh = charge_mwh * rte
            cost = charge_mwh * min_price
            revenue = discharge_mwh * max_price
            profit = revenue - cost
            daily_profits.append(max(0.0, profit))
        else:
            daily_profits.append(0.0)
        daily_dates.append(pd.to_datetime(date))

    profits_use, dates_use = aggregate_series(daily_profits, daily_dates, freq_code)
    stats = compute_basic_stats(profits_use, dates_use, annualize_by, annual_periods, freq_code)
    stats['strategy'] = 'Naive Arbitrage'
    return stats


# ---------------------- DSAC Loader ----------------------

def load_dsac_metrics(files, labels,
                      annualize_by: str,
                      annual_periods: int,
                      freq_code: str,
                      debug=False):
    """Load DSAC hourly eval CSVs with columns: timestamp, profit (>= hourly)."""
    all_metrics = []

    print("\n📂 Loading DSAC strategy data...")
    for file, label in zip(files, labels):
        print(f"   Loading {label}...")
        df = pd.read_csv(file)
        if 'timestamp' not in df.columns or 'profit' not in df.columns:
            raise ValueError(f"File '{file}' must contain 'timestamp' and 'profit' columns.")
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df = df.dropna(subset=['timestamp'])
        df['date'] = df['timestamp'].dt.date

        daily = df.groupby('date')['profit'].sum()
        d_profits = daily.values
        d_dates = pd.to_datetime(daily.index)

        profits_use, dates_use = aggregate_series(d_profits, d_dates, freq_code)

        stats = compute_basic_stats(profits_use, dates_use, annualize_by, annual_periods, freq_code)
        stats['strategy'] = f'DSAC {label}'

        if debug:
            print(f"   [DEBUG] {label}: total=${stats['total_profit']:,.2f}, "
                  f"mean={stats['mean_period_profit']:.2f}")

        all_metrics.append(stats)

    print("✅ All DSAC strategies loaded")
    return all_metrics


def get_strategy(metrics, key_substr):
    for m in metrics:
        if key_substr.lower() in m['strategy'].lower():
            return m
    return None


def capacity_from_context() -> float:
    return 150.0


# ---------------------- Validation ----------------------

def validate_results(all_metrics, debug=True):
    """Sanity checks across strategies (profit comparison)."""
    print("\n" + "=" * 70)
    print("🔍 RESULTS VALIDATION")
    print("=" * 70)

    perfect = get_strategy(all_metrics, 'Perfect')
    naive = get_strategy(all_metrics, 'Naive')
    dsac_list = [m for m in all_metrics if 'DSAC' in m['strategy']]

    if perfect is None or naive is None:
        raise ValueError("Both 'Perfect' and 'Naive' strategies are required for validation.")

    issues, warnings_list = [], []

    # Check 1: DSAC >= Naive in total profit
    print("\n✓ Check 1: DSAC strategies should outperform Naive (total profit)")
    for dsac in dsac_list:
        if dsac['total_profit'] < naive['total_profit']:
            issues.append(f"❌ {dsac['strategy']} (${dsac['total_profit']:,.0f}) < Naive (${naive['total_profit']:,.0f})")
        else:
            ratio = safe_ratio(dsac['total_profit'], naive['total_profit'])
            print(f"  ✅ {dsac['strategy']}: {ratio:.2f}x Naive")

    # Check 2: DSAC ~ 35-80% of Perfect (heuristic range)
    print("\n✓ Check 2: DSAC should achieve ~35–80% of Perfect (heuristic)")
    for dsac in dsac_list:
        pct = 100.0 * safe_ratio(dsac['total_profit'], perfect['total_profit'])
        if np.isfinite(pct) and pct > 0:
            if pct < 35:
                warnings_list.append(f"⚠️  {dsac['strategy']} only {pct:.1f}% of perfect")
            elif pct > 80:
                warnings_list.append(f"⚠️  {dsac['strategy']} achieves {pct:.1f}% of perfect (unusually high)")
            else:
                print(f"  ✅ {dsac['strategy']}: {pct:.1f}% of perfect")
        else:
            warnings_list.append(f"⚠️  {dsac['strategy']} percent-of-perfect undefined (perfect=0 or missing)")

    # Rough ranges (scaled) — informational only, does not affect results
    print("\n✓ Check 3: Perfect & Naive rough ranges")
    perfect_annual = perfect['mean_period_profit'] * (365 if perfect.get('frequency') == 'D' else perfect['annual_periods'])
    scale = safe_ratio(capacity_from_context(), 150.0)
    lo, hi = 500_000 * scale, 1_500_000 * scale
    if perfect_annual > hi:
        warnings_list.append(f"⚠️  Perfect Foresight ${perfect_annual:,.0f}/year seems high (~${lo:,.0f}-${hi:,.0f})")
    elif perfect_annual < lo:
        warnings_list.append(f"⚠️  Perfect Foresight ${perfect_annual:,.0f}/year seems low")
    else:
        print(f"  ✅ Perfect Foresight ${perfect_annual:,.0f}/year is reasonable")

    naive_annual = naive['mean_period_profit'] * (365 if naive.get('frequency') == 'D' else naive['annual_periods'])
    lo_n, hi_n = 100_000 * scale, 400_000 * scale
    if naive_annual > hi_n:
        warnings_list.append(f"⚠️  Naive Arbitrage ${naive_annual:,.0f}/year seems high (~${lo_n:,.0f}-${hi_n:,.0f})")
    elif naive_annual < 0.25 * lo_n:
        warnings_list.append(f"⚠️  Naive Arbitrage ${naive_annual:,.0f}/year seems low")
    else:
        print(f"  ✅ Naive Arbitrage ${naive_annual:,.0f}/year is reasonable")

    print("\n" + "=" * 70)
    if issues:
        print("❌ CRITICAL ISSUES DETECTED:")
        for issue in issues:
            print(f"   {issue}")
    if warnings_list:
        print("\n⚠️  WARNINGS:")
        for warning in warnings_list:
            print(f"   {warning}")
    if not issues and not warnings_list:
        print("✅ All validation checks passed!")
    print("=" * 70)

    return len(issues) == 0


# ---------------------- Visualization & Summary ----------------------

def plot_benchmark_comparison(all_metrics, output_dir: Path):
    """Create comparison visualization without Sharpe."""
    print("\n📊 Creating visualizations...")

    strategies = [m['strategy'] for m in all_metrics]
    total_profits = [m['total_profit'] for m in all_metrics]
    mean_profits = [m['mean_period_profit'] for m in all_metrics]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('DSAC Performance vs Benchmarks', fontsize=16, fontweight='bold', y=0.995)

    # Colors
    colors = []
    for strategy in strategies:
        if 'Perfect' in strategy: colors.append('#2ECC71')
        elif 'Naive' in strategy: colors.append('#E74C3C')
        else: colors.append('#3498DB')

    # 1) Total Profit
    ax1 = axes[0, 0]
    bars = ax1.bar(range(len(strategies)), total_profits, color=colors, alpha=0.85, edgecolor='black', linewidth=1.2)
    ax1.set_xticks(range(len(strategies))); ax1.set_xticklabels(strategies, rotation=45, ha='right')
    ax1.set_ylabel('Total Profit (NZ$)', fontweight='bold')
    ax1.set_title('Total Profit Comparison', fontweight='bold')
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
    ax1.grid(True, alpha=0.3, axis='y')
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., h, f'${h/1000:.0f}K', ha='center', va='bottom', fontsize=9)

    # 2) Mean Profit per Period (replaces Sharpe)
    ax2 = axes[0, 1]
    bars = ax2.bar(range(len(strategies)), mean_profits, color=colors, alpha=0.85, edgecolor='black', linewidth=1.2)
    ax2.set_xticks(range(len(strategies))); ax2.set_xticklabels(strategies, rotation=45, ha='right')
    ax2.set_ylabel('Mean Profit per Period (NZ$)', fontweight='bold')
    ax2.set_title('Mean Profit per Period', fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., h, f'${h:,.0f}', ha='center', va='bottom', fontsize=9)

    # 3) % of Perfect
    ax3 = axes[1, 0]
    perfect = next((m for m in all_metrics if 'Perfect' in m['strategy']), None)
    perfect_profit = perfect['total_profit'] if perfect is not None else 0.0
    pct_of_perfect = [(safe_ratio(m['total_profit'], perfect_profit) * 100.0) for m in all_metrics]
    bars = ax3.barh(range(len(strategies)), pct_of_perfect, color=colors, alpha=0.85, edgecolor='black', linewidth=1.2)
    ax3.set_yticks(range(len(strategies))); ax3.set_yticklabels(strategies)
    ax3.set_xlabel('% of Perfect Foresight', fontweight='bold')
    ax3.set_title('Performance Relative to Perfect', fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='x')
    ax3.axvline(x=100, color='green', linestyle='--', linewidth=2, alpha=0.7)
    ax3.axvline(x=40, color='orange', linestyle='--', linewidth=1, alpha=0.6, label='Target 40%')
    ax3.axvline(x=70, color='orange', linestyle='--', linewidth=1, alpha=0.6, label='Target 70%')
    ax3.legend()
    for bar in bars:
        w = bar.get_width()
        ax3.text(w, bar.get_y() + bar.get_height()/2., f'{w:.1f}%', ha='left', va='center', fontsize=9)

    # 4) Rankings text (by total profit)
    ax4 = axes[1, 1]; ax4.axis('off')
    sorted_by_profit = sorted(all_metrics, key=lambda x: x['total_profit'], reverse=True)

    ranking_text = "🏆 STRATEGY RANKINGS (by Total Profit)\n" + "=" * 50 + "\n\n"
    for i, m in enumerate(sorted_by_profit, 1):
        ranking_text += f"{i}. {m['strategy']:<25} ${m['total_profit']:,.0f}\n"

    ax4.text(0.1, 0.5, ranking_text, transform=ax4.transAxes, fontsize=9,
             verticalalignment='center', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))

    plt.tight_layout()
    output_path = output_dir / 'benchmark_comparison_fixed.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   ✅ Saved: {output_path}")
    plt.close()


def create_summary_table(all_metrics, output_dir: Path):
    """Create CSV summary without Sharpe."""
    print("\n📋 Creating Summary Table...")

    df = pd.DataFrame(all_metrics).copy()
    keep = ['strategy', 'total_profit', 'mean_period_profit', 'std_period_profit',
            'frequency', 'annual_periods', 'active_periods']
    for col in keep:
        if col not in df.columns:
            df[col] = np.nan
    num_cols = [c for c in keep if c not in ['strategy', 'frequency']]
    df[num_cols] = df[num_cols].round(6)

    perfect = df[df['strategy'].str.contains('Perfect', case=False)]
    naive = df[df['strategy'].str.contains('Naive', case=False)]
    perfect_profit = float(perfect['total_profit'].iloc[0]) if len(perfect) else 0.0
    naive_profit = float(naive['total_profit'].iloc[0]) if len(naive) else 0.0

    df['pct_of_perfect'] = [safe_ratio(v, perfect_profit) * 100.0 for v in df['total_profit']]
    df['vs_naive'] = [safe_ratio(v, naive_profit) for v in df['total_profit']]
    df['pct_of_perfect'] = df['pct_of_perfect'].round(2)
    df['vs_naive'] = df['vs_naive'].round(3)

    output_path = output_dir / 'benchmark_comparison_fixed.csv'
    df[keep + ['pct_of_perfect', 'vs_naive']].to_csv(output_path, index=False)
    print(f"   ✅ Saved: {output_path}")

    return df


# ---------------------- CLI ----------------------

def main():
    parser = argparse.ArgumentParser(
        description='Performance Benchmark Comparison'
    )
    parser.add_argument('--dsac_files', '-f', nargs='+', required=True,
                        help='List of DSAC evaluation CSV files (each with timestamp, profit)')
    parser.add_argument('--dsac_labels', '-l', nargs='+', required=True,
                        help='Labels for each DSAC strategy (same length as files)')
    parser.add_argument('--prices', '-p', required=True,
                        help='Price data CSV including timestamp and price_NZ$/MWh (or similar)')
    parser.add_argument('--output_dir', '-o', default='./benchmark_analysis_fixed',
                        help='Output directory')

    # Battery & physics
    parser.add_argument('--capacity_mwh', type=float, default=150.0, help='Battery capacity (MWh)')
    parser.add_argument('--charge_rate', type=float, default=50.0, help='Charge/discharge power limit (MW)')
    parser.add_argument('--rte', '--efficiency', dest='rte', type=float, default=0.95,
                        help='Round-trip efficiency (E_out = rte * E_in)')

    # Frequency / annual periods (used only for mean statistics and validation hints)
    parser.add_argument('--sharpe_freq', choices=['D', 'W', 'M'], default='D',
                        help='Working frequency for aggregation: Daily/Weekly/Monthly')
    parser.add_argument('--annualize_by', choices=['calendar', 'active', 'none'], default='calendar',
                        help='(kept for compatibility; affects validation prints only)')
    parser.add_argument('--annual_days', type=int, default=None,
                        help='Override annual periods (default 365/52/12 for D/W/M)')

    parser.add_argument('--debug', action='store_true', help='Enable debug output')

    args = parser.parse_args()
    if len(args.dsac_files) != len(args.dsac_labels):
        raise ValueError("Number of --dsac_files must match number of --dsac_labels.")

    # Output dir
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Annual periods by frequency
    ann_periods = args.annual_days if args.annual_days is not None else annual_periods_default(args.sharpe_freq)

    print("\n" + "=" * 70)
    print("📊 PERFORMANCE BENCHMARK COMPARISON")
    print("=" * 70)
    print("Frequency:")
    print(f"   Working freq  : {args.sharpe_freq}  (annual periods = {ann_periods})")
    print(f"   Annualize by  : {args.annualize_by}  (for validation prints only)")
    print("Battery:")
    print(f"   Capacity={args.capacity_mwh} MWh, Power={args.charge_rate} MW, RTE={args.rte}\n")

    # Load price data
    print("📂 Loading price data...")
    prices_df = pd.read_csv(args.prices)
    prices_df = normalize_columns(prices_df)
    print(f"   ✅ Loaded {len(prices_df)} price records")
    print(f"   Date range: {prices_df['timestamp'].min()} to {prices_df['timestamp'].max()}")
    print(f"   Total days: {prices_df['timestamp'].dt.date.nunique()}")

    # Calculate benchmarks
    print("\n🎯 Calculating benchmarks...")
    perfect_metrics = calculate_perfect_foresight_benchmark(
        prices_df, args.capacity_mwh, args.charge_rate, args.rte,
        price_col='price_NZ$/MWh',
        annualize_by=args.annualize_by,
        annual_periods=ann_periods,
        freq_code=args.sharpe_freq,
        debug=args.debug
    )
    print(f"   ✅ Perfect Foresight: ${perfect_metrics['total_profit']:,.0f}")

    naive_metrics = calculate_naive_arbitrage_benchmark(
        prices_df, args.capacity_mwh, args.charge_rate, args.rte,
        price_col='price_NZ$/MWh',
        annualize_by=args.annualize_by,
        annual_periods=ann_periods,
        freq_code=args.sharpe_freq,
        debug=args.debug
    )
    print(f"   ✅ Naive Arbitrage:  ${naive_metrics['total_profit']:,.0f}")

    # Load DSAC metrics
    dsac_metrics = load_dsac_metrics(
        args.dsac_files, args.dsac_labels,
        annualize_by=args.annualize_by,
        annual_periods=ann_periods,
        freq_code=args.sharpe_freq,
        debug=args.debug
    )

    # Combine all metrics
    all_metrics = [perfect_metrics] + dsac_metrics + [naive_metrics]

    # Validate (based on profits)
    valid = validate_results(all_metrics, debug=True)

    # Visuals & tables
    plot_benchmark_comparison(all_metrics, output_dir)
    _ = create_summary_table(all_metrics, output_dir)

    # Print summary
    print("\n" + "=" * 70)
    print("📊 BENCHMARK SUMMARY (No Sharpe)")
    print("=" * 70)
    print(f"\n🎯 Theoretical Bounds:")
    print(f"   Perfect Foresight: ${perfect_metrics['total_profit']:>12,.0f}")
    print(f"   Naive Arbitrage:   ${naive_metrics['total_profit']:>12,.0f}")

    print(f"\n🤖 DSAC Strategies:")
    for m in dsac_metrics:
        pct_perfect = 100.0 * safe_ratio(m['total_profit'], perfect_metrics['total_profit'])
        vs_naive = safe_ratio(m['total_profit'], naive_metrics['total_profit'])
        print(f"   {m['strategy']:<25} ${m['total_profit']:>10,.0f}")
        print(f"      → {pct_perfect:>5.1f}% of perfect, {vs_naive:>4.2f}x naive")

    if dsac_metrics:
        best_dsac = max(dsac_metrics, key=lambda x: x['total_profit'])
        eff = 100.0 * safe_ratio(best_dsac['total_profit'], perfect_metrics['total_profit'])
        add = safe_ratio(best_dsac['total_profit'], naive_metrics['total_profit'])
        print(f"\n🏆 Best DSAC Strategy (by Total Profit): {best_dsac['strategy']}")
        print(f"   Value Added: {add:.2f}x naive")
        print(f"   Efficiency:  {eff:.1f}% of theoretical max")

    print("\n" + "=" * 70)
    if valid:
        print("✅ BENCHMARK COMPARISON COMPLETE - RESULTS VALIDATED!")
    else:
        print("⚠️  BENCHMARK COMPARISON COMPLETE - PLEASE REVIEW WARNINGS!")
    print("=" * 70)
    print(f"\n📁 Results saved to: {output_dir.absolute()}")
    print("\nGenerated files:")
    print("   1. benchmark_comparison_fixed.png - Visualization (no Sharpe)")
    print("   2. benchmark_comparison_fixed.csv - Summary table (no Sharpe)")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
