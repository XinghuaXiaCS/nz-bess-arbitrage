# -*- coding: utf-8 -*-
"""
epf_quantile_battery.py
- ordata -> feature -> LightGBM -> priceforecast
- forecastpricebatteryarbitrage -> P&L -> computeVaR -> 
 rows
 # 1) dataOTA,BEN node2000hours
  python epf_quantile_battery.py --mode synth --nodes OTA,BEN --hours 2000 --quantiles 0.1,0.5,0.9

 # 2) datanodeCSV colsts, price
  python epf_quantile_battery.py --mode real --real_csv data/prices.csv --price_col price

output
 - ./debug/* dataand
 - ./outputs/plots/*.png andbatterydischarge
 - modelevalP&L VaR
"""

import os, json, argparse, math
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

import matplotlib.pyplot as plt
plt.rcParams["figure.figsize"] = (12,4)

try:
    from lightgbm import LGBMRegressor
except Exception as e:
 raise SystemExit(" LightGBM: pip install lightgbm")

# ============== ==============
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def save_schema_and_sample(df: pd.DataFrame, name: str, outdir: str):
    ensure_dir(outdir)
    meta = {
        "type": "DataFrame",
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "head5": df.head(5).to_dict(orient="list")
    }
    with open(os.path.join(outdir, f"{name}__schema.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    df.head(200).to_csv(os.path.join(outdir, f"{name}__sample.csv"), index=False)

def sin_cos_time_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    h = idx.hour.values
    dow = idx.dayofweek.values
    doy = idx.dayofyear.values
    out = pd.DataFrame(index=idx)
    out["hour_sin"] = np.sin(2*np.pi*h/24)
    out["hour_cos"] = np.cos(2*np.pi*h/24)
    out["dow_sin"]  = np.sin(2*np.pi*dow/7)
    out["dow_cos"]  = np.cos(2*np.pi*dow/7)
    out["doy_sin"]  = np.sin(2*np.pi*doy/366)
    out["doy_cos"]  = np.cos(2*np.pi*doy/366)
    return out

# ============== data ==============
def make_synth_panel(hours: int, nodes: List[str], seed: int = 42) -> pd.DataFrame:
 """ts index colsfeature + price_NODE cols"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", periods=hours, freq="H", tz="Pacific/Auckland")
    t = np.arange(hours)

 # 
    season = 10*np.sin(2*np.pi*t/(365*24)) + 5*np.cos(2*np.pi*t/(365*24))
    hour_cos = np.cos(2*np.pi*(t%24)/24)
    dow_sin  = np.sin(2*np.pi*((t//24)%7)/7)
    hydro    = 1000 + 50*np.cumsum(rng.normal(0,0.02,size=hours)) + 80*np.sin(2*np.pi*t/(180*24))
    load     = 3000 + 200*hour_cos + 150*np.cos(2*np.pi*((t//24)%7)/7) + 60*season + rng.normal(0,80,size=hours)

    base = sin_cos_time_features(idx)
    base["hydro"] = hydro
    base["load"]  = load

 # priceAR + 
    panel = base.copy()
    for n, node in enumerate(nodes):
        ar = np.zeros(hours)
        noise = rng.normal(0, 6 + 1.5*n, size=hours)
        for i in range(hours):
            ex = (0.015*load[i] - 0.03*hydro[i] + 20*hour_cos[i] + 8*dow_sin[i] + 25*season[i] + 50 + 5*n)
            ar[i] = (0.6*ar[i-1] if i>0 else 50) + (0.3*ar[i-24] if i>=24 else 50) + ex/100 + noise[i]
        panel[f"price_{node}"] = ar

    panel.index.name = "ts"
    return panel.reset_index()

def show_and_dump_synth(panel: pd.DataFrame):
 print("==== data ====")
    print(panel.info())
    print(panel.head(5))
    save_schema_and_sample(panel, "panel_synth", "./debug")


# ============== data ==============
def load_real_csv(path: str, ts_col: str = "ts", price_col: str = "price") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[ts_col])
    df = df[[ts_col, price_col]].dropna().copy()
    df = df.sort_values(ts_col)
    df.rename(columns={ts_col: "ts", price_col: f"price_REAL"}, inplace=True)
 # featurecan join //
    cal = sin_cos_time_features(pd.DatetimeIndex(df["ts"]))
    df = df.set_index("ts").join(cal).reset_index()
    return df

# ============== featurenode ==============
def build_supervised_one_node(df: pd.DataFrame, price_col: str, horizon: int = 1) -> Tuple[pd.DataFrame, pd.Series]:
    """
 df: ts + feature + price_col
 Xnotcurrentand y horizon hoursprice
    """
    df = df.copy()
    df = df.set_index("ts").sort_index()
 # 
    lags = [1, 24, 168]
    for L in lags:
        df[f"{price_col}_lag{L}"] = df[price_col].shift(L)

 # 
    y = df[price_col].shift(-horizon).rename("y")

 # trainfeaturenot price_colcurrent
    X = df.drop(columns=[price_col])
 # 
    max_lag = max(lags)
    if horizon > 0:
        X = X.iloc[max_lag:-horizon]
        y = y.iloc[max_lag:-horizon]
    else:
        X = X.iloc[max_lag:]
        y = y.iloc[max_lag:]

 # NA cols
    X = X.loc[:, X.notna().any()]
 # NA 
    X = X.fillna(method="ffill").fillna(method="bfill")
    return X.reset_index(), y.reset_index(drop=True)

# ============== LightGBM ==============
def train_lgbm_quantiles(X_train: pd.DataFrame, y_train: pd.Series,
                         quantiles: List[float], seed: int = 42,
                         params: Optional[Dict] = None) -> Dict[float, LGBMRegressor]:
    models = {}
    base = dict(
        n_estimators=600, learning_rate=0.05, num_leaves=64, subsample=0.9,
        colsample_bytree=0.9, min_child_samples=20, random_state=seed
    )
    if params:
        base.update(params)
 # LightGBM train
    for q in quantiles:
        m = LGBMRegressor(objective="quantile", alpha=q, **base)
        m.fit(X_train.drop(columns=["ts"]), y_train)
        models[q] = m
    return models

def predict_quantiles(models: Dict[float, LGBMRegressor], X: pd.DataFrame) -> pd.DataFrame:
    qs = sorted(models.keys())
    preds = []
    for q in qs:
        p = models[q].predict(X.drop(columns=["ts"]))
        preds.append(p)
    pred = np.vstack(preds).T  # (N, Q)
 # 
    pred = np.maximum.accumulate(pred, axis=1)
    out = pd.DataFrame(pred, columns=[f"q{int(q*100)}" for q in qs])
    out.insert(0, "ts", X["ts"].values)
    return out

# ============== eval + VaRarbitrageP&L ==============
def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    diff = y_true - y_pred
    return np.mean(np.maximum(q*diff, (q-1)*diff))

def daily_var(pnl_series: pd.Series, alpha: float = 0.05) -> float:
 """VaR: P&L alpha isloss valueVaR = -quantile_alpha(P&L)"""
    q = pnl_series.quantile(alpha)
    return -float(q)

# ============== batteryarbitrage ==============
def plan_battery_dp(prices: np.ndarray,
                    energy_mwh: float = 2.0,
                    power_mw: float = 1.0,
                    roundtrip_eff: float = 0.9,
                    soc0: float = 0.5,
                    salvage_coef: float = 1.0,
                    action_steps: int = 11) -> Dict[str, np.ndarray]:
    """
 pricepathforecast DP 
 prices: 1D arrayhours/MWh
 : energy_mwh: power_mwefficiency: η_rt
 soc0: initialSOCsalvage_coef: p_T * coef 
 dict schedule (/discharge)socE_in/outrevenue_pred
    """
    T = len(prices)
 K = 101 # SOC 
    dt = 1.0
    eff_c = math.sqrt(roundtrip_eff)
    eff_d = math.sqrt(roundtrip_eff)

 # 
    E_grid = np.linspace(0, energy_mwh, K)

 # MWaschargeasdischarge
    A = np.linspace(-power_mw, power_mw, action_steps)

 # valuefunction
    V = np.zeros((T+1, K))
 # V[T, s] = salvage_coef * price_T * E
    V[T, :] = salvage_coef * prices[-1] * E_grid

 # strategy
 Pi = np.zeros((T, K)) # 
    Next = np.zeros((T, K), dtype=int)

    for t in range(T-1, -1, -1):
        p = prices[t]
        for si, E in enumerate(E_grid):
            best_val = -1e18
            best_ai, best_sj = 0, si
            for ai, a in enumerate(A):
                if a >= 0:
 # discharge E_out = a*dt
                    E_out = min(a*dt, power_mw*dt)
 # battery = E_out/eff_d
                    E_need = E_out/eff_d
 if E_need > E: # SOC not
                        continue
                    E_next = E - E_need
                    reward = p * E_out
                else:
 # charge E_in = (-a)*dt
                    E_in = min((-a)*dt, power_mw*dt)
 # battery = eff_c * E_in
                    E_add = eff_c * E_in
                    if E + E_add > energy_mwh + 1e-9:
                        continue
                    E_next = E + E_add
                    reward = -p * E_in
 # to 
                sj = int(np.clip(round((E_next/energy_mwh)*(K-1)), 0, K-1))
                val = reward + V[t+1, sj]
                if val > best_val:
                    best_val = val; best_ai = ai; best_sj = sj
            V[t, si] = best_val
            Pi[t, si] = best_ai
            Next[t, si] = best_sj

 # to schedule
    s0 = int(np.clip(round(soc0*(K-1)), 0, K-1))
    power = np.zeros(T)
    soc   = np.zeros(T+1)
    soc[0] = E_grid[s0] / energy_mwh

    si = s0
    revenue_pred = 0.0
    E_in  = np.zeros(T)
    E_out = np.zeros(T)
    for t in range(T):
        ai = int(Pi[t, si])
        a  = A[ai]
        power[t] = a
        p = prices[t]
        if a >= 0:
            Eout = min(a*dt, power_mw*dt)
            Eneed = Eout/eff_d
            E_next = E_grid[si] - Eneed
            revenue_pred += p*Eout
            E_out[t] = Eout
        else:
            Ein = min((-a)*dt, power_mw*dt)
            Eadd = eff_c*Ein
            E_next = E_grid[si] + Eadd
            revenue_pred += -p*Ein
            E_in[t] = Ein
        sj = Next[t, si]
        soc[t+1] = E_grid[sj] / energy_mwh
        si = sj

    return dict(power=power, soc=soc, E_in=E_in, E_out=E_out,
                revenue_pred=revenue_pred)

def simulate_pnl_with_realized(prices_real: np.ndarray,
                               E_in: np.ndarray, E_out: np.ndarray) -> np.ndarray:
 """price p*E_in p*E_outhours P&L"""
    return prices_real*E_out - prices_real*E_in

# ============== ==============
def plot_price_quantiles_with_schedule(ts: pd.Series,
                                       qdf: pd.DataFrame,
                                       price_real: Optional[pd.Series],
                                       power: np.ndarray, soc: np.ndarray,
                                       title: str, outpath: str):
    ensure_dir(os.path.dirname(outpath))
    fig, ax = plt.subplots(2, 1, figsize=(12,6), sharex=True)

 # priceand
    ax0 = ax[0]
    qs = [c for c in qdf.columns if c.startswith("q")]
    qs_sorted = sorted(qs, key=lambda s:int(s[1:]))
    if len(qs_sorted) >= 2:
        ax0.fill_between(ts, qdf[qs_sorted[0]], qdf[qs_sorted[-1]], alpha=0.15, label=f"{qs_sorted[0]}–{qs_sorted[-1]}")
    if "q50" in qdf.columns:
        ax0.plot(ts, qdf["q50"], label="q50 (median)")
    else:
        ax0.plot(ts, qdf[qs_sorted[len(qs_sorted)//2]], label="median (approx)")

    if price_real is not None:
        ax0.plot(ts, price_real.values, alpha=0.6, label="realized")

    ax0.set_ylabel("Price")
    ax0.legend(loc="best")
    ax0.grid(True, alpha=0.3)

 # andSOC
    ax1 = ax[1]
    ax1.plot(ts, power, label="Power(+discharge/-charge) MW")
    ax1_t = ax1.twinx()
    ax1_t.plot(ts, soc[1:], label="SOC", linestyle="--")
    ax1.set_ylabel("Power (MW)")
    ax1_t.set_ylabel("SOC")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")
    ax1_t.legend(loc="upper right")

    fig.suptitle(title)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(outpath, dpi=140)
    plt.close(fig)

# ============== ==============
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="synth", choices=["synth","real"])
    ap.add_argument("--nodes", type=str, default="OTA,BEN")
    ap.add_argument("--hours", type=int, default=2000)
 ap.add_argument("--real_csv", type=str, default=None, help="dataCSV ts, price colsor --price_col")
    ap.add_argument("--price_col", type=str, default="price")
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--quantiles", type=str, default="0.1,0.5,0.9")
    ap.add_argument("--seed", type=int, default=42)

    # Battery parameters
 ap.add_argument("--cap_mwh", type=float, default=2.0, help="battery MWh")
 ap.add_argument("--pmax_mw", type=float, default=1.0, help="battery MW")
 ap.add_argument("--eta_rt", type=float, default=0.9, help="efficiency")
 ap.add_argument("--soc0", type=float, default=0.5, help="initialSOC [0,1]")
 ap.add_argument("--salvage_coef", type=float, default=1.0, help="")
 ap.add_argument("--action_steps", type=int, default=11, help="")

 # 
 ap.add_argument("--plot_hours", type=int, default=240, help="hours 10")

    args = ap.parse_args()
    np.random.seed(args.seed)

    if args.mode == "synth":
        nodes = [s.strip() for s in args.nodes.split(",") if s.strip()]
        panel = make_synth_panel(hours=args.hours, nodes=nodes, seed=args.seed)
 show_and_dump_synth(panel) # 

 # nodetrainandarbitragenodecancycle
        price_col = f"price_{nodes[0]}"
        X, y = build_supervised_one_node(panel[["ts"] + [c for c in panel.columns if c!="ts"]], price_col, args.horizon)

    else:  # real
        if not args.real_csv or not os.path.exists(args.real_csv):
 raise SystemExit(" --real_csv path ts and price colsor --price_col ")
        df = load_real_csv(args.real_csv, ts_col="ts", price_col=args.price_col)
 # data
 print("==== data ====")
        print(df.head(5))
        save_schema_and_sample(df, "panel_real", "./debug")

        price_col = "price_REAL"
        X, y = build_supervised_one_node(df, price_col, args.horizon)

 # train/test20% astest
    N = len(X)
    n_test = max(1, int(0.2*N))
    X_train, y_train = X.iloc[:-n_test].reset_index(drop=True), y.iloc[:-n_test].reset_index(drop=True)
    X_test,  y_test  = X.iloc[-n_test:].reset_index(drop=True), y.iloc[-n_test:].reset_index(drop=True)

 # train LightGBM 
    qs = [float(s) for s in args.quantiles.split(",")]
    models = train_lgbm_quantiles(X_train, y_train, quantiles=qs, seed=args.seed)

 # forecast
 qdf_test = predict_quantiles(models, X_test) # ts, qXX cols
 # medianforecast
    q50_col = "q50" if "q50" in qdf_test.columns else qdf_test.columns[len(qdf_test.columns)//2]
    y_pred_median = qdf_test[q50_col].values
    mae50 = mean_absolute_error(y_test.values, y_pred_median)
    print(f"[Eval] Median MAE = {mae50:.3f}")

 # Pinball losscan
    for q in qs:
        col = f"q{int(q*100)}"
        pl = pinball_loss(y_test.values, qdf_test[col].values, q)
        print(f"[Eval] Pinball loss q={q:.2f} -> {pl:.4f}")

 # ===== batteryarbitrage“forecastprice”DP“price/value” P&L =====
 # forecastpricetest median
    prices_pred = y_pred_median
 # price y_test
    prices_real = y_test.values

    plan = plan_battery_dp(
        prices=prices_pred,
        energy_mwh=args.cap_mwh,
        power_mw=args.pmax_mw,
        roundtrip_eff=args.eta_rt,
        soc0=args.soc0,
        salvage_coef=args.salvage_coef,
        action_steps=args.action_steps
    )

    pnl_hourly = simulate_pnl_with_realized(prices_real, plan["E_in"], plan["E_out"])
    pnl = pd.Series(pnl_hourly, index=pd.to_datetime(X_test["ts"]))

 # & VaR
    daily_pnl = pnl.resample("1D").sum()
    VaR_5 = daily_var(daily_pnl, alpha=0.05)
 print(f"[Risk] P&L VaR 5% = {VaR_5:.2f}valuerisk")

 # ===== args.plot_hours hours=====
    K = min(args.plot_hours, len(X_test))
    ts_plot = pd.to_datetime(X_test["ts"].iloc[-K:])
    qdf_plot = qdf_test.iloc[-K:].set_index("ts")
    price_real_plot = pd.Series(prices_real[-K:], index=ts_plot)

    plot_price_quantiles_with_schedule(
        ts=ts_plot,
        qdf=qdf_plot,
        price_real=price_real_plot,
        power=plan["power"][-K:],
 soc=plan["soc"][-K-1:], # soc = T+1
        title=f"Price quantiles & battery schedule (last {K}h)",
        outpath="./outputs/plots/price_quantiles_battery.png"
    )
 print("[OK] alreadysave./outputs/plots/price_quantiles_battery.png")

 # outputarrayto ./outputs
    ensure_dir("./outputs")
    pd.DataFrame({
        "ts": pd.to_datetime(X_test["ts"]),
        "price_pred_median": prices_pred,
        "price_real": prices_real,
        "pnl_hourly": pnl_hourly
    }).to_csv("./outputs/test_preds_and_pnl.csv", index=False)
    daily_pnl.to_csv("./outputs/daily_pnl.csv", header=["daily_pnl"])
 print("[OK] resultsalreadysave./outputs/test_preds_and_pnl.csv, ./outputs/daily_pnl.csv")

if __name__ == "__main__":
    main()
