# -*- coding: utf-8 -*-
"""
NZ EPF → SSM + Quantile Residuals → Distributional RL (QR-DQN) — full pipeline (merged)
---------------------------------------------------------------------------------------
Quick start (synthetic):
    python nz_epf_ssm_qr_qrdqn.py --use_synth 1 --nodes OTA,BEN --hours 10000 --make_figs 1

Real CSVs: replace `load_real_or_synth(use_synth=False, ...)` with your readers (EMI/Transpower/NIWA),
align tz to Pacific/Auckland, hourly resampling if needed.
"""

import os, sys, argparse, math, warnings, random
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

# Stats / ML
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.structural import UnobservedComponents

# LightGBM (optional)
try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False
    warnings.warn("lightgbm not installed; fallback to sklearn.QuantileRegressor.")

# Torch for RL
import torch
import torch.nn as nn
import torch.optim as optim

# Gymnasium
import gymnasium as gym
from gymnasium import spaces

# Plot (optional)
import matplotlib.pyplot as plt


# =========================
# Configs
# =========================
@dataclass
class BatteryConfig:
    e_mwh: float = 10.0
    p_mw: float = 2.5
    eta_ch: float = 0.92
    eta_dis: float = 0.92
    soc_min: float = 0.20
    soc_max: float = 0.80
    soc_init: float = 0.50
    degrade_cost_per_mwh: float = 3.0
    terminal_soc_penalty: float = 20.0  # end-of-episode SOC deviation penalty


@dataclass
class RLConfig:
    gamma: float = 0.995
    lr: float = 5e-4
    batch_size: int = 256
    replay_size: int = 100000
    min_replay: int = 5000
    train_steps: int = 30000
    target_tau: float = 0.005
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 15000
    n_quantiles: int = 51
    quantile_kappa: float = 1.0
    seed: int = 42
    risk_mode: str = "mean"      # "mean" or "cvar"
    cvar_alpha: float = 0.25     # tail fraction for CVaR-like selection


@dataclass
class StudyConfig:
    horizon_hours: int = 10000
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    nodes: List[str] = None
    use_synth: bool = True
    price_col_prefix: str = "price_"


# =========================
# Data loader / synthetic
# =========================
def synth_multi_node_prices(nodes: List[str], hours: int, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", periods=hours, freq="h", tz="Pacific/Auckland")
    df = pd.DataFrame(index=idx)
    hod = df.index.hour.values
    dow = df.index.dayofweek.values
    yday = df.index.dayofyear.values

    base = 85 + 10*np.sin(2*np.pi*hod/24.0) + 5*np.cos(2*np.pi*yday/365.0)
    load = 4500 + 600*np.sin(2*np.pi*hod/24.0) + 250*(dow<5) + rng.normal(0,80,size=hours)
    wind_core = 600 + 200*np.sin(2*np.pi*(hod+4)/24.0) + rng.normal(0,70,size=hours)
    wind = np.clip(wind_core, 0, None)  # fix: clip lower bound at 0
    hvdc = rng.normal(0, 200, size=hours)
    storage_pct = 55 + 5*np.sin(2*np.pi*yday/365.0) + rng.normal(0,2,size=hours)
    rain = np.clip(rng.gamma(1.0, 2.0, size=hours) - 1.5, 0, None)

    sys_price = base + 0.02*(load-4500) - 0.01*(wind-600) + 0.3*(55-storage_pct) + rng.normal(0,6,size=hours)
    spikes = (rng.random(size=hours) < 0.01)
    sys_price[spikes] += rng.normal(200, 80, size=np.sum(spikes))
    neg = (rng.random(size=hours) < 0.005)
    sys_price[neg] -= rng.normal(80, 30, size=np.sum(neg))

    for i, node in enumerate(nodes):
        bias = rng.normal(0, 3)
        north = (i < len(nodes)//2)
        price = sys_price + bias + (0.05*hvdc if north else -0.05*hvdc) + rng.normal(0, 2, size=hours)
        df[f"price_{node}"] = price

    df["load_mw"] = load
    df["wind_mw"] = wind
    df["hvdc_mw"] = hvdc
    df["storage_pct"] = storage_pct
    df["rain_mm"] = rain
    return df.reset_index().rename(columns={"index":"ts"})

# ---------- Real-data helpers for EMI monthly CSVs (Jan 2014 style) ----------

def _find_file(basenames, candidates=None):
    """
    Try to find a file among several base directories.
    basenames: list[str] filenames (first that exists wins)
    candidates: optional list of directories to search; defaults to: [ENV:DATA_DIR, script dir, CWD]
    """
    search_dirs = []
    if candidates: search_dirs += [d for d in candidates if d]
    search_dirs += [os.getenv("DATA_DIR", None)]
    search_dirs += [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
    for d in search_dirs:
        if not d: continue
        for b in basenames:
            p = os.path.join(d, b)
            if os.path.exists(p): return p
    raise FileNotFoundError(f"Could not find any of: {basenames} in {search_dirs}")

def _pick_poc_for_node(price_df, node_prefix: str) -> Optional[str]:
    """
    Choose a POC code for a node prefix (e.g., 'OTA' -> 'OTA2201' preferred).
    Fallback: first sorted match.
    """
    all_pocs = sorted(price_df["PointOfConnection"].unique().tolist())
    cands = [p for p in all_pocs if p.startswith(node_prefix)]
    if not cands: return None
    for pref in (f"{node_prefix}2201", f"{node_prefix}1101", f"{node_prefix}2202", f"{node_prefix}1102"):
        if pref in cands: return pref
    return cands[0]

def _emi_price_hourly(price_path: str, poc_map: dict) -> pd.DataFrame:
    """Return hourly NZ-local prices for desired POCs. Columns are POC codes."""
    p = pd.read_csv(price_path)
    p["TradingPeriod"] = p["TradingPeriod"].astype(int)
    p["TradingDate"] = pd.to_datetime(p["TradingDate"])
    p["ts"] = p["TradingDate"] + pd.to_timedelta((p["TradingPeriod"]-1)*30, unit="m")
    p["ts"] = p["ts"].dt.tz_localize("Pacific/Auckland")

    want = [v for v in poc_map.values() if v is not None]
    pv = p[p["PointOfConnection"].isin(want)].pivot_table(
        index="ts", columns="PointOfConnection", values="DollarsPerMegawattHour", aggfunc="mean"
    ).sort_index()
    return pv.resample("H").mean()

def _emi_wide_to_hourly_power(path: str, date_col: str, energy_unit: str = "kWh",
                              filter_func=None, group_keys=None) -> pd.Series:
    """
    Read a 'wide' EMI CSV (TRADING_DATE + TP1..TP48), melt to long, build timestamp,
    convert energy to average power (MW) for each half-hour, then resample to hourly mean.
    filter_func(df_long) -> optional row filter (e.g., Fuel_Code == 'Wind')
    group_keys: optional list of cols to group before summing (default: just timestamp)
    """
    df = pd.read_csv(path)
    tp_cols = [c for c in df.columns if c.upper().startswith("TP")]
    long = df.melt(id_vars=[c for c in df.columns if c not in tp_cols],
                   value_vars=tp_cols, var_name="TP", value_name="kWh")
    long["kWh"] = pd.to_numeric(long["kWh"], errors="coerce")
    long = long.dropna(subset=["kWh"])

    # Parse trading date (accepts d/m/Y or ISO)
    try:
        long[date_col] = pd.to_datetime(long[date_col], format="%d/%m/%Y")
    except Exception:
        long[date_col] = pd.to_datetime(long[date_col])

    long["TPnum"] = long["TP"].str.extract(r"(\d+)").astype(int)
    long["ts"] = long[date_col] + pd.to_timedelta((long["TPnum"]-1)*30, unit="m")
    long["ts"] = long["ts"].dt.tz_localize("Pacific/Auckland")

    if filter_func is not None:
        long = filter_func(long)

    # Convert to MW (kWh over 0.5h → 2 * kWh; then /1000 to MW)
    long["mw"] = 2.0 * long["kWh"] / 1000.0

    if group_keys:
        grp = long.groupby(group_keys + ["ts"])["mw"].sum()
        ser = grp.groupby("ts").sum()
    else:
        ser = long.groupby("ts")["mw"].sum()

    return ser.sort_index().resample("H").mean()

def _taupo_storage_pct_hourly(path: str, month_start: str, month_end: str) -> pd.Series:
    """
    Lake Taupō active storage → hourly → 0-100 scaled within the month.
    """
    d = pd.read_csv(path)
    d["ts"] = pd.to_datetime(d["Date"] + " " + d["Time"])
    d["ts"] = d["ts"].dt.tz_localize("Pacific/Auckland")
    d = d.set_index("ts").sort_index()

    start = pd.Timestamp(month_start, tz="Pacific/Auckland")
    end   = pd.Timestamp(month_end,   tz="Pacific/Auckland")
    m = d.loc[start:end]
    if m.empty:
        # fallback: whole file then slice to month after resample
        m = d

    hourly = m["Active storage (Mm³)"].resample("H").ffill().bfill()
    # if we included extra, slice to month window
    hourly = hourly.loc[start:end]

    smin, smax = hourly.min(), hourly.max()
    pct = (hourly - smin) / (smax - smin + 1e-9) * 100.0
    return pct

def load_real_or_synth(use_synth: bool, nodes: List[str], hours: int) -> pd.DataFrame:
    """
    Real data loader for EMI monthly CSVs (like the 201401_* files you shared).
    Produces columns:
        ts, price_NODE..., load_mw, wind_mw, hvdc_mw, storage_pct
    """
    if use_synth:
        return synth_multi_node_prices(nodes, hours)

    # ---- 1) locate files (names exactly as you provided) ----
    price_path = _find_file(["data/emi_prices_raw/201401_FinalEnergyPrices.csv"])
    grid_imp_path = _find_file(["data/emi_grid_raw/201401_Grid_import.csv"])
    gen_md_path = _find_file(["data/emi_generation_md_raw/201401_Generation_MD.csv"])
    hvdc_path = _find_file(["data/emi_hvdc_raw/201401_HVDC_flows.csv"])
    taupo_path = _find_file(["data/emi_hydro_storage/NI_TPO_Storage_LakeTaupo.csv"])

    # ---- 2) build node→POC mapping from price file ----
    price_df_sample = pd.read_csv(price_path, nrows=10000)  # sample enough to list POCs
    poc_map = {}
    for nd in nodes:
        poc_map[nd] = _pick_poc_for_node(price_df_sample.rename(columns={"PointOfConnection":"PointOfConnection"}),
                                         nd)
    # safety: if node not found, leave None; we'll drop it later
    if any(v is None for v in poc_map.values()):
        missing = [k for k,v in poc_map.items() if v is None]
        print(f"[warn] Could not find POCs for nodes: {missing} — these nodes will be skipped.")

    # ---- 3) prices → hourly by POC ----
    price_hourly = _emi_price_hourly(price_path, poc_map)  # columns are POC codes
    # Assemble a base frame indexed by hourly timestamps (Jan 2014 has 744 hours)
    base = pd.DataFrame(index=price_hourly.index)

    # Map POC columns to price_NODE columns
    for node, poc in poc_map.items():
        if poc is None: continue
        col = price_hourly.get(poc)
        if col is None or col.isna().all():
            print(f"[warn] No price data for POC {poc}; skipping node {node}.")
            continue
        base[f"price_{node}"] = col

    # If none of the nodes mapped, bail out
    price_cols = [c for c in base.columns if c.startswith("price_")]
    if not price_cols:
        raise RuntimeError("No price columns constructed — check node prefixes vs POC list.")

    # ---- 4) system load (sum grid imports) → MW hourly ----
    load_hourly = _emi_wide_to_hourly_power(
        grid_imp_path, date_col="TRADING_DATE",
        filter_func=None, group_keys=None  # sum across all POCs
    )

    # ---- 5) system wind generation → MW hourly ----
    wind_hourly = _emi_wide_to_hourly_power(
        gen_md_path, date_col="Trading_date",
        filter_func=lambda df: df[df["Fuel_Code"].str.lower() == "wind"],
        group_keys=None
    )

    # ---- 6) HVDC net export @ Benmore (X - I) → MW hourly ----
    # melt HVDC and compute net BEN2201 (export positive) per half-hour, then hourly mean
    hvdc_df = pd.read_csv(hvdc_path)
    tp_cols = [c for c in hvdc_df.columns if c.upper().startswith("TP")]
    hvdc_long = hvdc_df.melt(id_vars=[c for c in hvdc_df.columns if c not in tp_cols],
                             value_vars=tp_cols, var_name="TP", value_name="kWh")
    hvdc_long["kWh"] = pd.to_numeric(hvdc_long["kWh"], errors="coerce")
    hvdc_long = hvdc_long.dropna(subset=["kWh"])
    try:
        hvdc_long["TRADING_DATE"] = pd.to_datetime(hvdc_long["TRADING_DATE"], format="%d/%m/%Y")
    except Exception:
        hvdc_long["TRADING_DATE"] = pd.to_datetime(hvdc_long["TRADING_DATE"])
    hvdc_long["TPnum"] = hvdc_long["TP"].str.extract(r"(\\d+)").astype(int)
    hvdc_long["ts"] = hvdc_long["TRADING_DATE"] + pd.to_timedelta((hvdc_long["TPnum"]-1)*30, unit="m")
    hvdc_long["ts"] = hvdc_long["ts"].dt.tz_localize("Pacific/Auckland")

    ben = hvdc_long[hvdc_long["POC"]=="BEN2201"]
    ben_pivot = ben.pivot_table(index="ts", columns="FLOW_DIRECTION", values="kWh", aggfunc="sum").fillna(0.0)
    hvdc_halfhour_mw = 2.0 * (ben_pivot.get("X", 0.0) - ben_pivot.get("I", 0.0)) / 1000.0
    hvdc_hourly = hvdc_halfhour_mw.sort_index().resample("H").mean()

    # ---- 7) Taupō storage → hourly % (0-100, within month) ----
    # (use the visible month range from price index)
    month_start = base.index.min().strftime("%Y-%m-%d 00:00:00")
    month_end   = base.index.max().strftime("%Y-%m-%d 23:59:59")
    storage_pct = _taupo_storage_pct_hourly(taupo_path, month_start, month_end)

    # ---- 8) merge & clean ----
    df = base.copy()
    df["load_mw"]     = load_hourly.reindex(df.index).interpolate().bfill().ffill()
    df["wind_mw"]     = wind_hourly.reindex(df.index).interpolate().bfill().ffill()
    df["hvdc_mw"]     = hvdc_hourly.reindex(df.index).interpolate().bfill().ffill()
    df["storage_pct"] = storage_pct.reindex(df.index).bfill().ffill()

    # Keep only the last `hours` rows if requested
    if hours is not None and hours > 0 and len(df) > hours:
        df = df.tail(hours)

    # Reset index to 'ts' column for the rest of the pipeline
    df = df.reset_index().rename(columns={"ts":"ts"})

    # Nice log for POC mapping
    used = {node: poc for node, poc in poc_map.items() if f"price_{node}" in df.columns}
    print("[info] Price POC mapping used:", used)
    print(f"[info] Final merged shape: {df.shape}; columns: {list(df.columns)}")

    return df



# =========================
# Feature engineering
# =========================
def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["ts"])
    df = df.copy()
    df["hod"] = ts.dt.hour
    df["dow"] = ts.dt.dayofweek
    df["month"] = ts.dt.month
    df["hod_sin"] = np.sin(2*np.pi*df["hod"]/24.0)
    df["hod_cos"] = np.cos(2*np.pi*df["hod"]/24.0)
    df["dow_sin"] = np.sin(2*np.pi*df["dow"]/7.0)
    df["dow_cos"] = np.cos(2*np.pi*df["dow"]/7.0)
    return df

def add_lags_rolls(df: pd.DataFrame, col: str, lags=(1,2,3,24,48,168), rolls=(24,168)) -> pd.DataFrame:
    df = df.copy()
    for L in lags:
        df[f"{col}_lag{L}"] = df[col].shift(L)
    for R in rolls:
        df[f"{col}_ma{R}"] = df[col].rolling(R, min_periods=max(3, R//3)).mean()
    return df

def build_feature_matrix(df: pd.DataFrame, ycol: str) -> Tuple[pd.DataFrame, pd.Series]:
    df = add_calendar_features(df)
    df = add_lags_rolls(df, ycol.replace("price_","price_"), lags=(1,2,3,24,48,168), rolls=(24,168))
    for ex in ["load_mw","wind_mw","hvdc_mw","storage_pct","rain_mm"]:
        if ex in df.columns:
            df = add_lags_rolls(df, ex, lags=(1,2,24), rolls=(24,))
    df = df.dropna().reset_index(drop=True)
    y = df[ycol].copy()
    X = df.drop(columns=["ts"] + [c for c in df.columns if c.startswith("price_") and c != ycol])
    return X, y


# =========================
# SSM (UCM)
# =========================
def fit_ucm_and_predict_mu(X: pd.DataFrame, y: pd.Series):
    exog_cols = [c for c in X.columns if c in [
        "load_mw","wind_mw","hvdc_mw","storage_pct","rain_mm",
        "hod_sin","hod_cos","dow_sin","dow_cos"
    ]]
    exog = X[exog_cols].values if exog_cols else None

    model = UnobservedComponents(
        endog=y.values,
        level="local level",
        freq_seasonal=[{"period":24,"harmonics":8},{"period":168,"harmonics":6}],
        exog=exog
    )
    res = model.fit(disp=False)
    mu_hat = res.get_prediction().predicted_mean
    return mu_hat, res, exog_cols

def forecast_ucm(res, steps: int, exog_future: Optional[np.ndarray]):
    if steps <= 0: return np.array([], dtype=float)
    fc = res.get_forecast(steps=steps, exog=exog_future)
    return np.asarray(fc.predicted_mean, dtype=float)


# =========================
# Residual quantile model
# =========================
class QuantileModel:
    def __init__(self, taus=(0.05,0.25,0.5,0.75,0.95)):
        self.taus = taus
        self.models = {}
        self.scaler = StandardScaler()

    def fit(self, X: pd.DataFrame, resid: np.ndarray):
        Xs = self.scaler.fit_transform(X.values)
        for tau in self.taus:
            if HAS_LGB:
                m = lgb.LGBMRegressor(objective="quantile", alpha=tau, n_estimators=400,
                                      learning_rate=0.05, num_leaves=31, subsample=0.9, colsample_bytree=0.9)
            else:
                m = QuantileRegressor(quantile=tau, alpha=1e-4, solver="highs")
            m.fit(Xs, resid)
            self.models[tau] = m

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        Xs = self.scaler.transform(X.values)
        out = {}
        for tau, m in self.models.items():
            out[f"q{int(100*tau)}"] = m.predict(Xs)
        dfq = pd.DataFrame(out, index=X.index)
        # enforce monotonicity via rearrangement
        qs_sorted = np.sort(dfq.values, axis=1)
        cols_sorted = [c for c in sorted(dfq.columns, key=lambda c:int(c[1:]))]
        return pd.DataFrame(qs_sorted, index=dfq.index, columns=cols_sorted)


# =========================
# BatteryEnv + QR-DQN
# =========================
class BatteryEnv(gym.Env):
    """
    State: [SOC, price, hod_sin, hod_cos, dow_sin, dow_cos, q5,q25,q50,q75,q95]
    Action: {-P, 0, +P} MW
    Reward: price*(dis - ch) - degradation; terminal SOC penalty
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, price: np.ndarray, q_mat: np.ndarray, cal_feats: np.ndarray,
                 bat: BatteryConfig, dt_hours=1.0, seed=42):
        super().__init__()
        self.price = price          # [T]
        self.qmat = q_mat           # [T,5]
        self.cal = cal_feats        # [T,4]
        self.T = len(price)
        self.dt = dt_hours
        self.bcfg = bat
        self.rng = np.random.default_rng(seed)

        self.action_space = spaces.Discrete(3)
        high = np.array([1e3]*(1+1+4+5), dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        self.terminal_soc_target = self.bcfg.soc_init
        self.reset()

    def _state(self, t):
        return np.array([
            self.soc,
            self.price[t],
            self.cal[t,0], self.cal[t,1], self.cal[t,2], self.cal[t,3],
            self.qmat[t,0], self.qmat[t,1], self.qmat[t,2], self.qmat[t,3], self.qmat[t,4]
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.soc = float(self.bcfg.soc_init)
        self.cash = 0.0
        return self._state(self.t), {}

    def step(self, action):
        # requested power
        p_req = (action-1) * self.bcfg.p_mw  # -P,0,+P

        # SOC-based feasible power caps
        cap_up = (self.bcfg.soc_max - self.soc) * self.bcfg.e_mwh / (self.dt * self.bcfg.eta_ch)
        cap_dn = (self.soc - self.bcfg.soc_min) * self.bcfg.e_mwh * self.bcfg.eta_dis / self.dt

        if p_req >= 0:
            p_eff = min(p_req, max(0.0, cap_up))
        else:
            p_eff = -min(abs(p_req), max(0.0, cap_dn))

        p_ch  = max(0.0, p_eff)
        p_dis = max(0.0, -p_eff)

        e_ch  = p_ch * self.dt * self.bcfg.eta_ch / self.bcfg.e_mwh
        e_dis = p_dis * self.dt / (self.bcfg.eta_dis * self.bcfg.e_mwh)
        self.soc = float(np.clip(self.soc + e_ch - e_dis, self.bcfg.soc_min, self.bcfg.soc_max))

        price = float(self.price[self.t])
        rev   = price * (p_dis * self.dt) - price * (p_ch * self.dt)
        deg   = self.bcfg.degrade_cost_per_mwh * (p_ch + p_dis) * self.dt
        reward= rev - deg

        self.cash += reward
        self.t += 1
        terminated = (self.t >= self.T-1)
        if terminated:
            term_pen = self.bcfg.terminal_soc_penalty * abs(self.soc - self.terminal_soc_target)
            reward -= term_pen
            self.cash -= term_pen

        obs = self._state(min(self.t, self.T-1))
        return obs, float(reward), bool(terminated), False, {
            "cash": self.cash,
            "power_mw": float(p_eff),
            "soc": float(self.soc)
        }


class QuantileNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, n_quantiles=51):
        super().__init__()
        self.nq = n_quantiles
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, action_dim * n_quantiles)
        )
        self.action_dim = action_dim

    def forward(self, x):
        b = x.shape[0]
        out = self.fc(x)
        out = out.view(b, self.action_dim, self.nq)
        return out


class ReplayBuffer:
    def __init__(self, cap: int, state_dim: int):
        self.cap = cap
        self.ptr = 0
        self.full = False
        self.s = np.zeros((cap, state_dim), dtype=np.float32)
        self.a = np.zeros((cap, ), dtype=np.int64)
        self.r = np.zeros((cap, ), dtype=np.float32)
        self.sn = np.zeros((cap, state_dim), dtype=np.float32)
        self.done = np.zeros((cap, ), dtype=np.float32)

    def add(self, s, a, r, sn, done):
        self.s[self.ptr] = s
        self.a[self.ptr] = a
        self.r[self.ptr] = r
        self.sn[self.ptr] = sn
        self.done[self.ptr] = float(done)
        self.ptr += 1
        if self.ptr >= self.cap:
            self.ptr = 0
            self.full = True

    def sample(self, batch):
        n = self.cap if self.full else self.ptr
        idx = np.random.randint(0, n, size=batch)
        return (
            torch.from_numpy(self.s[idx]),
            torch.from_numpy(self.a[idx]),
            torch.from_numpy(self.r[idx]),
            torch.from_numpy(self.sn[idx]),
            torch.from_numpy(self.done[idx]),
        )


class QRDQNAgent:
    def __init__(self, state_dim, action_dim, cfg: RLConfig, device=None):
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.nq = cfg.n_quantiles
        self.net = QuantileNetwork(state_dim, action_dim, cfg.n_quantiles).to(self.device)
        self.tgt = QuantileNetwork(state_dim, action_dim, cfg.n_quantiles).to(self.device)
        self.tgt.load_state_dict(self.net.state_dict())
        self.opt = optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.taus = (torch.arange(self.nq, dtype=torch.float32, device=self.device) + 0.5) / self.nq
        self.replay = ReplayBuffer(cfg.replay_size, state_dim)
        self.gamma = cfg.gamma
        self.kappa = cfg.quantile_kappa
        self.eps = cfg.eps_start
        self.eps_end = cfg.eps_end
        self.eps_decay = (cfg.eps_start - cfg.eps_end) / max(1, cfg.eps_decay_steps)
        self.action_dim = action_dim
        self.risk_mode = cfg.risk_mode
        self.cvar_alpha = cfg.cvar_alpha

    def _q_select(self, q_dist):  # [B,A,Nq]
        if self.risk_mode == "mean":
            return q_dist.mean(dim=2)
        # CVaR-like: tail average of lower alpha fraction
        nq = q_dist.shape[2]
        k  = max(1, int(self.cvar_alpha * nq))
        q_sorted, _ = torch.sort(q_dist, dim=2)
        tail = q_sorted[:, :, :k].mean(dim=2)
        return tail

    def act(self, s):
        if np.random.rand() < self.eps:
            return np.random.randint(self.action_dim)
        with torch.no_grad():
            st = torch.from_numpy(s).unsqueeze(0).to(self.device)
            q_dist = self.net(st)
            score  = self._q_select(q_dist)
            a = int(score.argmax(dim=1).item())
        return a

    def update(self, batch):
        s, a, r, sn, d = [x.to(self.device) for x in batch]
        a = a.long()
        all_q = self.net(s)                     # [B,A,Nq]
        q = all_q[torch.arange(a.shape[0]), a]  # [B,Nq]

        with torch.no_grad():
            qn_all = self._q_select(self.net(sn))      # [B,A]
            an = qn_all.argmax(dim=1)
            q_tgt_all = self.tgt(sn)                   # [B,A,Nq]
            qn = q_tgt_all[torch.arange(a.shape[0]), an]  # [B,Nq]
            y = r.unsqueeze(1) + (1.0 - d.unsqueeze(1)) * self.gamma * qn

        y_expand = y.unsqueeze(2)
        q_expand = q.unsqueeze(1)
        diff = y_expand - q_expand
        huber = torch.where(diff.abs() <= self.kappa,
                            0.5 * diff.pow(2),
                            self.kappa * (diff.abs() - 0.5 * self.kappa))
        tau = self.taus.view(1, -1, 1)
        loss = (torch.abs((diff < 0).float() - tau) * huber).mean()

        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.opt.step()

        with torch.no_grad():
            for p, tp in zip(self.net.parameters(), self.tgt.parameters()):
                tp.data.mul_(1 - self.cfg.target_tau)
                tp.data.add_(self.cfg.target_tau * p.data)

        if self.eps > self.eps_end:
            self.eps -= self.eps_decay

        return float(loss.item())


# =========================
# Metrics / helpers
# =========================
def sharpe_ratio(returns: np.ndarray, eps=1e-8):
    mu = returns.mean()
    sd = returns.std() + eps
    return mu / sd

def max_drawdown(equity: np.ndarray):
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak)
    return float(dd.min())

def train_val_test_split_by_time(df: pd.DataFrame, ratios=(0.7,0.1,0.2)):
    n = len(df)
    n_train = int(n*ratios[0])
    n_val = int(n*ratios[1])
    i1 = n_train
    i2 = n_train + n_val
    idx_train = np.arange(0, i1)
    idx_val   = np.arange(i1, i2)
    idx_test  = np.arange(i2, n)
    return idx_train, idx_val, idx_test

def assemble_q(mu_vec, q_res_df):
    out = pd.DataFrame(index=q_res_df.index)
    for c in q_res_df.columns:
        out[c] = mu_vec + q_res_df[c].values
    return out

# ====== cycle estimator & power mapping ======
def estimate_cycles_from_power(p_series_mw: np.ndarray, dt_hours: float, e_mwh: float) -> float:
    throughput_mwh = np.sum(np.abs(p_series_mw)) * dt_hours
    return float(throughput_mwh / (2.0 * e_mwh))

def action_to_power(action: int, p_mw: float) -> float:
    return (action - 1) * p_mw  # {-P,0,+P}


# =========================
# Paper-style figures
# =========================
def make_paper_like_figs(node: str,
                         price_va: np.ndarray, qmat_va: np.ndarray, cal_va: np.ndarray,
                         price_te: np.ndarray, qmat_te: np.ndarray, cal_te: np.ndarray,
                         batcfg, rl_logs, agent, outdir="figs"):
    os.makedirs(outdir, exist_ok=True)
    import matplotlib.pyplot as plt
    import numpy as np

    # Learning curves (VAL): daily profit & cycles
    if len(rl_logs.get("train_rewards_per_ep", [])) > 0:
        ep_rewards = np.array(rl_logs["train_rewards_per_ep"])
        ep_cycles  = np.array(rl_logs["train_cycles_per_ep"])
        x = np.arange(1, len(ep_rewards)+1)
        def smooth(a, k=21):
            if k <= 1: return a
            k = min(k, len(a))
            return np.convolve(a, np.ones(k)/k, mode="same")
        fig, ax = plt.subplots(1,2, figsize=(10,4))
        ax[0].plot(x, smooth(ep_rewards), lw=1.2)
        ax[0].set_title(f"{node} – Learning: Profit per day (VAL)")
        ax[0].set_xlabel("Episode (day)"); ax[0].set_ylabel("Profit")
        ax[1].plot(x, smooth(ep_cycles), lw=1.2)
        ax[1].set_title(f"{node} – Learning: Cycles per day (VAL)")
        ax[1].set_xlabel("Episode (day)"); ax[1].set_ylabel("Cycles")
        plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{node}_learning_curves.png"), dpi=150); plt.close(fig)

    # Policy heatmap on TEST (price quantile bins × SOC bins)
    if len(price_te) > 0:
        soc_bins = np.linspace(batcfg.soc_min, batcfg.soc_max, 11)
        price_quantile_edges = np.quantile(price_te, np.linspace(0,1,11))
        # rollout with greedy acts to collect SOC & action modes per grid
        soc = batcfg.soc_init
        soc_series, act_series = [], []
        for t in range(len(price_te)-1):
            st = np.array([
                soc, price_te[t],
                cal_te[t,0], cal_te[t,1], cal_te[t,2], cal_te[t,3],
                qmat_te[t,0], qmat_te[t,1], qmat_te[t,2], qmat_te[t,3], qmat_te[t,4]
            ], dtype=np.float32)
            a = agent.act(st)  # agent.eps should be 0 at TEST
            act_series.append(a); soc_series.append(soc)
            # SOC evolve
            p_req = action_to_power(a, batcfg.p_mw)
            cap_up = (batcfg.soc_max - soc) * batcfg.e_mwh / (1.0 * batcfg.eta_ch)
            cap_dn = (soc - batcfg.soc_min) * batcfg.e_mwh * batcfg.eta_dis / 1.0
            p_eff = min(p_req, max(0.0, cap_up)) if p_req>=0 else -min(abs(p_req), max(0.0, cap_dn))
            p_ch, p_dis = max(0.0, p_eff), max(0.0, -p_eff)
            e_ch  = p_ch * 1.0 * batcfg.eta_ch / batcfg.e_mwh
            e_dis = p_dis * 1.0 / (batcfg.eta_dis * batcfg.e_mwh)
            soc = float(np.clip(soc + e_ch - e_dis, batcfg.soc_min, batcfg.soc_max))

        soc_series = np.array(soc_series)
        act_series = np.array(act_series)
        price_series = price_te[:len(act_series)]

        H = np.zeros((10,10)) - 2
        for i in range(10):
            for j in range(10):
                mask = (soc_series >= soc_bins[i]) & (soc_series < soc_bins[i+1]) & \
                       (price_series >= price_quantile_edges[j]) & (price_series < price_quantile_edges[j+1])
                if np.any(mask):
                    vals, cnts = np.unique(act_series[mask], return_counts=True)
                    H[i,j] = vals[np.argmax(cnts)]

        fig, ax = plt.subplots(figsize=(6,5))
        im = ax.imshow(H[::-1,:], aspect="auto", interpolation="nearest")
        ax.set_title(f"{node} – Policy heatmap (price quantile × SOC)")
        ax.set_xlabel("Price quantile bins (low→high)")
        ax.set_ylabel("SOC bins (low→high)")
        cbar = plt.colorbar(im, ax=ax); cbar.set_label("Action index (0:charge,1:idle,2:discharge)")
        plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{node}_policy_heatmap.png"), dpi=150); plt.close(fig)

    # Price CDF (TEST)
    if len(price_te) > 0:
        xs = np.sort(price_te); ys = np.linspace(0,1,len(xs))
        fig, ax = plt.subplots(figsize=(6,4))
        ax.plot(xs, ys, lw=1.5)
        ax.set_title(f"{node} – CDF of price (TEST)")
        ax.set_xlabel("Price"); ax.set_ylabel("Cumulative probability")
        plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{node}_price_cdf.png"), dpi=150); plt.close(fig)

    # Test case: price & quantiles + cash
    if rl_logs.get("test_cash_curve", None) is not None and len(price_te)>0:
        cash_curve = rl_logs["test_cash_curve"]
        fig, ax = plt.subplots(2,1, figsize=(10,6), sharex=True)
        t = np.arange(len(price_te))
        ax[0].plot(t, price_te, lw=1, label="price")
        ax[0].plot(t, qmat_te[:,2], lw=1, label="q50")
        ax[0].fill_between(t, qmat_te[:,0], qmat_te[:,4], alpha=0.2, label="q5-95")
        ax[0].legend(); ax[0].set_title(f"{node} – Test price & predicted quantiles")
        ax[1].plot(np.arange(len(cash_curve)), cash_curve, lw=1.2, label="cash")
        ax[1].legend(); ax[1].set_title("RL cash curve (test)")
        plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{node}_test_case.png"), dpi=150); plt.close(fig)


def plot_price_power_soc(node: str,
                         price: np.ndarray,
                         power_mw: np.ndarray,
                         soc: np.ndarray,
                         ts: Optional[np.ndarray] = None,
                         outdir: str = "figs"):
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    n = min(len(price), len(power_mw), len(soc))
    price = np.asarray(price[:n]); power = np.asarray(power_mw[:n]); soc = np.asarray(soc[:n])
    x = np.arange(n) if ts is None else np.asarray(ts[:n])
    eps = 1e-6
    charge_mask    = power >  eps
    discharge_mask = power < -eps
    idle_mask      = ~(charge_mask | discharge_mask)

    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    # top: price + shading
    ax[0].plot(x, price, lw=1.5, label="Price")
    ymin, ymax = np.nanmin(price), np.nanmax(price)
    ax[0].fill_between(x, ymin, ymax, where=charge_mask,    alpha=0.12, color="tab:blue", label="Charge")
    ax[0].fill_between(x, ymin, ymax, where=discharge_mask, alpha=0.12, color="tab:red",  label="Discharge")
    ax[0].fill_between(x, ymin, ymax, where=idle_mask,      alpha=0.04, color="grey",     label="Idle")
    ax[0].set_title(f"{node} – Price with charge/discharge shading"); ax[0].set_ylabel("Price"); ax[0].legend(loc="upper left")

    # bottom: power bars + SOC line (twin axis)
    ax[1].bar(x, power, width=0.9, alpha=0.6, label="Power (MW)")
    ax[1].axhline(0.0, lw=1, color="k", alpha=0.5); ax[1].set_ylabel("Power (MW)"); ax[1].set_xlabel("Time")
    ax2 = ax[1].twinx(); ax2.plot(x, soc, lw=1.5, color="tab:green", label="SOC"); ax2.set_ylabel("SOC")
    lines, labels = ax[1].get_legend_handles_labels(); lines2, labels2 = ax2.get_legend_handles_labels()
    ax[1].legend(lines + lines2, labels + labels2, loc="upper left")
    plt.tight_layout()
    out_path = os.path.join(outdir, f"{node}_price_power_soc.png"); plt.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[{node}] Saved figure: {os.path.abspath(out_path)}")


# =========================
# Node runner
# =========================
def run_for_node(df_all: pd.DataFrame, node: str, study: StudyConfig, rlcfg: RLConfig, batcfg: BatteryConfig):
    ycol = f"{study.price_col_prefix}{node}"
    X, y = build_feature_matrix(df_all, ycol)
    df = X.copy()
    df["y"] = y.values
    df["ts"] = df_all.loc[X.index, "ts"].values

    idx_tr, idx_va, idx_te = train_val_test_split_by_time(df, (study.train_ratio, study.val_ratio, 1-study.train_ratio-study.val_ratio))
    df_tr, df_va, df_te = df.iloc[idx_tr], df.iloc[idx_va], df.iloc[idx_te]

    # 1) SSM on train
    mu_tr, ucm_res, exog_cols = fit_ucm_and_predict_mu(df_tr.drop(columns=["y","ts"]), df_tr["y"])
    resid_tr = df_tr["y"].values - mu_tr

    # 2) residual quantiles
    qr = QuantileModel()
    qr.fit(df_tr.drop(columns=["y","ts"]), resid_tr)

    # 3) OOS μ̂ on VAL/TEST
    def exog_of(df_part): return df_part[exog_cols].values if exog_cols else None
    mu_va = forecast_ucm(ucm_res, len(df_va), exog_of(df_va.drop(columns=["y","ts"])))
    mu_te = forecast_ucm(ucm_res, len(df_te), exog_of(df_te.drop(columns=["y","ts"])))

    # 4) residual quantiles → price quantiles
    q_res_va = qr.predict(df_va.drop(columns=["y","ts"]))
    q_res_te = qr.predict(df_te.drop(columns=["y","ts"]))
    q_y_va = assemble_q(mu_va, q_res_va)
    q_y_te = assemble_q(mu_te, q_res_te)

    # sanity (q50)
    y_va = df_va["y"].values; y_te = df_te["y"].values
    mae_va = mean_absolute_error(y_va, q_y_va["q50"].values)
    rmse_va = math.sqrt(mean_squared_error(y_va, q_y_va["q50"].values))
    mae_te = mean_absolute_error(y_te, q_y_te["q50"].values)
    rmse_te = math.sqrt(mean_squared_error(y_te, q_y_te["q50"].values))
    print(f"[{node}] Val MAE={mae_va:.2f} RMSE={rmse_va:.2f} | Test MAE={mae_te:.2f} RMSE={rmse_te:.2f}")

    # ===== VAL env (train RL) =====
    cal_cols = ["hod_sin","hod_cos","dow_sin","dow_cos"]; qcols = ["q5","q25","q50","q75","q95"]
    cal_va  = df_va[cal_cols].values.astype(np.float32)
    qmat_va = q_y_va[qcols].values.astype(np.float32)
    price_va= y_va.astype(np.float32)

    env_tr = BatteryEnv(price_va, qmat_va, cal_va, batcfg, dt_hours=1.0, seed=rlcfg.seed)
    state_dim = env_tr.observation_space.shape[0]; action_dim = env_tr.action_space.n
    agent = QRDQNAgent(state_dim, action_dim, rlcfg)
    np.random.seed(rlcfg.seed); torch.manual_seed(rlcfg.seed)

    # ---- warmup ----
    s,_ = env_tr.reset()
    for _ in range(rlcfg.min_replay):
        a = env_tr.action_space.sample()
        sn,r,term,trunc,info = env_tr.step(a)
        agent.replay.add(s,a,r,sn,term or trunc)
        s = sn if not (term or trunc) else env_tr.reset()[0]

    # ---- training by day episodes on VAL ----
    hours_per_day = 24
    n_days = max(1, (env_tr.T - 1) // hours_per_day)
    train_rewards_per_ep, train_cycles_per_ep = [], []
    total_steps_budget = rlcfg.train_steps; steps_done = 0

    for ep in range(n_days):
        day_start = ep * hours_per_day
        env_tr.t = day_start; env_tr.soc = float(batcfg.soc_init); env_tr.cash = 0.0
        s = env_tr._state(env_tr.t)

        ep_rewards, ep_actions = [], []
        for _h in range(hours_per_day):
            if steps_done >= total_steps_budget: break
            a = agent.act(s)
            sn,r,term,trunc,info = env_tr.step(a)
            agent.replay.add(s,a,r,sn,term or trunc)
            s = sn
            ep_rewards.append(r); ep_actions.append(a)
            loss = agent.update(agent.replay.sample(rlcfg.batch_size))
            steps_done += 1
            if term or trunc or (env_tr.t >= min(env_tr.T-1, day_start+hours_per_day-1)):
                break

        ep_profit = float(np.sum(ep_rewards))
        ep_cycles = estimate_cycles_from_power(
            np.array([action_to_power(a, batcfg.p_mw) for a in ep_actions]),
            dt_hours=1.0, e_mwh=batcfg.e_mwh
        )
        train_rewards_per_ep.append(ep_profit)
        train_cycles_per_ep.append(ep_cycles)

        if (ep+1) % 5 == 0:
            print(f"[{node}] VAL Episode {ep+1}/{n_days} profit={ep_profit:.2f} cycles={ep_cycles:.2f} eps={agent.eps:.3f}")
        if steps_done >= total_steps_budget:
            break

    # ===== TEST env (greedy execution only) =====
    cal_te  = df_te[cal_cols].values.astype(np.float32)
    qmat_te = q_y_te[qcols].values.astype(np.float32)
    price_te= y_te.astype(np.float32)

    env_te = BatteryEnv(price_te, qmat_te, cal_te, batcfg, dt_hours=1.0, seed=rlcfg.seed)
    agent.eps = 0.0  # greedy

    s,_ = env_te.reset()
    cash_curve, rewards = [], []
    test_powers, test_socs, test_actions = [], [], []
    for _ in range(env_te.T-1):
        a = agent.act(s)
        sn,r,term,trunc,info = env_te.step(a)
        rewards.append(r); cash_curve.append(info["cash"])
        test_actions.append(a); test_powers.append(info["power_mw"]); test_socs.append(info["soc"])
        s = sn

    cash_curve = np.array(cash_curve); rets = np.array(rewards)
    sharp = sharpe_ratio(rets); mdd = max_drawdown(cash_curve)
    print(f"[{node}] Backtest: Profit={cash_curve[-1]:.2f}  Sharpe={sharp:.3f}  MaxDD={mdd:.2f}")

    # ===== Figures =====
    if GLOBAL_MAKE_FIGS == 1:
        # paper-style bundle
        rl_logs = {
            "train_rewards_per_ep": train_rewards_per_ep,
            "train_cycles_per_ep":  train_cycles_per_ep,
            "val_dt_hours": 1.0,
            "test_cash_curve": cash_curve,
            "test_actions": np.array(test_actions),
            "test_dt_hours": 1.0,
        }
        make_paper_like_figs(
            node=node,
            price_va=price_va, qmat_va=qmat_va, cal_va=cal_va,
            price_te=price_te, qmat_te=qmat_te, cal_te=cal_te,
            batcfg=batcfg, rl_logs=rl_logs, agent=agent, outdir="figs"
        )
        # price-power-SOC timeline
        try:
            ts_te = df_te["ts"].values
        except Exception:
            ts_te = None
        plot_price_power_soc(
            node=node,
            price=price_te,
            power_mw=np.array(test_powers),
            soc=np.array(test_socs),
            ts=ts_te,
            outdir="figs"
        )

    return {
        "node": node,
        "val_mae": mae_va, "val_rmse": rmse_va,
        "test_mae": mae_te, "test_rmse": rmse_te,
        "profit": float(cash_curve[-1]) if len(cash_curve)>0 else 0.0,
        "sharpe": float(sharp) if not np.isnan(sharp) else 0.0,
        "maxdd": float(mdd)
    }


# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use_synth", type=int, default=1, help="1=synthetic; 0=real CSV loader")
    ap.add_argument("--nodes", type=str, default="OTA,BEN", help="comma-separated node names -> price_NODE")
    ap.add_argument("--hours", type=int, default=12000, help="number of hours to use")
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--make_figs", type=int, default=0, help="1=emit paper-style figures to ./figs")
    ap.add_argument("--risk_mode", type=str, default="mean", choices=["mean","cvar"])
    ap.add_argument("--cvar_alpha", type=float, default=0.25)
    args = ap.parse_args()

    nodes = [x.strip() for x in args.nodes.split(",") if x.strip()]
    study = StudyConfig(
        horizon_hours=args.hours,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        nodes=nodes,
        use_synth=bool(args.use_synth)
    )
    rlcfg = RLConfig(risk_mode=args.risk_mode, cvar_alpha=args.cvar_alpha)
    batcfg = BatteryConfig()

    # global flag for figures
    global GLOBAL_MAKE_FIGS
    GLOBAL_MAKE_FIGS = int(args.make_figs)

    # seeds
    random.seed(rlcfg.seed); np.random.seed(rlcfg.seed); torch.manual_seed(rlcfg.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(rlcfg.seed)

    # data
    df = load_real_or_synth(study.use_synth, nodes, study.horizon_hours)

    # run per node
    reports = []
    for node in nodes:
        rep = run_for_node(df.copy(), node, study, rlcfg, batcfg)
        reports.append(rep)

    # summary
    rep_df = pd.DataFrame(reports)
    print("\n=== Summary ===")
    print(rep_df.to_string(index=False))


if __name__ == "__main__":
    main()
