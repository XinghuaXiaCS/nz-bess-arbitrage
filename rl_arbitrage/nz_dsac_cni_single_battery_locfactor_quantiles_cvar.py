# nz_dsac_cni_single_battery_locfactor_quantiles.py
# - CVaR + not + + εactionoutput

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import random
import time
import warnings

import torch
import torch.nn as nn
import torch.optim as optim

warnings.filterwarnings('ignore')


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(p: Path):
    try:
        p.mkdir(parents=True, exist_ok=True)
        return True
    except Exception as e:
        print(f"[ERROR] Cannot create directory {p}: {e}")
        return False


def max_drawdown_abs(series):
    series = np.asarray(series, float)
    if series.size == 0:
        return 0.0
    cum = np.cumsum(series)
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    return float(np.max(dd))


def max_drawdown_rate(series):
    series = np.asarray(series, float)
    if series.size == 0:
        return 0.0
    cum = np.cumsum(series)
    peak = np.maximum.accumulate(cum)
    peak_safe = np.where(peak == 0, 1e-9, peak)
    drawdown_rate = (peak - cum) / peak_safe
    return float(np.max(drawdown_rate) * 100.0)


def hour_dow_month(ts):
    ts = pd.to_datetime(ts)
    return ts.dt.hour.astype(np.int16), ts.dt.dayofweek.astype(np.int16), ts.dt.month.astype(np.int16)


REGIONS = ["CNI", "LNI", "LSI", "UNI", "USI"]


def clean_unify(df, price_col, pred_col):
    print(f"[DATA] Starting data cleanup, original size: {len(df)} rows")
    d = df.copy()

    if "timestamp" not in d.columns or "region" not in d.columns:
        raise ValueError("CSV must contain 'timestamp' and 'region'")

    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    d = d.dropna(subset=["timestamp", "region"]).copy()
    d["region"] = d["region"].astype(str).str.strip()

 # 2024 yearcan
    d = d[(d["timestamp"] >= "2024-01-01") & (d["timestamp"] < "2025-01-01")].copy()
    print(f"[DATA] 2024 data: {len(d)} rows")

    if len(d) == 0:
        raise ValueError("No 2024 data found")

    if price_col not in d.columns:
        raise ValueError(f"Price column not found '{price_col}'")
    if pred_col not in d.columns:
 raise ValueError(f"nottoforecast cols '{pred_col}'")

    numeric_cols = d.select_dtypes(include=[np.number]).columns.tolist()
    d[price_col] = pd.to_numeric(d[price_col], errors="coerce")
    d[pred_col] = pd.to_numeric(d[pred_col], errors="coerce")

    agg_dict = {}
    for c in d.columns:
        if c in ["region", "timestamp"]:
            continue
        elif c in numeric_cols or c in [price_col, pred_col]:
            agg_dict[c] = "mean"
        else:
            agg_dict[c] = "first"

    if agg_dict:
        d = d.groupby(["region", "timestamp"], as_index=False).agg(agg_dict)

    print(f"[DATA] After dedup: {len(d)} rows")
    return d


def build_quantiles_for_cni(d, price_col, pred_col):
    need_build = not ({"tft_q10", "tft_q50", "tft_q90"} <= set(d.columns))
    if not need_build:
        print("[DATA] tft_q10/q50/q90 columns already exist")
        return d

    print("[DATA] Generating quantiles for CNI...")
    dd = d.copy().sort_values(["region", "timestamp"])

    cni = dd[dd["region"] == "CNI"].copy()
    if cni.empty:
        raise ValueError("No CNI rows found in data")

    cni[price_col] = pd.to_numeric(cni[price_col], errors="coerce")
    cni[pred_col] = pd.to_numeric(cni[pred_col], errors="coerce")
    cni = cni.dropna(subset=[price_col, pred_col])

    if len(cni) == 0:
        raise ValueError("No data remaining after CNI cleanup")

    cni["abs_err"] = (cni[price_col] - cni[pred_col]).abs()
    cni = cni.set_index("timestamp").sort_index()

    win = 168
    mad = cni["abs_err"].rolling(win, min_periods=24).median()
    sigma = 1.4826 * mad
    q50 = cni[pred_col]
    q10 = q50 - 1.28 * sigma
    q90 = q50 + 1.28 * sigma

    cni["tft_q50"] = q50
    cni["tft_q10"] = q10
    cni["tft_q90"] = q90
    cni = cni.reset_index()

    dd = dd.merge(cni[["timestamp", "tft_q10", "tft_q50", "tft_q90"]], on="timestamp", how="left")
    dd.loc[dd["region"] != "CNI", ["tft_q10", "tft_q50", "tft_q90"]] = np.nan
    dd["tft_q50"] = dd["tft_q50"].fillna(dd[pred_col])
    dd["tft_q10"] = dd["tft_q10"].fillna(dd[pred_col])
    dd["tft_q90"] = dd["tft_q90"].fillna(dd[pred_col])

    print("[DATA] CNI quantile generation complete")
    return dd


def build_location_factors(d, pred_col):
    d = d.copy()
    d[pred_col] = pd.to_numeric(d[pred_col], errors="coerce")
    piv = d.pivot_table(index="timestamp", columns="region", values=pred_col, aggfunc="mean").sort_index()

    if "CNI" not in piv.columns:
        raise ValueError("Missing CNI region data")

    eps = 1e-6
    base = piv["CNI"].replace(0, eps).fillna(eps)

    lf = pd.DataFrame(index=piv.index)
    for r in REGIONS:
        if r == "CNI":
            continue
        if r in piv.columns:
            lf[f"lf_{r}"] = (piv[r].fillna(base) / base).astype(np.float32)
        else:
            lf[f"lf_{r}"] = 1.0

    lf = lf.reset_index()
    print(f"[DATA] Location factors generated: {len(lf)} rows")
    return lf


def build_training_frame(d, price_col, pred_col):
    d = d.copy()
    d = build_quantiles_for_cni(d, price_col, pred_col)

    cni = d[d["region"] == "CNI"][["timestamp", "region", price_col, "tft_q10", "tft_q50", "tft_q90"]].copy()
    cni = cni.dropna(subset=["timestamp"]).sort_values("timestamp")
    print(f"[DATA] CNI data: {len(cni)} rows")

    if len(cni) == 0:
        raise ValueError("CNI data is empty")

    lf = build_location_factors(d, pred_col)
    df = cni.merge(lf, on="timestamp", how="left")

    df["hour"], df["dow"], df["month"] = hour_dow_month(df["timestamp"])

    for c in ["lf_UNI", "lf_LNI", "lf_USI", "lf_LSI"]:
        if c not in df.columns:
            df[c] = 1.0
        df[c] = df[c].ffill().bfill().fillna(1.0)
        df[c] = df[c].clip(lower=0.2, upper=5.0)

    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    needed = ["timestamp", price_col, "tft_q10", "tft_q50", "tft_q90",
              "lf_UNI", "lf_LNI", "lf_USI", "lf_LSI", "hour", "dow", "month"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print(f"[DATA] Before cleanup: {len(df)} rows")
    for col in needed:
        if col != "timestamp":
            nan_before = df[col].isna().sum()
            if nan_before > 0:
                print(f"  [CLEAN] {col}: {nan_before} NaN -> filled with median")
                df[col] = df[col].fillna(df[col].median())

    df = df.dropna().reset_index(drop=True)
    print(f"[DATA] After cleanup: {len(df)} rows")

    print(f"[DATA] Training frame built: {len(df)} rows")
    return df[needed].copy()


class CNIBatteryEnv:
    def __init__(self, df_frame, capacity_mwh=150.0, pmax_mw=50.0, eta_c=0.95, eta_d=0.95,
                 use_cycle_limit=False, max_cycles_per_day=1.1, reward_scale=0.001,
                 price_clip_min=1.0, price_clip_max=800.0, price_col=None,
                 action_levels="1,0,-1", edge_thresh=0.0, dd_lambda=0.0):
        self.df = df_frame.reset_index(drop=True)
        self.T = len(self.df)
        self.cap = float(capacity_mwh)
        self.pmax = float(pmax_mw)
        self.eta_c = float(eta_c)
        self.eta_d = float(eta_d)
        self.use_cycle_limit = use_cycle_limit
        self.max_cycles = float(max_cycles_per_day)
        self.reward_scale = float(reward_scale)
        self.price_clip_min = float(price_clip_min)
        self.price_clip_max = float(price_clip_max)
        self.edge_thresh = float(edge_thresh)
        self.dd_lambda = float(dd_lambda)

        self.levels = np.array([float(x) for x in str(action_levels).split(",")], dtype=np.float32)
        self.n_actions = len(self.levels)

        self.c_rate = self.pmax / self.cap
        print(f"[ENV] Battery: {self.cap:.0f}MWh/{self.pmax:.0f}MW, C-rate={self.c_rate:.2f}")
 print(f"[ENV] reward_scale={self.reward_scale}, price=[${self.price_clip_min:.0f}, ${self.price_clip_max:.0f}]")
 print(f"[ENV] ={self.levels.tolist()} pmax ; notvalue={self.edge_thresh}; λ={self.dd_lambda}")

        self.obs_cols = ["tft_q10", "tft_q50", "tft_q90", "lf_UNI", "lf_LNI", "lf_USI", "lf_LSI", "hour", "dow", "month"]

 # price cols
        if price_col and price_col in self.df.columns:
            self.price_col = price_col
        else:
            price_candidates = [c for c in self.df.columns if c.lower().startswith("price")]
            if not price_candidates:
                raise ValueError("Price column not found")
            self.price_col = price_candidates[0]

 # compute
        self.obs_array = self.df[self.obs_cols].values.astype(np.float32)
        self.price_array = self.df[self.price_col].values.astype(np.float32)
        self.month_array = self.df["month"].values.astype(np.int16)
        self.dow_array = self.df["dow"].values.astype(np.int16)

        self.reset()

    def reset(self):
        self.t = 0
        self.soc = 0.5
        self.last_soc = self.soc
        self.cum_profit = 0.0
        self.cum_max = 0.0
        self.cycle_today = 0.0
        self.last_day = int(self.month_array[0] * 100 + self.dow_array[0]) if self.T > 0 else 0

        self.total_charged_mwh = 0.0
        self.total_discharged_mwh = 0.0
        self.total_cycles = 0.0
        self.charge_count = 0
        self.discharge_count = 0
        self.idle_count = 0

        return self._obs()

    def _obs(self):
        t = min(self.t, self.T - 1)
        obs = np.concatenate([self.obs_array[t], np.array([self.soc], dtype=np.float32)])
        if np.isnan(obs).any() or np.isinf(obs).any():
            obs = np.nan_to_num(obs, nan=0.0, posinf=100.0, neginf=-100.0)
        return obs

    def step(self, action_idx):
        if self.t >= self.T:
            return self._obs(), 0.0, True, {}

 # price
        price = float(np.clip(self.price_array[self.t], self.price_clip_min, self.price_clip_max))

 # 
        cur_day = int(self.month_array[self.t] * 100 + self.dow_array[self.t])
        if cur_day != self.last_day:
            self.cycle_today = 0.0
            self.last_day = cur_day

 # 
        a_idx = int(action_idx)
        a_idx = max(0, min(a_idx, self.n_actions - 1))
        scale = float(self.levels[a_idx])  # [-1..1], 0=idle

 # notidle
        t = min(self.t, self.T - 1)
        q10_t = float(self.obs_array[t, 0])
        q90_t = float(self.obs_array[t, 2])
        edge = abs(q90_t - q10_t)
        if edge < self.edge_thresh:
            scale = 0.0

 # cycle
        if self.use_cycle_limit and self.cycle_today >= self.max_cycles:
            scale = 0.0

        reward_raw = 0.0
        charged_mwh = 0.0
        discharged_mwh = 0.0

 if scale > 0: # charge
            e_eff = self.pmax * scale * self.eta_c
            new_soc = min(1.0, self.soc + e_eff / self.cap)
            delta_soc = new_soc - self.soc
            actual_e = delta_soc * self.cap
            cost = actual_e / self.eta_c * price
            reward_raw = -cost
            self.soc = new_soc
            charged_mwh = actual_e / self.eta_c
            self.total_charged_mwh += charged_mwh
            self.charge_count += 1

 elif scale < 0: # discharge
            e_eff = self.pmax * (-scale) / self.eta_d
            new_soc = max(0.0, self.soc - e_eff / self.cap)
            delta_soc = self.soc - new_soc
            actual_e_out = delta_soc * self.cap * self.eta_d
            revenue = actual_e_out * price
            reward_raw = revenue
            self.soc = new_soc
            discharged_mwh = actual_e_out
            self.total_discharged_mwh += discharged_mwh
            self.discharge_count += 1
        else:
            self.idle_count += 1

 # cycle
        ds = abs(self.soc - self.last_soc)
        self.cycle_today += ds / 2.0
        self.total_cycles += ds / 2.0
        self.last_soc = self.soc

        self.cum_profit += reward_raw

 # canas 0
        self.cum_max = max(self.cum_max, self.cum_profit)
        drawdown = max(0.0, self.cum_max - self.cum_profit)
        dd_pen = - self.dd_lambda * (drawdown / 1000.0)

        self.t += 1
        done = (self.t >= self.T)

        scaled_reward = (reward_raw + dd_pen) * self.reward_scale

        info = {
            'charged_mwh': charged_mwh,
            'discharged_mwh': discharged_mwh,
            'raw_reward': reward_raw,
        }
        return self._obs(), float(scaled_reward), done, info

    def get_statistics(self):
        util_throughput = (self.total_discharged_mwh / (self.pmax * self.T) * 100) if self.T > 0 else 0.0
        rte = (self.total_discharged_mwh / self.total_charged_mwh) if self.total_charged_mwh > 0 else 0.0
        return {
            'total_charged_mwh': self.total_charged_mwh,
            'total_discharged_mwh': self.total_discharged_mwh,
            'net_discharge_mwh': self.total_discharged_mwh - self.total_charged_mwh,
            'total_cycles': self.total_cycles,
            'charge_count': self.charge_count,
            'discharge_count': self.discharge_count,
            'idle_count': self.idle_count,
 'capacity_utilization': util_throughput, # 
            'roundtrip_efficiency': rte,
        }


class Actor(nn.Module):
    def __init__(self, in_dim, hidden=256, n_actions=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions)
        )

    def forward(self, x):
        return self.net(x)


class QuantileCritic(nn.Module):
    def __init__(self, in_dim, n_actions=3, n_quantiles=31):
        super().__init__()
        self.n_actions = n_actions
        self.n_quantiles = n_quantiles
        hidden = 256
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU()
        )
        self.head = nn.Linear(hidden, n_actions * n_quantiles)

    def forward(self, x):
        z = self.backbone(x)
        out = self.head(z)
        out = out.view(-1, self.n_actions, self.n_quantiles)
        return out


def safe_quantile_huber_loss(pred, target, taus, kappa=1.0):
    pred = torch.clamp(pred, min=-50, max=50)
    target = torch.clamp(target, min=-50, max=50)
    u = target.unsqueeze(-1) - pred.unsqueeze(-2)
    u = torch.clamp(u, min=-50, max=50)
    huber = torch.where(u.abs() <= kappa, 0.5 * u ** 2, kappa * (u.abs() - 0.5 * kappa))
    taus_reshaped = taus.view(1, 1, -1)
    loss = (torch.abs(taus_reshaped - (u.detach() < 0).float()) * huber).mean()
    if torch.isnan(loss) or torch.isinf(loss):
        raise FloatingPointError("NaN/Inf in loss")
    return loss


def generate_power_statistics(df_eval, outdir, tag):
    df = df_eval.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    iso = df['timestamp'].dt.isocalendar()
    df['date'] = df['timestamp'].dt.date
    df['iso_year'] = iso.year
    df['iso_week'] = iso.week
    df['year_week'] = df['iso_year'].astype(str) + '-W' + df['iso_week'].astype(str).str.zfill(2)
    df['year_month'] = df['timestamp'].dt.to_period('M').astype(str)

 # statsaction alreadyis//
    daily_stats = df.groupby('date').agg({
        'charged_mwh': 'sum',
        'discharged_mwh': 'sum',
        'profit': 'sum',
        'action': lambda x: (x > 0).sum(),
    }).rename(columns={'action': 'charge_count'})

    daily_stats['discharge_count'] = df.groupby('date')['action'].apply(lambda x: (x < 0).sum())
    daily_stats['idle_count'] = df.groupby('date')['action'].apply(lambda x: (x == 0).sum())
    daily_stats['net_discharge_mwh'] = daily_stats['discharged_mwh'] - daily_stats['charged_mwh']
    daily_stats['efficiency_%'] = (daily_stats['discharged_mwh'] / daily_stats['charged_mwh'] * 100).replace([np.inf, -np.inf], 0).fillna(0)
    daily_stats = daily_stats.reset_index()

    weekly_stats = df.groupby('year_week').agg({
        'charged_mwh': 'sum',
        'discharged_mwh': 'sum',
        'profit': 'sum',
    })
    weekly_stats['net_discharge_mwh'] = weekly_stats['discharged_mwh'] - weekly_stats['charged_mwh']
    weekly_stats['efficiency_%'] = (weekly_stats['discharged_mwh'] / weekly_stats['charged_mwh'] * 100).replace([np.inf, -np.inf], 0).fillna(0)
    weekly_stats = weekly_stats.reset_index()

    monthly_stats = df.groupby('year_month').agg({
        'charged_mwh': 'sum',
        'discharged_mwh': 'sum',
        'profit': 'sum',
    })
    monthly_stats['net_discharge_mwh'] = monthly_stats['discharged_mwh'] - monthly_stats['charged_mwh']
    monthly_stats['efficiency_%'] = (monthly_stats['discharged_mwh'] / monthly_stats['charged_mwh'] * 100).replace([np.inf, -np.inf], 0).fillna(0)
    monthly_stats = monthly_stats.reset_index()

    daily_stats.to_csv(outdir / f"daily_power_{tag}.csv", index=False)
    weekly_stats.to_csv(outdir / f"weekly_power_{tag}.csv", index=False)
    monthly_stats.to_csv(outdir / f"monthly_power_{tag}.csv", index=False)

    print(f"📊 Charge/discharge statistics saved ({tag})")
    return daily_stats, weekly_stats, monthly_stats


def train_model(args, df_frame, device):
    print(f"\n{'=' * 70}")
 print(f"🚀 starttrain [CVaR + not + + ε]")
    print(f"{'=' * 70}")

    start_time = time.time()

    env = CNIBatteryEnv(
        df_frame,
        capacity_mwh=args.capacity_mwh,
        pmax_mw=args.pmax_mw,
        eta_c=args.eta_c,
        eta_d=args.eta_d,
        use_cycle_limit=args.cycle_limit,
        max_cycles_per_day=args.max_cycles_per_day,
        reward_scale=args.reward_scale,
        price_clip_min=args.price_clip_min,
        price_clip_max=args.price_clip_max,
        price_col=args.price_col,
        action_levels=args.action_levels,
        edge_thresh=args.edge_thresh,
        dd_lambda=args.dd_lambda,
    )

    obs0 = env.reset()
    obs_dim = len(obs0)

    levels = [float(x) for x in args.action_levels.split(",")]
    n_actions = len(levels)

    print(f"[MODEL] Obs={obs_dim}, Hidden=256, Quantiles={args.n_quants}, Actions={levels}")

    actor = Actor(obs_dim, hidden=256, n_actions=n_actions).to(device)
    critic = QuantileCritic(obs_dim, n_actions=n_actions, n_quantiles=args.n_quants).to(device)
    target_critic = QuantileCritic(obs_dim, n_actions=n_actions, n_quantiles=args.n_quants).to(device)
    target_critic.load_state_dict(critic.state_dict())

    opt_actor = optim.AdamW(actor.parameters(), lr=args.lr, weight_decay=1e-5)
    opt_critic = optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=1e-5)

    taus = torch.linspace(0.0 + 1 / (2 * args.n_quants), 1.0 - 1 / (2 * args.n_quants),
                          args.n_quants, device=device)

    rb = FastReplayBuffer(capacity=args.buffer_size, obs_dim=obs_dim)

    gamma = 0.99
    tau_target = 0.005

    print(f"[OPTIM] lr={args.lr}, entropy0={args.entropy_coef}, gamma={gamma}")
    print(f"[EXPLORE] eps_end={args.eps_end}, eps_decay={args.eps_decay}")
 print(f"[RISK] risk_level(eval)={args.risk_level} (0=, 0.5=, 1=)")
    print(f"[SPEED] batch={args.batch_size}, grad_steps={args.grad_steps}, warmup={args.warmup}")

    rewards_log = []
    best_reward = -float('inf')
    no_improve_count = 0
    total_updates = 0
    bad_batch = 0

    print(f"\nStarting training...")

    for ep in range(args.episodes):
        s = env.reset()
        done = False
        ep_rewards_scaled = []

 # ε and dispatch
        epsilon = max(args.eps_end, 1.0 * (args.eps_decay ** ep))
 alpha = max(0.1 * args.entropy_coef, args.entropy_coef * (0.995 ** ep)) # 

        step_count = 0
        while not done:
            with torch.no_grad():
                ss = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                logits = actor(ss).clamp_(-10, 10)

                if np.random.rand() < epsilon:
                    a = np.random.choice(n_actions)
                else:
                    probs = torch.softmax(logits, dim=-1)
                    a = int(torch.argmax(probs, dim=-1).item())

            sn, r_scaled, done, info = env.step(a)
            r_scaled = 0.0 if (np.isnan(r_scaled) or np.isinf(r_scaled)) else r_scaled

            rb.push(s, a, r_scaled, sn, float(done))
            s = sn
            ep_rewards_scaled.append(r_scaled)
            step_count += 1

 # trainupdate2
            if len(rb) >= args.warmup and step_count % 2 == 0:
                for _ in range(args.grad_steps):
                    batch_size = min(args.batch_size, len(rb))
                    S, A, R, SN, D = rb.sample(batch_size)

                    S = torch.from_numpy(S).to(device)
                    A = torch.from_numpy(A).to(device)
                    R = torch.from_numpy(R).to(device).unsqueeze(-1)
                    SN = torch.from_numpy(SN).to(device)
                    D = torch.from_numpy(D).to(device).unsqueeze(-1)

                    if (torch.isnan(S).any() or torch.isinf(S).any()
                        or torch.isnan(R).any() or torch.isinf(R).any()):
                        bad_batch += 1
                        if bad_batch % 50 == 0:
 print(f"[WARN] batchNaN/Inf: {bad_batch}")
                        continue

                    # === Critic Update ===
                    try:
                        with torch.no_grad():
                            next_logits = actor(SN).clamp(-10, 10)
                            next_probs = torch.softmax(next_logits, dim=-1)

                            z_next = target_critic(SN).clamp(-50, 50)
                            v_next = (next_probs * z_next.mean(dim=-1)).sum(dim=-1, keepdim=True).clamp(-50, 50)

                            y = (R + (1.0 - D) * gamma * v_next).clamp(-50, 50)
 y = y.repeat(1, args.n_quants) # to

                        z = critic(S).clamp(-50, 50)
                        z_a = z[torch.arange(batch_size, device=device), A]

                        loss_c = safe_quantile_huber_loss(z_a, y, taus)

                        opt_critic.zero_grad()
                        loss_c.backward()
                        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                        opt_critic.step()

                    except Exception as e:
                        bad_batch += 1
                        if bad_batch % 50 == 0:
 print(f"[WARN] Critic {bad_batch}: {e}")
                        continue

 # === Actor Update ===CVaR + 
                    try:
                        logits = actor(S).clamp(-10, 10)
                        probs = torch.softmax(logits, dim=-1)
                        logp = torch.log_softmax(logits, dim=-1)

                        with torch.no_grad():
                            z_cur = critic(S).clamp(-50, 50)
 k = max(1, int(0.2 * args.n_quants)) # 20% 
                            q_tail = z_cur[:, :, :k].mean(dim=-1)  # [B, n_actions]
                            q_base = q_tail.mean(dim=-1, keepdim=True)  # [B,1]
                            q_adv = q_tail - q_base

                        entropy = -(probs * logp).sum(dim=-1, keepdim=True).clamp(-5, 5)
                        obj = (alpha * entropy.squeeze(-1)) + (probs * q_adv).sum(dim=-1)
                        loss_actor = -obj.mean()

                        opt_actor.zero_grad()
                        loss_actor.backward()
                        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                        opt_actor.step()
                        total_updates += 1

                    except Exception as e:
                        bad_batch += 1
                        if bad_batch % 50 == 0:
 print(f"[WARN] Actor {bad_batch}: {e}")
                        continue

                    # Target update
                    with torch.no_grad():
                        for tp, p in zip(target_critic.parameters(), critic.parameters()):
                            tp.data.mul_(1 - tau_target).add_(tau_target * p.data)

 # Episode statstrain
        ep_reward = float(np.nansum(ep_rewards_scaled)) if len(ep_rewards_scaled) > 0 else 0.0
        rewards_log.append(ep_reward)

        # Periodic output
        if (ep + 1) % args.eval_freq == 0:
            avg_reward = float(np.mean(rewards_log[-args.eval_freq:]))
            elapsed = time.time() - start_time
            print(f"[EP {ep + 1:3d}/{args.episodes}] "
                  f"R_scaled(avg)={avg_reward:8.4f} | "
                  f"ε={epsilon:.3f} | α={alpha:.3f} | "
                  f"Updates={total_updates} | BadBatch={bad_batch} | "
                  f"{elapsed / 60:.1f}m")

            if avg_reward > best_reward:
                best_reward = avg_reward
                no_improve_count = 0
            else:
                no_improve_count += 1

            if args.early_stop and no_improve_count >= args.patience:
                print(f"[EARLY STOP] ep {ep + 1}")
                break

    train_time = time.time() - start_time
    print(f"\n✅ Training complete | {train_time / 60:.2f} minutes | {total_updates}  updates（BadBatch={bad_batch}）")

 # === eval raw_reward action “value” action_idx ===
    print(f"🔍 Evaluating...")
    actor.eval()
    s = env.reset()

    hourly_profit = []
 actions = [] # value-1..10
 action_idx_list = [] # index0..N-1
    socs = []
    charged_list = []
    discharged_list = []

    with torch.no_grad():
        for _ in range(env.T):
            ss = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
            logits = actor(ss)
            a = int(torch.argmax(logits, dim=-1).item())
 scale = float(env.levels[a]) # value

            sn, r_scaled, done, info = env.step(a)

            raw_reward = info.get('raw_reward', r_scaled / env.reward_scale)
            hourly_profit.append(raw_reward)
 actions.append(scale) # outputvalue
 action_idx_list.append(a) # index
            socs.append(env.soc)
            charged_list.append(info.get('charged_mwh', 0.0))
            discharged_list.append(info.get('discharged_mwh', 0.0))
            s = sn
            if done:
                break

    power_stats = env.get_statistics()

    df_eval = df_frame[["timestamp"]].copy()
    df_eval = df_eval.iloc[:len(hourly_profit)].copy()
    df_eval["profit"] = hourly_profit
 df_eval["action"] = actions # value>0charge<0discharge==0idle
 df_eval["action_idx"] = action_idx_list # index
    df_eval["soc"] = socs
    df_eval["charged_mwh"] = charged_list
    df_eval["discharged_mwh"] = discharged_list
    df_eval["energy_mwh"] = [c if c > 0 else abs(d) for c, d in zip(charged_list, discharged_list)]
    df_eval["day"] = pd.to_datetime(df_eval["timestamp"]).dt.date

    daily = df_eval.groupby("day", as_index=False)["profit"].sum()

    avg_profit = float(daily["profit"].mean()) if len(daily) > 0 else 0.0
    total_profit = float(daily["profit"].sum())
    std_profit = float(daily["profit"].std(ddof=1)) if len(daily) >= 2 else 0.0
    sharpe = (avg_profit / std_profit) if std_profit > 1e-8 else 0.0
    mdd_abs = max_drawdown_abs(daily["profit"].values)
    mdd_rate = max_drawdown_rate(daily["profit"].values)

    metrics = {
        "risk_level": args.risk_level,
        "n_quants": args.n_quants,
        "avg_daily_profit": avg_profit,
        "total_profit": total_profit,
        "std_profit": std_profit,
        "sharpe_ratio": sharpe,
        "max_drawdown": mdd_abs,
        "max_drawdown_%": mdd_rate,
        "train_time_min": train_time / 60,
        "total_updates": total_updates,
        "bad_batches": bad_batch,
        "total_charged_mwh": power_stats['total_charged_mwh'],
        "total_discharged_mwh": power_stats['total_discharged_mwh'],
        "net_discharge_mwh": power_stats['net_discharge_mwh'],
        "total_cycles": power_stats['total_cycles'],
        "charge_count": power_stats['charge_count'],
        "discharge_count": power_stats['discharge_count'],
        "idle_count": power_stats['idle_count'],
        "capacity_utilization_%": power_stats['capacity_utilization'],
        "roundtrip_efficiency": power_stats['roundtrip_efficiency'],
        "device": str(device),
        "episodes": args.episodes,
        "warmup": args.warmup,
        "batch_size": args.batch_size,
        "grad_steps": args.grad_steps,
        "buffer_size": args.buffer_size,
        "lr": args.lr,
        "entropy_coef0": args.entropy_coef,
        "cycle_limit": int(args.cycle_limit),
        "max_cycles_per_day": args.max_cycles_per_day,
        "price_clip_min": args.price_clip_min,
        "price_clip_max": args.price_clip_max,
        "price_col_used": env.price_col,
        "action_levels": args.action_levels,
        "edge_thresh": args.edge_thresh,
        "dd_lambda": args.dd_lambda,
        "eps_end": args.eps_end,
        "eps_decay": args.eps_decay,
    }

    print(f"\n📊 Financial metrics:")
    print(f"   Avg daily profit: ${avg_profit:,.2f}")
    print(f"   Annual profit: ${total_profit:,.2f}")
    print(f"   Std deviation: ${std_profit:,.2f}")
    print(f"   Sharpe ratio: {sharpe:.3f}")
 print(f" (): ${mdd_abs:,.2f}")
 print(f" : {mdd_rate:.2f}%")

    print(f"\n⚡ Power statistics:")
    print(f"   Total charged: {power_stats['total_charged_mwh']:,.1f} MWh")
    print(f"   Total discharged: {power_stats['total_discharged_mwh']:,.1f} MWh")
    print(f"   Net discharge: {power_stats['net_discharge_mwh']:,.1f} MWh")
    print(f"   Total cycles: {power_stats['total_cycles']:.1f} cycles")
    print(f"   Charge count: {power_stats['charge_count']}")
    print(f"   Discharge count: {power_stats['discharge_count']}")
    print(f"   Idle count: {power_stats['idle_count']}")
 print(f" : {power_stats['capacity_utilization']:.2f}%")
    print(f"   Round-trip efficiency: {power_stats['roundtrip_efficiency']:.2%}")

    return metrics, df_eval


class FastReplayBuffer:
    def __init__(self, capacity, obs_dim):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.s = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.ns = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.d = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(self, s, a, r, ns, d):
        if np.isnan(r) or np.isinf(r):
            return
        idx = self.ptr
        self.s[idx] = s
        self.a[idx] = a
        self.r[idx] = r
        self.ns[idx] = ns
        self.d[idx] = d
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return self.s[idx], self.a[idx], self.r[idx], self.ns[idx], self.d[idx]

    def __len__(self):
        return self.size


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--price_col", default="price_NZ$/MWh")
    ap.add_argument("--pred_col", default="tft_pred")

    # Training parameters
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--grad_steps", type=int, default=1)
    ap.add_argument("--buffer_size", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--entropy_coef", type=float, default=0.2)

 # 
    ap.add_argument("--n_quants", type=int, default=31)
    ap.add_argument("--risk_level", type=float, default=0.5,
 help="eval0.0=(), 0.5=(value), 1.0=()")

    # Battery parameters
    ap.add_argument("--capacity_mwh", type=float, default=150.0)
    ap.add_argument("--pmax_mw", type=float, default=50.0)
    ap.add_argument("--eta_c", type=float, default=0.95)
    ap.add_argument("--eta_d", type=float, default=0.95)
    ap.add_argument("--cycle_limit", action="store_true")
    ap.add_argument("--max_cycles_per_day", type=float, default=1.1)

 # andprice
    ap.add_argument("--reward_scale", type=float, default=0.001)
 ap.add_argument("--price_clip_min", type=float, default=1.0, help="canas")
    ap.add_argument("--price_clip_max", type=float, default=800.0)

 # /dispatch
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay", type=float, default=0.985)

 # + not + 
    ap.add_argument("--action_levels", default="1,0,-1",
 help=" pmax '1,0.5,0,-0.5,-1'")
    ap.add_argument("--edge_thresh", type=float, default=0.0,
 help="notvalueprice 10~20")
    ap.add_argument("--dd_lambda", type=float, default=0.0,
 help=" 0.02")

    # Training control
    ap.add_argument("--early_stop", action="store_true")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--eval_freq", type=int, default=10)
    ap.add_argument("--gpu", action="store_true")

    args = ap.parse_args()

    set_seed(42)

    outdir = Path(args.outdir).resolve()
    ensure_dir(outdir)
    device = torch.device("cuda" if (args.gpu and torch.cuda.is_available()) else "cpu")

    print(f"\n{'=' * 70}")
 print(f"⚡ DSACCVaR + not + + ε")
    print(f"{'=' * 70}")
 print(f"✅ stats/week/month | Sharpe/MDD(&) | /efficiency")
 print(f"🎯 --risk_level 0.7 --edge_thresh 15 --action_levels '1,0.5,0,-0.5,-1' --eps_decay 0.985")
    print(f"Device: {device} | Episodes: {args.episodes}")
    print(f"{'=' * 70}\n")

    df = pd.read_csv(args.input_csv, low_memory=False)
    df = clean_unify(df, price_col=args.price_col, pred_col=args.pred_col)
    df_frame = build_training_frame(df, args.price_col, args.pred_col)
    df_frame.to_csv(outdir / "training_frame.csv", index=False)

    try:
        m, df_eval = train_model(args, df_frame, device)
        m["cycle_limit"] = int(args.cycle_limit)

        tag = f"risk{args.risk_level:.2f}"
        df_eval.to_csv(outdir / f"eval_hourly_{tag}.csv", index=False)
        generate_power_statistics(df_eval, outdir, tag)

        summary_df = pd.DataFrame([m])
        summary_path = outdir / f"metrics_summary_{tag}.csv"
        summary_df.to_csv(summary_path, index=False)

        print(f"\n{'=' * 70}")
        print(f"🎉 Training complete!")
        print(f"{'=' * 70}")
        print(f"\n📊 Results summary:")
        print(f"\n{summary_df.to_string(index=False)}")
        print(f"\n💾 All results saved to: {outdir}")
        print(f"   ✅ metrics_summary_{tag}.csv (complete metrics)")
        print(f"   ✅ eval_hourly_{tag}.csv (hourly data)")
        print(f"   ✅ daily_power_{tag}.csv (daily statistics)")
        print(f"   ✅ weekly_power_{tag}.csv (weekly statistics)")
        print(f"   ✅ monthly_power_{tag}.csv (monthly statistics)")
        print(f"{'=' * 70}\n")

    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
