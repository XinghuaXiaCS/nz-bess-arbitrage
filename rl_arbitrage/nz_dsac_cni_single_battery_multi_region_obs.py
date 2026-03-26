# nz_dsac_cni_single_battery_multi_region_obs.py
# batteryCNI+ regionDSAC arbitrage& CNI has
# -------------------------------------------------

import os, math, argparse, random
from pathlib import Path
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# Utils
# -------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(x, device):
    return x.to(device) if torch.is_tensor(x) else torch.tensor(x, device=device)


def ensure_hourly_and_clean(df: pd.DataFrame, price_col: str, forecast_col: str) -> pd.DataFrame:
 """ colsashours colsvaluehourstoregion as"""
    d = df.copy()
    d.columns = [c.strip() for c in d.columns]
    if "timestamp" not in d.columns or "region" not in d.columns:
 raise ValueError("input timestamp / region cols")

    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    d = d.dropna(subset=["timestamp"])
    d["region"] = d["region"].astype(str).str.strip()

 # hoursto
    if d["timestamp"].dt.minute.any():
        num_cols = d.select_dtypes(include=["number"]).columns.tolist()
        d["timestamp"] = d["timestamp"].dt.floor("h")
        d = d[["region", "timestamp"] + num_cols].groupby(["region", "timestamp"], as_index=False).mean()

 # colsandforecast colsasvalue
    if price_col not in d.columns:
 # notsize
        alt = [c for c in d.columns if c.lower() == price_col.lower()]
        if alt:
            d = d.rename(columns={alt[0]: price_col})
        else:
 raise ValueError(f"notto cols: {price_col}")
    if forecast_col not in d.columns:
        alt = [c for c in d.columns if c.lower() == forecast_col.lower()]
        if alt:
            d = d.rename(columns={alt[0]: forecast_col})
        else:
 raise ValueError(f"nottoforecast cols: {forecast_col}")

    d[price_col] = pd.to_numeric(d[price_col], errors="coerce")
    d[forecast_col] = pd.to_numeric(d[forecast_col], errors="coerce")

    d = d.sort_values(["region", "timestamp"]).reset_index(drop=True)
    return d


def split_by_time(df: pd.DataFrame, train_end: str, val_end: str, test_end: str):
    ts = pd.to_datetime(df["timestamp"])
    m_tr = ts <= pd.to_datetime(train_end)
    m_va = (ts > pd.to_datetime(train_end)) & (ts <= pd.to_datetime(val_end))
    m_te = (ts > pd.to_datetime(val_end)) & (ts <= pd.to_datetime(test_end))
    return df[m_tr].copy(), df[m_va].copy(), df[m_te].copy()


def build_multi_region_frame(df: pd.DataFrame, price_col: str, forecast_col: str, regions):
    """
 from
 - piv_real: index=timestamp, columns=regions, values=
 - piv_fcst: index=timestamp, columns=regions, values=forecast
 (timestamp, region) hasduplicatevalue regions cols cols
    """
 # 
    agg = df.groupby(["timestamp", "region"], as_index=False)[[price_col, forecast_col]].mean()

    # pivot
    piv_real = agg.pivot(index="timestamp", columns="region", values=price_col)
    piv_fcst = agg.pivot(index="timestamp", columns="region", values=forecast_col)

 # cols
    for piv in (piv_real, piv_fcst):
        for r in regions:
            if r not in piv.columns:
                piv[r] = np.nan

 # cols
    piv_real = piv_real[regions].sort_index()
    piv_fcst = piv_fcst[regions].sort_index()

    return piv_real, piv_fcst


def regularize_hour_grid_and_fill(piv: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """
 will pivot index ashours [start, end] colsvalue+
 DST/hours//missing
    """
    piv = piv.copy()
    if not isinstance(piv.index, pd.DatetimeIndex):
        piv.index = pd.to_datetime(piv.index, errors="coerce")
    piv = piv[~piv.index.isna()].sort_index()
    piv.index = piv.index.floor("h")

    grid_start = pd.to_datetime(start) if start is not None else piv.index.min()
    grid_end = pd.to_datetime(end) if end is not None else piv.index.max()
    full_idx = pd.date_range(grid_start, grid_end, freq="H")

    piv2 = piv.reindex(full_idx)

    for c in piv2.columns:
        s = piv2[c]
        if pd.api.types.is_numeric_dtype(s):
            s = s.interpolate(method="time", limit_direction="both")
            s = s.fillna(method="ffill").fillna(method="bfill")
        piv2[c] = s

    return piv2


# -------------------------
# Environment (Single CNI battery, multi-region observation)
# -------------------------
class CNIBatteryEnv:
    """
 battery CNIitsregionasfeaturehas CNI andforecastis
 [-Pmax, 0, +Pmax] discharge/idle/charge
    """
    def __init__(self, piv_real: pd.DataFrame, piv_fcst: pd.DataFrame,
                 capacity_mwh=2.0, pmax_mw=1.0, eta_c=0.95, eta_d=0.95,
                 use_cycle_limit=False, max_daily_cycles=1.1):
 assert (piv_real.index.equals(piv_fcst.index)), "real and forecast indexnot"
 assert ("CNI" in piv_real.columns) and ("CNI" in piv_fcst.columns), " CNI cols"

        self.df_real = piv_real.copy().sort_index()
        self.df_fcst = piv_fcst.copy().sort_index()

        self.capacity = capacity_mwh
        self.pmax = pmax_mw
        self.eta_c = eta_c
        self.eta_d = eta_d
        self.use_cycle_limit = use_cycle_limit
        self.max_daily_cycles = max_daily_cycles

 # “has” CNI+forecast24 hours
        dates = self.df_real.index.floor("D")
        unique_days = pd.Index(sorted(dates.unique()))

        self.day_indices = {}
        kept, skip_missing, skip_nan = 0, 0, 0

        for d in unique_days:
            day_start = pd.Timestamp(d)
            hours_idx = pd.date_range(day_start, day_start + pd.Timedelta(hours=23), freq="H")

            if not np.all(np.isin(hours_idx, self.df_real.index.values)):
                skip_missing += 1
                continue

            pos = self.df_real.index.get_indexer(hours_idx)
            if (pos < 0).any() or not np.all(np.diff(pos) > 0):
                skip_missing += 1
                continue

            real_cni = self.df_real.loc[hours_idx, "CNI"]
            fcst_cni = self.df_fcst.loc[hours_idx, "CNI"]
            if (not np.isfinite(real_cni).all()) or (not np.isfinite(fcst_cni).all()):
                skip_nan += 1
                continue

            self.day_indices[pd.Timestamp(d).date()] = pos.tolist()
            kept += 1

        self.valid_days = sorted(self.day_indices.keys())
        print(f"[ENV] days: total={len(unique_days)}, kept={kept}, skip={skip_missing + skip_nan}")
        if not self.valid_days:
 # failed
 print("[DEBUG] hashasisalreadyandvalueCNI colsishasmissing")
 raise ValueError("hashas CNI /forecastor")

 # 
        self.actions = np.array([-self.pmax, 0.0, +self.pmax], dtype=np.float32)

 # hour, dow, month, SOC, CNI_forecast canitsregion forecast CNI
        self.region_cols = list(self.df_fcst.columns)
        self.other_regions = [r for r in self.region_cols if r != "CNI"]

        self.reset()

    def reset(self, day=None):
        if day is None:
            self.cur_day = random.choice(self.valid_days)
        else:
            if day not in self.day_indices:
 raise ValueError(f"Day {day} notinhas")
            self.cur_day = day
        idxs = self.day_indices[self.cur_day]
        self.slice_pos = idxs
        self.t = 0
        self.soc = 0.5
        self.cycles = 0.0
        return self._state()

    def _clip_action(self, raw_power):
        if self.soc <= 0.0 and raw_power < 0:
            raw_power = 0.0
        if self.soc >= 1.0 and raw_power > 0:
            raw_power = 0.0
        if self.use_cycle_limit and (self.cycles >= self.max_daily_cycles) and (raw_power < 0):
            raw_power = 0.0
        return float(np.clip(raw_power, -self.pmax, self.pmax))

    def _state(self):
        idx = self.slice_pos[self.t]
        ts = self.df_real.index[idx]
        hour = ts.hour
        dow = ts.dayofweek
        month = ts.month

 # valueCNI forecast + itsregion CNI forecast spread
        fcst_row = self.df_fcst.iloc[idx].fillna(method="ffill").fillna(method="bfill")
        cni_fcst = float(fcst_row["CNI"])
        others = []
        for r in self.other_regions:
 others.append(float(fcst_row[r] - cni_fcst)) # 
        obs = np.array([hour, dow, month, self.soc, cni_fcst] + others, dtype=np.float32)
        return obs

    def step(self, a_idx):
        raw_power = float(self.actions[int(a_idx)])
        power = self._clip_action(raw_power)

 # SOC 
        if power >= 0:
            delta = (power * self.eta_c) / self.capacity
        else:
            delta = (power / self.eta_d) / self.capacity
        next_soc = float(np.clip(self.soc + delta, 0.0, 1.0))

 discharged_mwh = max(-power, 0.0) * 1.0 # hours
        self.cycles += discharged_mwh / self.capacity

 # CNI price
        idx = self.slice_pos[self.t]
        pr_real_cni = float(self.df_real.iloc[idx]["CNI"])
        reward = -(power * pr_real_cni)

        self.soc = next_soc
        self.t += 1
        done = (self.t >= 24)
        return (self._state() if not done else None), reward, done, {"power": power, "price": pr_real_cni, "soc": self.soc}


# -------------------------
# Replay Buffer
# -------------------------
class Replay:
    def __init__(self, capacity=int(1e6)):
        self.capacity = capacity
        self.buf = []
        self.pos = 0

    def push(self, s, a, r, ns, d):
        if len(self.buf) < self.capacity:
            self.buf.append(None)
        self.buf[self.pos] = (s, a, r, ns, d)
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch):
        idx = np.random.choice(len(self.buf), size=batch, replace=False)
        s, a, r, ns, d = zip(*[self.buf[i] for i in idx])
 # None
        ns = [np.zeros_like(s[0]) if (x is None or (isinstance(x, float) and np.isnan(x))) else x for x in ns]
        return (np.stack(s).astype(np.float32),
                np.array(a, dtype=np.int64),
                np.array(r, dtype=np.float32),
                np.stack(ns).astype(np.float32),
                np.array(d, dtype=np.float32))

    def __len__(self):
        return len(self.buf)


# -------------------------
# DSAC (Distributional SAC, )
# -------------------------
class Actor(nn.Module):
    def __init__(self, state_dim, hidden=(256, 128), n_actions=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden[0]), nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
            nn.Linear(hidden[1], n_actions)
        )

    def forward(self, s):
        logits = self.net(s)
        logp = F.log_softmax(logits, dim=-1)
        p = torch.exp(logp)
        return p, logp


class DistCritic(nn.Module):
    def __init__(self, state_dim, hidden=(256, 128), n_actions=3, n_atoms=11):
        super().__init__()
        self.n_actions = n_actions
        self.n_atoms = n_atoms
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden[0]), nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU()
        )
        self.head = nn.Linear(hidden[1], n_actions * n_atoms)

    def forward(self, s):
        x = self.backbone(s)
        logits = self.head(x).view(-1, self.n_actions, self.n_atoms)
        logp = F.log_softmax(logits, dim=-1)
        p = torch.exp(logp)
        return p, logp


class DSACAgent:
    def __init__(self, state_dim, n_actions=3, device="cpu",
                 Vmin=-5000.0, Vmax=5000.0, n_atoms=11,
                 gamma=0.9995, tau=0.1,
                 lr_actor=2e-5, lr_critic=1e-4,
                 lr_alpha=3e-4, init_alpha=1.0,
                 risk_beta=0.0, var_rho=0.1):
        self.device = device
        self.n_actions = n_actions
        self.n_atoms = n_atoms
        self.Vmin = Vmin
        self.Vmax = Vmax
        self.atoms = torch.linspace(Vmin, Vmax, n_atoms, device=device)
        self.delta_z = (Vmax - Vmin) / (n_atoms - 1)
        self.gamma = gamma
        self.tau = tau

        self.actor = Actor(state_dim, n_actions=n_actions).to(device)
        self.critic = DistCritic(state_dim, n_actions=n_actions, n_atoms=n_atoms).to(device)
        self.target_critic = DistCritic(state_dim, n_actions=n_actions, n_atoms=n_atoms).to(device)
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.log_alpha = torch.tensor(math.log(init_alpha), device=device, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr_alpha)
        self.target_entropy = math.log(n_actions)

        self.risk_beta = risk_beta
        self.var_rho = var_rho

    @property
    def alpha(self):
        return torch.exp(self.log_alpha)

    def soft_update(self):
        with torch.no_grad():
            for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

    @torch.no_grad()
    def act(self, s, eps=0.0):
        s = to_device(s, self.device).unsqueeze(0).float()
        probs, _ = self.actor(s)
        probs = probs[0].detach().cpu().numpy()
        probs = np.clip(probs, 1e-8, 1.0)
        probs = probs / probs.sum()
        if np.random.rand() < eps:
            return np.random.randint(self.n_actions)
        return int(np.random.choice(self.n_actions, p=probs))

    def _project_distribution(self, target_atoms, target_probs):
        B, N = target_probs.shape
        Vmin, Vmax, dz = self.Vmin, self.Vmax, self.delta_z
        tz = target_atoms.clamp(Vmin, Vmax)
        b = (tz - Vmin) / dz
        l = b.floor().clamp(0, self.n_atoms - 1)
        u = b.ceil().clamp(0, self.n_atoms - 1)
        m = torch.zeros(B, self.n_atoms, device=self.device)
        for i in range(N):
            li = l[:, i].long()
            ui = u[:, i].long()
            p = target_probs[:, i]
            m.scatter_add_(1, li.unsqueeze(1), (p * (u[:, i] - b[:, i])).unsqueeze(1))
            m.scatter_add_(1, ui.unsqueeze(1), (p * (b[:, i] - l[:, i])).unsqueeze(1))
        return m + 1e-8

    def _dist_expectation(self, probs):
        return torch.sum(probs * self.atoms.view(1, 1, -1), dim=-1)

    def _dist_var_quantile(self, probs, rho):
        cdf = torch.cumsum(probs, dim=-1)
        mask = cdf >= rho
        idx = torch.argmax(mask.int(), dim=-1)
        atoms = self.atoms.view(1, 1, -1).expand_as(probs)
        var = torch.gather(atoms, -1, idx.unsqueeze(-1)).squeeze(-1)
        return var

    def update(self, batch):
        s, a, r, ns, d = batch
        s = to_device(s, self.device).float()
        a = to_device(a, self.device).long()
        r = to_device(r, self.device).float()
        ns = to_device(ns, self.device).float()
        d = to_device(d, self.device).float()

        mask = torch.isfinite(s).all(dim=1) & torch.isfinite(ns).all(dim=1) & torch.isfinite(r) & torch.isfinite(d)
        if mask.sum() == 0:
            return dict(critic_loss=0.0, actor_loss=0.0, alpha=float(self.alpha.item()))
        s, a, r, ns, d = s[mask], a[mask], r[mask], ns[mask], d[mask]

        dist_p, dist_logp = self.critic(s)
        cur_probs_a = dist_p[torch.arange(s.size(0)), a]
        cur_logp_a = dist_logp[torch.arange(s.size(0)), a]

        with torch.no_grad():
            next_pi, next_logpi = self.actor(ns)
            tgt_probs, _ = self.target_critic(ns)
            B, A, N = tgt_probs.shape
            atoms = self.atoms.view(1, 1, N).expand(B, A, N)
            a_ent = self.alpha.detach() * next_logpi.neg()
            shifted = r.view(B, 1, 1) + (1.0 - d.view(B, 1, 1)) * self.gamma * (atoms - a_ent.view(B, A, 1))

            proj_all = []
            for ai in range(A):
                proj = self._project_distribution(shifted[:, ai, :], tgt_probs[:, ai, :])
                proj_all.append(proj.unsqueeze(1))
            proj_all = torch.cat(proj_all, dim=1)
            target_dist = torch.sum(next_pi.unsqueeze(-1) * proj_all, dim=1)

        critic_loss = - torch.mean(torch.sum(target_dist.detach() * cur_logp_a, dim=-1))
        self.opt_critic.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0)
        self.opt_critic.step()

        with torch.no_grad():
            dist_probs_s, _ = self.critic(s)
            q_expect = self._dist_expectation(dist_probs_s)
            var_rho = self._dist_var_quantile(dist_probs_s, self.var_rho)
        pi, logpi = self.actor(s)
        ent = -torch.sum(pi * logpi, dim=-1)
        exp_q = torch.sum(pi * q_expect, dim=-1)
        exp_var = torch.sum(pi * var_rho, dim=-1)
        actor_loss = torch.mean(self.alpha.detach() * ent - exp_q - self.risk_beta * exp_var)

        self.opt_actor.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
        self.opt_actor.step()

        alpha_loss = -torch.mean(self.alpha * (ent.detach() - self.target_entropy))
        self.opt_alpha.zero_grad()
        alpha_loss.backward()
        self.opt_alpha.step()

        self.soft_update()

        return dict(critic_loss=float(critic_loss.item()),
                    actor_loss=float(actor_loss.item()),
                    alpha=float(self.alpha.item()))


# -------------------------
# Training / Evaluation
# -------------------------
def evaluate(env: CNIBatteryEnv, agent: DSACAgent, max_days=30):
    days = env.valid_days[:max_days] if max_days else env.valid_days
    profits, cycles = [], []
    for d in days:
        s = env.reset(day=d)
        done = False
        ep_profit = 0.0
        while not done:
            with torch.no_grad():
                p, _ = agent.actor(to_device(s, agent.device).unsqueeze(0).float())
                a = int(torch.argmax(p, dim=-1).item())
            ns, r, done, _ = env.step(a)
            ep_profit += r
            s = ns if ns is not None else s
        profits.append(ep_profit)
        cycles.append(env.cycles)
    return float(np.mean(profits)), float(np.mean(cycles))


def train_single_cni(piv_real_tr, piv_fcst_tr,
                     piv_real_va, piv_fcst_va,
                     piv_real_te, piv_fcst_te,
                     outdir, episodes=1200, warmup_steps=2000, batch_size=8192,
                     capacity_mwh=2.0, pmax_mw=1.0, eta_c=0.95, eta_d=0.95,
                     gamma=0.9995, tau=0.1, n_atoms=11, Vmin=-5000, Vmax=5000,
                     lr_actor=2e-5, lr_critic=1e-4, lr_alpha=3e-4, init_alpha=1.0,
                     risk_beta=0.0, var_rho=0.1,
                     device="cpu", seed=42, use_cycle_limit=False):

 # 
    env_tr = CNIBatteryEnv(piv_real_tr, piv_fcst_tr, capacity_mwh, pmax_mw, eta_c, eta_d, use_cycle_limit)
    env_va = CNIBatteryEnv(piv_real_va, piv_fcst_va, capacity_mwh, pmax_mw, eta_c, eta_d, use_cycle_limit)
    env_te = CNIBatteryEnv(piv_real_te, piv_fcst_te, capacity_mwh, pmax_mw, eta_c, eta_d, use_cycle_limit)

 # dimhour,dow,month,SOC,CNI_fcst + (its4)
    state_dim = 5 + (piv_fcst_tr.shape[1] - 1)

    agent = DSACAgent(state_dim=state_dim, n_actions=3, device=device,
                      Vmin=Vmin, Vmax=Vmax, n_atoms=n_atoms,
                      gamma=gamma, tau=tau,
                      lr_actor=lr_actor, lr_critic=lr_critic, lr_alpha=lr_alpha, init_alpha=init_alpha,
                      risk_beta=risk_beta, var_rho=var_rho)

    buffer = Replay(capacity=int(1e6))
    daily_profit_hist, daily_cycles_hist = [], []
    val_profit_hist, val_cycles_hist = [], []

    # warmup
    while len(buffer) < warmup_steps and len(env_tr.valid_days) > 0:
        s = env_tr.reset()
        done = False
        while not done:
            a = np.random.randint(3)
            ns, r, done, _ = env_tr.step(a)
            buffer.push(s, a, r, (np.zeros_like(s) if ns is None else ns), float(done))
            s = ns if ns is not None else s

    # train
    for ep in range(1, episodes + 1):
        s = env_tr.reset()
        done = False
        ep_profit = 0.0
        while not done:
            a = agent.act(s, eps=0.0)
            ns, r, done, _ = env_tr.step(a)
            buffer.push(s, a, r, (np.zeros_like(s) if ns is None else ns), float(done))
            s = ns if ns is not None else s
            ep_profit += r

            if len(buffer) >= batch_size:
                batch = buffer.sample(batch_size)
                agent.update(batch)

        daily_profit_hist.append(ep_profit)
        daily_cycles_hist.append(env_tr.cycles)

        if ep % 50 == 0:
            vp, vc = evaluate(env_va, agent, max_days=30)
            val_profit_hist.append((ep, vp))
            val_cycles_hist.append((ep, vc))
            print(f"[CNI-DSAC] Ep {ep}/{episodes} | train(50ep MA)={np.mean(daily_profit_hist[-50:]):.1f} | "
                  f"val={vp:.1f} | cycles={vc:.3f} | α={agent.alpha.item():.3f}")

    # test
    test_profit, test_cycles = evaluate(env_te, agent, max_days=None)
    print(f"[TEST] profit/day={test_profit:.2f} NZ$, cycles/day={test_cycles:.3f}")
    return agent, dict(profit_per_day=test_profit, cycles_per_day=test_cycles)


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--price_col", default="price_NZ$/MWh")
    parser.add_argument("--forecast_col", default="tft_pred")
    parser.add_argument("--train_end", default="2022-12-31")
    parser.add_argument("--val_end", default="2023-12-31")
    parser.add_argument("--test_end", default="2024-12-31")
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--warmup_steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--capacity_mwh", type=float, default=2.0)
    parser.add_argument("--pmax_mw", type=float, default=1.0)
    parser.add_argument("--eta_c", type=float, default=0.95)
    parser.add_argument("--eta_d", type=float, default=0.95)
    parser.add_argument("--use_cycle_limit", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if (args.gpu and torch.cuda.is_available()) else "cpu")
    print(f"[DEVICE] {device.type}, torch={torch.__version__}")

 REGIONS = ["CNI", "LNI", "LSI", "UNI", "USI"] # cols
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

 # 1) read&
    df = pd.read_csv(args.input_csv, low_memory=False)
    df = ensure_hourly_and_clean(df, args.price_col, args.forecast_col)

 # 2) 
    df_tr, df_va, df_te = split_by_time(df, args.train_end, args.val_end, args.test_end)
    print("[CHECK] train regions:", sorted(df_tr["region"].unique()), "(n={})".format(df_tr["region"].nunique()))
    print("[CHECK] val regions:", sorted(df_va["region"].unique()), "(n={})".format(df_va["region"].nunique()))
    print("[CHECK] test regions:", sorted(df_te["region"].unique()), "(n={})".format(df_te["region"].nunique()))

 # 3) multi-region 
    piv_real_tr, piv_fcst_tr = build_multi_region_frame(df_tr, args.price_col, args.forecast_col, REGIONS)
    piv_real_va, piv_fcst_va = build_multi_region_frame(df_va, args.price_col, args.forecast_col, REGIONS)
    piv_real_te, piv_fcst_te = build_multi_region_frame(df_te, args.price_col, args.forecast_col, REGIONS)

 # 4) + colsvalue train/val/test boundary
    global_start = min(piv_real_tr.index.min(), piv_real_va.index.min(), piv_real_te.index.min())
    global_end   = max(piv_real_tr.index.max(), piv_real_va.index.max(), piv_real_te.index.max())

    piv_real_tr = regularize_hour_grid_and_fill(piv_real_tr, global_start, global_end)
    piv_fcst_tr = regularize_hour_grid_and_fill(piv_fcst_tr, global_start, global_end)
    piv_real_va = regularize_hour_grid_and_fill(piv_real_va, global_start, global_end)
    piv_fcst_va = regularize_hour_grid_and_fill(piv_fcst_va, global_start, global_end)
    piv_real_te = regularize_hour_grid_and_fill(piv_real_te, global_start, global_end)
    piv_fcst_te = regularize_hour_grid_and_fill(piv_fcst_te, global_start, global_end)

 # 5) trainbattery CNI
    agent, res = train_single_cni(
        piv_real_tr, piv_fcst_tr,
        piv_real_va, piv_fcst_va,
        piv_real_te, piv_fcst_te,
        outdir=outdir,
        episodes=args.episodes,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        capacity_mwh=args.capacity_mwh,
        pmax_mw=args.pmax_mw,
        eta_c=args.eta_c,
        eta_d=args.eta_d,
        device=device,
        use_cycle_limit=args.use_cycle_limit,
        seed=args.seed
    )

    print("\n=== Final Test Summary (CNI single-battery) ===")
    print(f"Avg Profit/day: {res['profit_per_day']:.2f} NZ$")
    print(f"Avg Cycles/day: {res['cycles_per_day']:.3f}")

 # cansavemodel
    torch.save({
        "actor": agent.actor.state_dict(),
        "critic": agent.critic.state_dict(),
        "target_critic": agent.target_critic.state_dict(),
        "log_alpha": agent.log_alpha.detach().cpu().item()
    }, outdir / "agent_cni_single_battery.pt")
    print(f"[SAVE] {outdir / 'agent_cni_single_battery.pt'}")


if __name__ == "__main__":
    main()

"""
PowerShell and
(.venv) PS> & .\.venv\Scripts\python.exe "...\nz_dsac_cni_single_battery_multi_region_obs.py" `
      --input_csv "...\work\monthly\nz_hourly_features_with_weather_hydro_all_fixed_with_tft.csv" `
      --outdir "...\out\dsac_cni_single_battery" `
      --price_col "price_NZ$/MWh" `
      --forecast_col "tft_pred" `
      --train_end "2022-12-31" --val_end "2023-12-31" --test_end "2024-12-31" `
      --episodes 1200 `
      --gpu
"""
