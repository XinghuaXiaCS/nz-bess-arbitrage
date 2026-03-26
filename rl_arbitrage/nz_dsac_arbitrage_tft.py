# -*- coding: utf-8 -*-
# nz_dsac_arbitrage_tft.py
# DSAC + output + ε + save/load

import os, math, argparse, random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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

def emp_cdf(x):
    x = np.sort(np.asarray(x))
    y = np.arange(1, x.size + 1) / x.size
    return x, y

# ---------- Extra metrics ----------
def sharpe_ratio(x):
    x = np.asarray(x, float)
    if x.size == 0: return 0.0
    m, s = np.mean(x), np.std(x) + 1e-12
    return float(m / s)

def max_drawdown(profit_series):
    x = np.asarray(profit_series, float)
    if x.size == 0: return 0.0
    cum = np.cumsum(x)
    peak = np.maximum.accumulate(cum)
    draw = cum - peak
    return float(draw.min())

def var_cvar(x, alpha=0.1):
    x = np.sort(np.asarray(x, float))
    if x.size == 0: return 0.0, 0.0
    k = max(0, int(np.floor(alpha * (x.size - 1))))
    var = x[k]
    cvar = x[:k+1].mean() if k >= 0 else var
    return float(var), float(cvar)

# -------------------------
# Data prep
# -------------------------
def load_and_split(csv_path, region, target_col, forecast_col, train_end, val_end, test_end):
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    required = {"region", "timestamp", target_col}
    if not required.issubset(set(df.columns)):
        missing = required - set(df.columns)
        raise ValueError(f"Missing required columns: {missing}")

    df = df[df["region"] == region].copy()
    if df.empty:
        raise ValueError(f"Region {region} not found in input.")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    if (forecast_col is None) or (forecast_col not in df.columns):
 print(f"[WARN] forecast_col '{forecast_col}' notinwillto cols '{target_col}'as")
        forecast_col = target_col

    df["price_forecast"] = pd.to_numeric(df[forecast_col], errors="coerce")
    df["price_real"] = pd.to_numeric(df[target_col], errors="coerce")

    if df["timestamp"].dt.minute.any():
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        df["timestamp"] = df["timestamp"].dt.floor("h")
        df = df[["timestamp"] + num_cols].groupby("timestamp", as_index=False).mean()
        df["region"] = region

    df["price_forecast"] = df["price_forecast"].interpolate(limit_direction="both").ffill().bfill()
    df = df[np.isfinite(df["price_real"])].copy()

    train_end = pd.to_datetime(train_end)
    val_end = pd.to_datetime(val_end)
    test_end = pd.to_datetime(test_end)

    m_tr = df["timestamp"] <= train_end
    m_va = (df["timestamp"] > train_end) & (df["timestamp"] <= val_end)
    m_te = (df["timestamp"] > val_end) & (df["timestamp"] <= test_end)

    df_tr = df[m_tr].copy()
    df_va = df[m_va].copy()
    df_te = df[m_te].copy()

    print(f"[SPLIT] total={len(df)} | train={len(df_tr)} | val={len(df_va)} | test={len(df_te)}")
    if len(df_tr) == 0 or len(df_va) == 0 or len(df_te) == 0:
 print("[WARN] asboundaryanddata")

    return df, df_tr, df_va, df_te

# -------------------------
# Environment
# -------------------------
class ArbitrageEnv:
    def __init__(self, df, capacity_mwh=2.0, pmax_mw=1.0, eta_c=0.95, eta_d=0.95,
                 use_cycle_limit=False, max_daily_cycles=1.1):
        self.df = df.copy().sort_values("timestamp").reset_index(drop=True)
        self.capacity = capacity_mwh
        self.pmax = pmax_mw
        self.eta_c = eta_c
        self.eta_d = eta_d
        self.use_cycle_limit = use_cycle_limit
        self.max_daily_cycles = max_daily_cycles

        self.df["date"] = pd.to_datetime(self.df["timestamp"]).dt.date

        self.day_indices = {}
        total_days = self.df["date"].nunique()
        kept, skip_missing, skip_nan = 0, 0, 0

        for d, grp in self.df.groupby("date", sort=True):
            start = pd.Timestamp(d)
            expected = pd.date_range(start, start + pd.Timedelta(hours=23), freq="h")
            if not expected.isin(grp["timestamp"].values).all():
                skip_missing += 1
                continue
            g = grp[["timestamp"]].copy()
            g["pos"] = g.index
            pos_map = pd.Series(g["pos"].values, index=g["timestamp"].values)
            idxs = pos_map.loc[expected].tolist()
            if len(idxs) != 24 or not all(np.diff(idxs) > 0):
                skip_missing += 1
                continue

            day_slice = self.df.iloc[idxs]
            if not (np.isfinite(day_slice["price_forecast"]).all() and np.isfinite(day_slice["price_real"]).all()):
                skip_nan += 1
                continue

            self.day_indices[d] = idxs
            kept += 1

        self.valid_days = sorted(self.day_indices.keys())
        if not self.valid_days:
            raise ValueError(
                "No valid 24-hour days in provided data split.\n"
                f"  total_days={total_days}, kept={kept}, skip_missing_hours={skip_missing}, skip_nan_prices={skip_nan}\n"
 "dataandmissing"
            )

        print(f"[ENV] days: total={total_days}, kept={kept}, skip_missing_hours={skip_missing}, skip_nan_prices={skip_nan}")
        self.actions = np.array([-self.pmax, 0.0, +self.pmax], dtype=np.float32)
        self.reset()

    def reset(self, day=None):
        if day is None:
            self.cur_day = random.choice(self.valid_days)
        else:
            if day not in self.day_indices:
                raise ValueError(f"Requested day {day} not in valid_days")
            self.cur_day = day
        idxs = self.day_indices[self.cur_day]
        self.slice_df = self.df.iloc[idxs].reset_index(drop=True)
        assert len(self.slice_df) == 24, "Slice length != 24"
        self.soc = 0.5
        self.cycles = 0.0
        self.t = 0
        return self._state()

    def _state(self):
        row = self.slice_df.iloc[self.t]
        hour = int(pd.to_datetime(row["timestamp"]).hour)
        dow = int(pd.to_datetime(row["timestamp"]).dayofweek)
        month = int(pd.to_datetime(row["timestamp"]).month)
        pf = float(row["price_forecast"])
        if not np.isfinite(pf):
            pf = float(self.slice_df["price_forecast"].median())
        return np.array([hour, dow, month, self.soc, pf], dtype=np.float32)

    def _clip_action(self, raw_power):
        if self.soc <= 0.0 and raw_power < 0:
            raw_power = 0.0
        if self.soc >= 1.0 and raw_power > 0:
            raw_power = 0.0
        if self.use_cycle_limit and (self.cycles >= self.max_daily_cycles) and (raw_power < 0):
            raw_power = 0.0
        return float(np.clip(raw_power, -self.pmax, self.pmax))

    def step(self, a_idx):
        raw_power = float(self.actions[int(a_idx)])
        power = self._clip_action(raw_power)

        if power >= 0:
            delta = (power * self.eta_c) / self.capacity
        else:
            delta = (power / self.eta_d) / self.capacity

        next_soc = np.clip(self.soc + delta, 0.0, 1.0)

        discharged_mwh = max(-power, 0.0) * 1.0
        self.cycles += discharged_mwh / self.capacity

        pr = float(self.slice_df.iloc[self.t]["price_real"])
        if not np.isfinite(pr):
            pr = float(self.slice_df["price_real"].median())
        reward = -(power * pr)

        self.soc = next_soc
        self.t += 1
        done = (self.t >= 24)
        return (self._state() if not done else None), reward, done, {"power": power, "price": pr, "soc": self.soc}

# -------------------------
# Replay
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
        return (np.stack(s).astype(np.float32),
                np.array(a, dtype=np.int64),
                np.array(r, dtype=np.float32),
                np.stack([x for x in ns]).astype(np.float32),
                np.array(d, dtype=np.float32))

    def __len__(self): return len(self.buf)

# -------------------------
# DSAC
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
        if (not np.isfinite(probs).all()) or (probs.sum() <= 0):
            probs = np.ones(self.n_actions, dtype=np.float32) / self.n_actions
        else:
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
# Save / Load utilities
# -------------------------
def save_agent(agent, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {
        "actor": agent.actor.state_dict(),
        "critic": agent.critic.state_dict(),
        "target_critic": agent.target_critic.state_dict(),
        "log_alpha": float(agent.log_alpha.detach().cpu().item()),
        "Vmin": agent.Vmin, "Vmax": agent.Vmax, "n_atoms": agent.n_atoms,
    }
    torch.save(obj, path)
    print(f"[SAVE] Weights saved to: {path}")

def load_agent(agent, path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    agent.actor.load_state_dict(ckpt["actor"])
    agent.critic.load_state_dict(ckpt["critic"])
    agent.target_critic.load_state_dict(ckpt["target_critic"])
    agent.log_alpha = torch.tensor(math.log(max(1e-8, math.exp(ckpt.get("log_alpha", 0.0)))), device=device, requires_grad=True)
    print(f"[LOAD] Weights loaded from: {path}")

# -------------------------
# Training & evaluation loops
# -------------------------
def run_experiment(df_train, df_val, df_test, out_dir,
                   use_cycle_limit, title_tag,
                   episodes=3000, warmup_steps=2000, batch_size=16384,
                   gamma=0.9995, tau=0.1, n_atoms=11, Vmin=-5000, Vmax=5000,
                   lr_actor=2e-5, lr_critic=1e-4, lr_alpha=3e-4, init_alpha=1.0,
                   risk_beta=0.0, var_rho=0.1,
                   capacity_mwh=2.0, pmax_mw=1.0, eta_c=0.95, eta_d=0.95,
                   device="cpu", seed=42,
 # 
                   eps_value=0.05, eps_episodes=400,
                   load_weights_path=None, save_weights_path=None):

    set_seed(seed)
    device = torch.device(device)

    env_tr = ArbitrageEnv(df_train, capacity_mwh, pmax_mw, eta_c, eta_d, use_cycle_limit)
    env_va = ArbitrageEnv(df_val,   capacity_mwh, pmax_mw, eta_c, eta_d, use_cycle_limit)
    env_te = ArbitrageEnv(df_test,  capacity_mwh, pmax_mw, eta_c, eta_d, use_cycle_limit)

    state_dim = 5
    agent = DSACAgent(state_dim=state_dim, n_actions=3, device=device,
                      Vmin=Vmin, Vmax=Vmax, n_atoms=n_atoms,
                      gamma=gamma, tau=tau,
                      lr_actor=lr_actor, lr_critic=lr_critic, lr_alpha=lr_alpha, init_alpha=init_alpha,
                      risk_beta=risk_beta, var_rho=var_rho)

    if load_weights_path and Path(load_weights_path).exists():
        load_agent(agent, load_weights_path, device=device)
    elif load_weights_path:
        print(f"[LOAD] Not found: {load_weights_path} (skip)")

    buffer = Replay(capacity=int(1e6))

    daily_profit_hist, daily_cycles_hist = [], []
    val_profit_hist, val_cycles_hist = [], []

    while len(buffer) < warmup_steps and len(env_tr.valid_days) > 0:
        s = env_tr.reset()
        done = False
        while not done:
            a = np.random.randint(3)
            ns, r, done, info = env_tr.step(a)
            buffer.push(s, a, r, (np.zeros_like(s) if ns is None else ns), float(done))
            s = ns if ns is not None else s

    for ep in range(1, episodes + 1):
        s = env_tr.reset()
        done = False
        ep_profit = 0.0
 # ε dispatch
        eps = float(eps_value) if ep <= int(eps_episodes) else 0.0
        while not done:
            a = agent.act(s, eps=eps)
            ns, r, done, info = env_tr.step(a)
            buffer.push(s, a, r, (np.zeros_like(s) if ns is None else ns), float(done))
            s = ns if ns is not None else s
            ep_profit += r

            if len(buffer) >= batch_size:
                batch = buffer.sample(batch_size)
                agent.update(batch)

        daily_profit_hist.append(ep_profit)
        daily_cycles_hist.append(env_tr.cycles)

        if ep % 50 == 0:
            vp, vc = evaluate(env_va, agent)
            val_profit_hist.append((ep, vp))
            val_cycles_hist.append((ep, vc))
            print(f"[{title_tag}] Ep {ep}/{episodes} | eps={eps:.3f} | "
                  f"train_profit(50-MA)={np.mean(daily_profit_hist[-50:]):.1f} | "
                  f"val_profit={vp:.1f} | alpha={agent.alpha.item():.3f}")

 # save
    if save_weights_path:
        save_agent(agent, save_weights_path)

 # testeval + 
    metrics, profits, cycles, a_counts, mean_prices, day_summaries = evaluate_full(env_te, agent, var_rho_eval=var_rho)

    save_learning_curves(daily_profit_hist, daily_cycles_hist, val_profit_hist, val_cycles_hist, out_dir, title_tag)
    save_policy_heatmap(agent, df_train, out_dir, f"policy_heatmap_{title_tag}.png")
    save_profit_hist_and_ecdf(profits, out_dir, title_tag)
    save_action_vs_price_quantile_heatmap(df_train, agent, out_dir, title_tag)
    save_sample_day_trace(env_te, agent, out_dir, title_tag)
    save_day_summary_csv(day_summaries, out_dir, title_tag)

    return dict(
        profit_per_day=metrics["profit_per_day"],
        cycles_per_day=metrics["cycles_per_day"],
        proportional_profit=metrics["proportional_profit"],
        VaR_alpha=metrics["VaR_alpha"],
        VaR=metrics["VaR"],
        CVaR=metrics["CVaR"],
        Sharpe=metrics["Sharpe"],
        MaxDD=metrics["MaxDD"],
        n_days=metrics["n_days"]
    )

def evaluate(env, agent):
    days = random.sample(env.valid_days, k=min(30, len(env.valid_days)))
    profits = []
    cycles = []
    for d in days:
        s = env.reset(day=d)
        done = False
        ep_profit = 0.0
        while not done:
            p, _ = agent.actor(to_device(s, agent.device).unsqueeze(0).float())
            a = int(torch.argmax(p, dim=-1).item())
            ns, r, done, info = env.step(a)
            ep_profit += r
            s = ns if ns is not None else s
        profits.append(ep_profit)
        cycles.append(env.cycles)
    return float(np.mean(profits)), float(np.mean(cycles))

def evaluate_full(env, agent, var_rho_eval=0.1):
    profits, cycles, action_counts, mean_prices = [], [], [], []
    day_summaries = []
    for d in env.valid_days:
        s = env.reset(day=d)
        done = False
        ep_profit = 0.0
        acts, prices = [], []
        while not done:
            p, _ = agent.actor(to_device(s, agent.device).unsqueeze(0).float())
            a = int(torch.argmax(p, dim=-1).item())
            ns, r, done, info = env.step(a)
            ep_profit += r
            s = ns if ns is not None else s
            acts.append(a)
            prices.append(info["price"])
        profits.append(ep_profit)
        cycles.append(env.cycles)
        action_counts.append(np.bincount(np.array(acts, int), minlength=3))
        mean_prices.append(np.mean(prices))
        day_summaries.append(dict(
            day=str(d),
            profit=ep_profit,
            cycles=env.cycles,
            mean_price=float(np.mean(prices)),
            a0_discharge=int(np.sum(np.array(acts)==0)),
            a1_idle=int(np.sum(np.array(acts)==1)),
            a2_charge=int(np.sum(np.array(acts)==2)),
        ))
    profits = np.array(profits, float)
    cycles = np.array(cycles, float)
    proportional = float(np.mean(profits / np.maximum(cycles, 1e-6)))
    VaR, CVaR = var_cvar(profits, alpha=var_rho_eval)
    sr = sharpe_ratio(profits)
    mdd = max_drawdown(profits)
    metrics = dict(
        profit_per_day=float(np.mean(profits)),
        cycles_per_day=float(np.mean(cycles)),
        proportional_profit=proportional,
        VaR_alpha=var_rho_eval,
        VaR=float(VaR),
        CVaR=float(CVaR),
        Sharpe=float(sr),
        MaxDD=float(mdd),
        n_days=len(profits)
    )
    return metrics, profits, cycles, np.vstack(action_counts), np.array(mean_prices), day_summaries

# -------------------------
# Plotting helpers ()
# -------------------------
def save_learning_curves(train_profit_hist, train_cycles_hist, val_profit_hist, val_cycles_hist, out_dir, tag):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure()
    x = np.arange(1, len(train_profit_hist) + 1)
    y = pd.Series(train_profit_hist).rolling(50, min_periods=1).mean().values
    plt.plot(x, y, label="Train (50-ep MA)")
    if val_profit_hist:
        xv, yv = zip(*val_profit_hist); plt.plot(xv, yv, label="Validation")
    plt.xlabel("Episode (day)"); plt.ylabel("Average daily profit (NZ$)")
    plt.title(f"Learning curve (profit) - {tag}"); plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / f"learning_profit_{tag}.png", dpi=160); plt.close()

    plt.figure()
    y = pd.Series(train_cycles_hist).rolling(50, min_periods=1).mean().values
    plt.plot(x, y, label="Train (50-ep MA)")
    if val_cycles_hist:
        xv, yv = zip(*val_cycles_hist); plt.plot(xv, yv, label="Validation")
    plt.xlabel("Episode (day)"); plt.ylabel("Average daily cycles")
    plt.title(f"Learning curve (cycles) - {tag}"); plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / f"learning_cycles_{tag}.png", dpi=160); plt.close()

def save_policy_heatmap(agent, df_train, out_dir, fname):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    p = df_train["price_forecast"].dropna().values
    if len(p) < 10: p = np.linspace(0, 500, 100)
    pmin, p95 = np.percentile(p, [5, 95])
    prices = np.linspace(pmin, p95, 64)
    socs = np.linspace(0.0, 1.0, 64)
    grid = np.zeros((len(socs), len(prices)), dtype=int)
    with torch.no_grad():
        for i, s in enumerate(socs):
            for j, pr in enumerate(prices):
                state = np.array([12, 2, 6, s, pr], dtype=np.float32)
                pi, _ = agent.actor(to_device(state, agent.device).unsqueeze(0))
                a = int(torch.argmax(pi, dim=-1).item()); grid[i, j] = a
    plt.figure(figsize=(6.6, 5.2))
    plt.imshow(grid, origin="lower", aspect="auto",
               extent=[prices[0], prices[-1], socs[0], socs[-1]])
    cbar = plt.colorbar(); cbar.set_label("Action index (0=discharge, 1=idle, 2=charge)")
    plt.xlabel("Forecasted price (NZ$/MWh)"); plt.ylabel("State of Charge")
    plt.title("Policy heatmap (SoC vs forecast price)")
    plt.tight_layout(); plt.savefig(out_dir / fname, dpi=160); plt.close()

def save_price_cdf(df, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    x, y = emp_cdf(df["price_real"].dropna().values)
    plt.figure(); plt.plot(x, y)
    plt.xlabel("Price (NZ$/MWh)"); plt.ylabel("CDF"); plt.title("Empirical CDF of price")
    plt.tight_layout(); plt.savefig(out_dir / "price_cdf.png", dpi=160); plt.close()

def save_profit_hist_and_ecdf(profits, out_dir, tag):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(); plt.hist(profits, bins=40)
    plt.xlabel("Daily profit (NZ$)"); plt.ylabel("Count")
    plt.title(f"Daily profit histogram - {tag}")
    plt.tight_layout(); plt.savefig(out_dir / f"profit_hist_{tag}.png", dpi=160); plt.close()
    x = np.sort(profits); y = np.arange(1, len(x)+1)/len(x)
    plt.figure(); plt.plot(x, y)
    plt.xlabel("Daily profit (NZ$)"); plt.ylabel("ECDF")
    plt.title(f"Daily profit ECDF - {tag}")
    plt.tight_layout(); plt.savefig(out_dir / f"profit_ecdf_{tag}.png", dpi=160); plt.close()

def save_action_vs_price_quantile_heatmap(df, agent, out_dir, tag, q_bins=10):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    p = df["price_forecast"].dropna().values
    if p.size < 10: return
    qs = np.quantile(p, np.linspace(0,1,q_bins+1))
    soc = 0.5
    mat = np.zeros((q_bins, 3), dtype=float)
    with torch.no_grad():
        for i in range(q_bins):
            price = 0.5*(qs[i] + qs[i+1])
            state = np.array([12, 2, 6, soc, price], dtype=np.float32)
            pi, _ = agent.actor(to_device(state, agent.device).unsqueeze(0))
            mat[i] = pi.squeeze(0).cpu().numpy()
    plt.figure(figsize=(6.2, 4.6))
    plt.imshow(mat, origin="lower", aspect="auto", extent=[-0.5, 2.5, 0, q_bins])
    plt.yticks(ticks=np.arange(q_bins)+0.5, labels=[f"Q{i}-{i+1}" for i in range(q_bins)])
    cbar = plt.colorbar(); cbar.set_label("Policy prob.")
    plt.xticks([0,1,2], ["discharge","idle","charge"])
    plt.title(f"Action vs price quantile - {tag}")
    plt.tight_layout(); plt.savefig(out_dir / f"action_price_quant_{tag}.png", dpi=160); plt.close()

def save_sample_day_trace(env, agent, out_dir, tag, choose="median"):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    days = env.valid_days
    if not days: return
    perfs = []
    for d in days:
        s = env.reset(day=d); done=False; ep=0.0
        while not done:
            p,_ = agent.actor(to_device(s, agent.device).unsqueeze(0).float())
            a = int(torch.argmax(p, dim=-1).item())
            ns, r, done, info = env.step(a); ep += r
            s = ns if ns is not None else s
        perfs.append((d, ep))
    perfs.sort(key=lambda x: x[1])
    pick = perfs[len(perfs)//2][0] if choose=="median" else perfs[-1][0]

    s = env.reset(day=pick); done=False
    prices_real, prices_fore, socs, powers = [], [], [], []
    while not done:
        row = env.slice_df.iloc[env.t]
        prices_real.append(float(row["price_real"]))
        prices_fore.append(float(row["price_forecast"]))
        p,_ = agent.actor(to_device(s, agent.device).unsqueeze(0).float())
        a = int(torch.argmax(p, dim=-1).item())
        ns, r, done, info = env.step(a)
        powers.append(info["power"]); socs.append(info["soc"])
        s = ns if ns is not None else s

    t = np.arange(len(prices_real))
    fig, ax1 = plt.subplots(figsize=(9,4.8))
    ax1.plot(t, prices_real, label="price_real")
    ax1.plot(t, prices_fore, label="price_forecast", linestyle="--")
    ax1.set_xlabel("Hour index within day"); ax1.set_ylabel("Price (NZ$/MWh)")
    ax2 = ax1.twinx()
    ax2.step(t, powers, where="mid", label="power (MW)")
    ax2.plot(t, socs, label="SoC", alpha=0.7)
    ax2.set_ylabel("Power / SoC")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1+lines2, labels1+labels2, loc="upper left")
    plt.title(f"One-day trace ({pick}) - {tag}")
    fig.tight_layout(); fig.savefig(out_dir / f"day_trace_{tag}.png", dpi=160); plt.close(fig)

def save_day_summary_csv(day_summaries, out_dir, tag):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(day_summaries).to_csv(out_dir / f"per_day_{tag}.csv", index=False)

# -------------------------
# Risk sweepnot
# -------------------------
def risk_sweep(df_tr, df_va, df_te, outdir, args, betas=(0.0, 0.25, 0.5, 1.0)):
    """
 riskparams β 
 - train β use_cycle_limit=True
 - saveweights_beta_{β}.pth
 - outputstrategy
 - summary CSVsummary_risk_sweep.csv
    """
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for b in betas:
        print(f"[Q3] Risk sweep β={b}")
        set_seed(args.seed)
        device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")

        env_tr = ArbitrageEnv(df_tr, args.capacity_mwh, args.pmax_mw, args.eta_c, args.eta_d, True, args.max_daily_cycles)
        env_va = ArbitrageEnv(df_va, args.capacity_mwh, args.pmax_mw, args.eta_c, args.eta_d, True, args.max_daily_cycles)
        env_te = ArbitrageEnv(df_te, args.capacity_mwh, args.pmax_mw, args.eta_c, args.eta_d, True, args.max_daily_cycles)

        agent = DSACAgent(
            state_dim=5, n_actions=3, device=device,
            Vmin=args.Vmin, Vmax=args.Vmax, n_atoms=args.n_atoms,
            gamma=args.gamma, tau=args.tau,
            lr_actor=args.lr_actor, lr_critic=args.lr_critic, lr_alpha=args.lr_alpha, init_alpha=args.init_alpha,
            risk_beta=float(b), var_rho=args.var_rho
        )

        buffer = Replay(int(1e6))
        # warmup
        while len(buffer) < args.warmup_steps and len(env_tr.valid_days) > 0:
            s = env_tr.reset(); done = False
            while not done:
                a = np.random.randint(3)
                ns, r, d, info = env_tr.step(a)
                buffer.push(s, a, r, (np.zeros_like(s) if ns is None else ns), float(d))
                s = ns if ns is not None else s

        # train
        for ep in range(1, args.episodes + 1):
            s = env_tr.reset(); done=False
            eps = float(args.eps_value) if ep <= int(args.eps_episodes) else 0.0
            while not done:
                a = agent.act(s, eps=eps)
                ns, r, d, info = env_tr.step(a)
                buffer.push(s, a, r, (np.zeros_like(s) if ns is None else ns), float(d))
                s = ns if ns is not None else s
                if len(buffer) >= args.batch_size:
                    batch = buffer.sample(args.batch_size); agent.update(batch)

        # test + outputs
        metrics, profits, cycles, a_counts, m_prices, day_summ = evaluate_full(env_te, agent, var_rho_eval=args.var_rho)

 # --- save Fig4 ---
        wpath = outdir / f"weights_beta_{str(b).replace('.','_')}.pth"
        save_agent(agent, wpath)

 # 
        save_profit_hist_and_ecdf(profits, outdir, f"risk_beta_{b}")
        save_day_summary_csv(day_summ, outdir, f"risk_beta_{b}")
        save_action_vs_price_quantile_heatmap(df_tr, agent, outdir, f"risk_beta_{b}")
        save_sample_day_trace(env_te, agent, outdir, f"risk_beta_{b}")
 # SoC×Price strategy
        save_policy_heatmap(agent, df_tr, outdir, f"policy_heatmap_beta_{str(b).replace('.','_')}.png")

        rows.append(dict(
            beta=b,
            profit_per_day=metrics["profit_per_day"],
            cycles_per_day=metrics["cycles_per_day"],
            proportional_profit=metrics["proportional_profit"],
            VaR_alpha=metrics["VaR_alpha"], VaR=metrics["VaR"], CVaR=metrics["CVaR"],
            Sharpe=metrics["Sharpe"], MaxDD=metrics["MaxDD"],
            n_days=metrics["n_days"],
            weights_path=str(wpath)
        ))

    tab = pd.DataFrame(rows)
    tab.to_csv(outdir / "summary_risk_sweep.csv", index=False)
    print("[OK] Saved summary_risk_sweep.csv")
    return tab


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--region", required=True)
    ap.add_argument("--target_col", default="price_NZ$/MWh")
    ap.add_argument("--forecast_col", default="tft_pred")
    ap.add_argument("--train_end", default="2022-12-31")
    ap.add_argument("--val_end", default="2023-12-31")
    ap.add_argument("--test_end", default="2024-12-31")
    ap.add_argument("--outdir", required=True)

    ap.add_argument("--capacity_mwh", type=float, default=2.0)
    ap.add_argument("--pmax_mw", type=float, default=1.0)
    ap.add_argument("--eta_c", type=float, default=0.95)
    ap.add_argument("--eta_d", type=float, default=0.95)
    ap.add_argument("--max_daily_cycles", type=float, default=1.1)

    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--warmup_steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=16384)
    ap.add_argument("--gamma", type=float, default=0.9995)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--n_atoms", type=int, default=11)
    ap.add_argument("--Vmin", type=float, default=-5000)
    ap.add_argument("--Vmax", type=float, default=5000)
    ap.add_argument("--lr_actor", type=float, default=2e-5)
    ap.add_argument("--lr_critic", type=float, default=1e-4)
    ap.add_argument("--lr_alpha", type=float, default=3e-4)
    ap.add_argument("--init_alpha", type=float, default=1.0)
    ap.add_argument("--risk_beta", type=float, default=0.0)
    ap.add_argument("--var_rho", type=float, default=0.1)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", action="store_true")
 # εandsave/load
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--eps_value", type=float, default=0.05)
    ap.add_argument("--eps_episodes", type=int, default=400)
    ap.add_argument("--load_weights", type=str, default=None)
    ap.add_argument("--save_weights", type=str, default=None)

    args = ap.parse_args()

    device = "cuda" if args.gpu and torch.cuda.is_available() else "cpu"
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[DEVICE] device={device}, torch={torch.__version__}, cuda_avail={torch.cuda.is_available()}")

    df_all, df_tr, df_va, df_te = load_and_split(
        args.input_csv, args.region, args.target_col, args.forecast_col,
        args.train_end, args.val_end, args.test_end
    )
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    save_price_cdf(df_tr, outdir)

    print("[Q1] DSAC risk-neutral, NO daily cycle constraint...")
    res_A = run_experiment(
        df_tr, df_va, df_te, outdir,
        use_cycle_limit=False, title_tag="no_cycle",
        episodes=args.episodes, warmup_steps=args.warmup_steps, batch_size=args.batch_size,
        gamma=args.gamma, tau=args.tau, n_atoms=args.n_atoms, Vmin=args.Vmin, Vmax=args.Vmax,
        lr_actor=args.lr_actor, lr_critic=args.lr_critic, lr_alpha=args.lr_alpha, init_alpha=args.init_alpha,
        risk_beta=0.0, var_rho=args.var_rho,
        capacity_mwh=args.capacity_mwh, pmax_mw=args.pmax_mw, eta_c=args.eta_c, eta_d=args.eta_d,
        device=device, seed=args.seed,
        eps_value=args.eps_value, eps_episodes=args.eps_episodes,
        load_weights_path=args.load_weights,
        save_weights_path=(args.save_weights or str(outdir / f"{args.region}_no_cycle.pth"))
    )

    print("[Q2] DSAC risk-neutral, WITH daily cycle constraint...")
    res_B = run_experiment(
        df_tr, df_va, df_te, outdir,
        use_cycle_limit=True, title_tag="with_cycle",
        episodes=args.episodes, warmup_steps=args.warmup_steps, batch_size=args.batch_size,
        gamma=args.gamma, tau=args.tau, n_atoms=args.n_atoms, Vmin=args.Vmin, Vmax=args.Vmax,
        lr_actor=args.lr_actor, lr_critic=args.lr_critic, lr_alpha=args.lr_alpha, init_alpha=args.init_alpha,
        risk_beta=0.0, var_rho=args.var_rho,
        capacity_mwh=args.capacity_mwh, pmax_mw=args.pmax_mw, eta_c=args.eta_c, eta_d=args.eta_d,
        device=device, seed=args.seed,
        eps_value=args.eps_value, eps_episodes=args.eps_episodes,
 # from Q1 --load_weights
        load_weights_path=(args.load_weights or str(outdir / f"{args.region}_no_cycle.pth")),
        save_weights_path=str(outdir / f"{args.region}_with_cycle_finetune.pth")
    )

    table = pd.DataFrame([
        dict(Region=args.region, Method="DSAC (no cycle)", **res_A),
        dict(Region=args.region, Method="DSAC (with cycle)", **res_B),
    ])
    table.to_csv(outdir / "summary_table_dsac.csv", index=False)
    print("[OK] Saved summary_table_dsac.csv")

if __name__ == "__main__":
    main()
