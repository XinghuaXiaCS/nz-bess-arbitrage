# -*- coding: utf-8 -*-
"""
training.py
 trainmerge 5min RTP + 30min Final data
in NZBatteryEnvhourstrain SAC/DSAC

in main.py 
    run_dir = train_run(args.algo, args.episodes, args.risk_beta, cfg)


    - data.py            : load_market_data
    - envs/nz_battery_env.py : NZBatteryEnv
 - agents/sac.py or agents/dsac.py : Agent act/push/updatesave can
"""

import os, sys, json, time, math, random
import numpy as np

import torch
from tqdm import trange

from data import load_market_data
from envs.nz_battery_env import NZBatteryEnv


# ========== ==========

def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_agent(algo: str, obs_dim: int, act_dim: int, algo_cfg: dict, risk_beta: float):
    algo_u = (algo or "").upper()
    if algo_u == "SAC":
        from agents.sac import SAC as AgentClass
        agent = AgentClass(obs_dim, act_dim, algo_cfg or {})
    elif algo_u == "DSAC":
        from agents.dsac import DSAC as AgentClass
        cfg = dict(algo_cfg or {})
        cfg.setdefault("risk_beta", risk_beta)
        agent = AgentClass(obs_dim, act_dim, cfg)
    else:
        raise ValueError(f"Unknown algo: {algo}")
    return agent

@torch.no_grad()
def evaluate_policy(env, agent, max_steps=None):
 """eval reward"""
    obs, _ = env.reset()
    done = False
    total = 0.0
    steps = 0
    while not done:
 # eval agent this act
        if hasattr(agent, "act_eval"):
            action = agent.act_eval(obs)
        else:
            action = agent.act(obs)
        obs, r, done, _, _ = env.step(action)
        total += r
        steps += 1
        if max_steps and steps >= max_steps:
            break
    return float(total)


# ========== trainfunction main.py ==========

def train_run(algo: str, episodes: int, risk_beta: float, cfg: dict):
    """
 merge 5 mindataRTP_5m+ hours FinalPrice rowstrain
 params
 algo : "SAC" or "DSAC"
 episodes : train
 risk_beta : risk DSAC to
 cfg : configdict "data", "env", can "algo", "train"
 
 run_dir : rowsOutput directoryconfigcan model
    """

 # ---------- 0) dirand ----------
    t0 = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(cfg.get("out_dir", "runs"), f"{algo}_{t0}")
    os.makedirs(run_dir, exist_ok=True)

 # saveconfig
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

 # ---------- 1) ----------
    seed = int(cfg.get("train", {}).get("seed", 42))
    set_global_seed(seed)

 # ---------- 2) dataloadand ----------
    df, splits = load_market_data(cfg["data"])
    df_train = df.iloc[splits["train_slice"]].copy()
 # canval/test
    df_val = df.iloc[splits["val_slice"]].copy() if "val_slice" in splits else None

 # ---------- 3) ----------
    env = NZBatteryEnv(df_train, cfg["env"])
    eval_env = NZBatteryEnv(df_val, cfg["env"]) if df_val is not None and len(df_val) > 0 else None

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    # ---------- 4) Agent ----------
    agent = make_agent(algo, obs_dim, act_dim, cfg.get("algo", {}), risk_beta)

 # cantrain
    train_cfg = dict(cfg.get("train", {}))
 steps_per_update = int(train_cfg.get("steps_per_update", 1)) # update
 eval_every = int(train_cfg.get("eval_every", max(1, episodes // 10))) # evalfrequency
 save_every = int(train_cfg.get("save_every", max(1, episodes // 5))) # savefrequency
 max_steps_per_ep = train_cfg.get("max_steps_per_ep", None) # todata

    best_val = -math.inf
    log_path = os.path.join(run_dir, "train_log.csv")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("ep,train_return,val_return\n")

 # ---------- 5) traincycle ----------
    for ep in trange(int(episodes), desc=f"Training {algo}"):
        obs, _ = env.reset()
        ep_return = 0.0
        done = False
        steps = 0

        while not done:
 # and
            action = agent.act(obs)
            next_obs, reward, done, _, info = env.step(action)
 # 
            if hasattr(agent, "push"):
                agent.push(obs, action, reward, next_obs, done)
 # update
            if hasattr(agent, "update"):
                for _ in range(steps_per_update):
                    agent.update()

            obs = next_obs
            ep_return += reward
            steps += 1
            if max_steps_per_ep and steps >= max_steps_per_ep:
                break

 # eval
        val_return = None
        if eval_env is not None and ((ep + 1) % eval_every == 0):
            val_return = evaluate_policy(eval_env, agent)
            best_val = max(best_val, val_return if val_return is not None else -math.inf)

 # 
        print(f"[EP {ep+1:04d}] train_return={ep_return:.2f} "
              f"{'' if val_return is None else f'val_return={val_return:.2f} '}last_ts={info.get('timestamp','')}")

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{ep+1},{ep_return:.6f},{'' if val_return is None else val_return:.6f}\n")

 # save agent save
        if ((ep + 1) % save_every == 0) and hasattr(agent, "save"):
            ckpt_path = os.path.join(run_dir, f"model_ep{ep+1}.pt")
            try:
                agent.save(ckpt_path)
                print(f"[SAVE] model -> {ckpt_path}")
            except Exception as e:
 print(f"[WARN] agent.save failed{e}")

 # finalsave
    if hasattr(agent, "save"):
        final_path = os.path.join(run_dir, "model_final.pt")
        try:
            agent.save(final_path)
            print(f"[SAVE] final model -> {final_path}")
        except Exception as e:
 print(f"[WARN] final save failed{e}")

 print(f"[OK] traindonerun_dir = {run_dir}")
    return run_dir


# rowscanval
if __name__ == "__main__":
 # asfrom rows training.pynot main.py
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="SAC")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--risk_beta", type=float, default=0.0)
    ap.add_argument("--csv", default="data/emi_merged_5min_2024.csv")
    args = ap.parse_args()

    cfg = {
        "out_dir": "runs",
        "data": {
            "csv_path": args.csv,
            "ts_col": "Timestamp",
            "ref_price_col": "RTP_5m",
            "settle_price_col": "FinalPrice_30m",
            "val_ratio": 0.1,
            "test_ratio": 0.1
        },
        "env": {
            "dt_hours": 1/12,    # 5-minute
            "eff_ch": 0.95,
            "eff_dis": 0.95,
            "p_max_mw": 1.0,
            "e_max_mwh": 2.0,
            "soc0": 0.5
        },
        "algo": {
 # in SAC/DSAC Agent 
        },
        "train": {
            "seed": 42,
            "steps_per_update": 1,
            "eval_every": 10,
            "save_every": 25
        }
    }

    train_run(args.algo, args.episodes, args.risk_beta, cfg)
