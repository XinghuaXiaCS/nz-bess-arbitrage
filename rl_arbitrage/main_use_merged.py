# main_use_merged.py
import argparse
import numpy as np
from data import load_market_data
from envs.nz_battery_env import NZBatteryEnv

# ====== has Agent ======
# alreadyhas SAC/DSAC Agent(state_dim, action_dim, cfg)
#from agents.sac import SAC as SACAgent # path/classnot
#from agents.dsac import DSAC as DSACAgent # 
# main_use_merged.pydir
import os, sys, importlib
# “”in sys.path
sys.path.append(os.path.dirname(__file__))

def load_class(module_name, candidates):
    """
 fromclasstothisclasshas
    """
    mod = importlib.import_module(module_name)
    for name in candidates:
        if hasattr(mod, name):
            return getattr(mod, name)
    raise ImportError(
        f"None of {candidates} found in {module_name}. "
        f"Available: {', '.join(dir(mod))}"
    )

# inload SAC / DSAC
SACAgent  = load_class("agents.sac",  ["SAC", "SACAgent", "SoftActorCritic", "Agent"])
DSACAgent = load_class("agents.dsac", ["DSAC", "DSACAgent", "DistributionalSAC", "Agent"])



def make_agent(algo, obs_dim, act_dim, cfg):
    if algo.upper() == "SAC":
        return SACAgent(obs_dim, act_dim, cfg)
    elif algo.upper() == "DSAC":
        return DSACAgent(obs_dim, act_dim, cfg)
    else:
        raise ValueError(f"Unknown algo: {algo}")

def train_loop(env, agent, episodes=50, steps_per_update=1):
    import torch
    for ep in range(episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False
        while not done:
 a = agent.act(obs) # Agent 
            obs2, r, done, _, info = env.step(a)
 agent.push(obs, a, r, obs2, done) # Agent 
            obs = obs2
            ep_reward += r
            for _ in range(steps_per_update):
 agent.update() # Agent 
        print(f"[EP {ep+1:03d}] reward={ep_reward:.2f} last_ts={info.get('timestamp')} soc={info.get('soc'):.3f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_csv", default="data/emi_merged_5min_2024.csv")
    ap.add_argument("--algo", default="SAC")
    ap.add_argument("--episodes", type=int, default=100)
    args = ap.parse_args()

    # Configuration
    cfg = {
        "data": {
            "csv_path": args.config_csv,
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
 # SAC/DSAC 
        }
    }

    df, splits = load_market_data(cfg["data"])
    df_train = df.iloc[splits["train_slice"]].copy()

    env = NZBatteryEnv(df_train, cfg["env"])
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    agent = make_agent(args.algo, obs_dim, act_dim, cfg["algo"])

    train_loop(env, agent, episodes=args.episodes)

if __name__ == "__main__":
    main()
