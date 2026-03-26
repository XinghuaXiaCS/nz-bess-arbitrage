
import argparse, json, os
from training import train_run

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", type=str, default="DSAC", choices=["DQN","DDQN","SAC","DSAC"])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--risk_beta", type=float, default=0.0)
    ap.add_argument("--config", type=str, default="config.json")
    args = ap.parse_args()

    cfg = json.load(open(args.config))
    cfg["train"]["episodes"] = args.episodes
    run_dir = train_run(args.algo, args.episodes, args.risk_beta, cfg)

if __name__ == "__main__":
    main()
