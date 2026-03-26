# -*- coding: utf-8 -*-
# region rows Q1→Q2 + ε + risk + Fig.4

import argparse
from pathlib import Path
import pandas as pd
import torch

from nz_dsac_arbitrage_tft import load_and_split, run_experiment, risk_sweep

# dir plot_dsac_policy_multibeta.py
import plot_dsac_policy_multibeta as fig4

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--regions", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)

    ap.add_argument("--target_col", default="price_NZ$/MWh")
    ap.add_argument("--forecast_col", default="tft_pred")
    ap.add_argument("--train_end", default="2022-12-31")
    ap.add_argument("--val_end",   default="2023-12-31")
    ap.add_argument("--test_end",  default="2024-12-31")

    ap.add_argument("--capacity_mwh", type=float, default=2.0)
    ap.add_argument("--pmax_mw",      type=float, default=1.0)
    ap.add_argument("--eta_c",        type=float, default=0.95)
    ap.add_argument("--eta_d",        type=float, default=0.95)
    ap.add_argument("--max_daily_cycles", type=float, default=1.1)

    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--warmup_steps", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=16384)
    ap.add_argument("--gamma", type=float, default=0.9995)
    ap.add_argument("--tau",   type=float, default=0.1)
    ap.add_argument("--n_atoms", type=int, default=11)
    ap.add_argument("--Vmin", type=float, default=-5000)
    ap.add_argument("--Vmax", type=float, default=5000)
    ap.add_argument("--lr_actor",  type=float, default=2e-5)
    ap.add_argument("--lr_critic", type=float, default=1e-4)
    ap.add_argument("--lr_alpha",  type=float, default=3e-4)
    ap.add_argument("--init_alpha", type=float, default=1.0)
    ap.add_argument("--risk_beta",  type=float, default=0.0)
    ap.add_argument("--var_rho",    type=float, default=0.1)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--deterministic", action="store_true")

    ap.add_argument("--eps_value", type=float, default=0.05)
    ap.add_argument("--eps_episodes", type=int, default=400)

    ap.add_argument("--do_risk_sweep", action="store_true")
    ap.add_argument("--betas", nargs="+", type=float, default=[0.0, 0.3, 1.0, 3.0])

 # === Fig.4 ===
    ap.add_argument("--do_fig4", action="store_true")
    ap.add_argument("--fig4_betas", nargs="+", type=float, default=[0.0, 0.3, 1.0, 3.0])

    args = ap.parse_args()
    device = "cuda" if args.gpu and torch.cuda.is_available() else "cpu"
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[DEVICE] device={device}, torch_cuda={torch.cuda.is_available()}")

    out_root = Path(args.outdir); out_root.mkdir(parents=True, exist_ok=True)

    rows_all, rows_sweep_all = [], []

    for region in args.regions:
        print(f"\n================= REGION: {region} =================")
        region_dir = out_root / region; region_dir.mkdir(parents=True, exist_ok=True)

        df_all, df_tr, df_va, df_te = load_and_split(
            args.input_csv, region, args.target_col, args.forecast_col,
            args.train_end, args.val_end, args.test_end
        )

 # Q1 
        print(f"[{region}] Q1 no_cycle ...")
        res_A = run_experiment(
            df_tr, df_va, df_te, region_dir,
            use_cycle_limit=False, title_tag="no_cycle",
            episodes=args.episodes, warmup_steps=args.warmup_steps, batch_size=args.batch_size,
            gamma=args.gamma, tau=args.tau, n_atoms=args.n_atoms, Vmin=args.Vmin, Vmax=args.Vmax,
            lr_actor=args.lr_actor, lr_critic=args.lr_critic, lr_alpha=args.lr_alpha, init_alpha=args.init_alpha,
            risk_beta=0.0, var_rho=args.var_rho,
            capacity_mwh=args.capacity_mwh, pmax_mw=args.pmax_mw, eta_c=args.eta_c, eta_d=args.eta_d,
            device=device, seed=args.seed,
            eps_value=args.eps_value, eps_episodes=args.eps_episodes,
            save_weights_path=str(region_dir / "weights_no_cycle.pth")
        )

 # Q2 hasfrom Q1 
        print(f"[{region}] Q2 with_cycle (finetune from Q1) ...")
        res_B = run_experiment(
            df_tr, df_va, df_te, region_dir,
            use_cycle_limit=True, title_tag="with_cycle",
            episodes=args.episodes, warmup_steps=args.warmup_steps, batch_size=args.batch_size,
            gamma=args.gamma, tau=args.tau, n_atoms=args.n_atoms, Vmin=args.Vmin, Vmax=args.Vmax,
            lr_actor=args.lr_actor, lr_critic=args.lr_critic, lr_alpha=args.lr_alpha, init_alpha=args.init_alpha,
            risk_beta=0.0, var_rho=args.var_rho,
            capacity_mwh=args.capacity_mwh, pmax_mw=args.pmax_mw, eta_c=args.eta_c, eta_d=args.eta_d,
            device=device, seed=args.seed,
            eps_value=args.eps_value, eps_episodes=args.eps_episodes,
            load_weights_path=str(region_dir / "weights_no_cycle.pth"),
            save_weights_path=str(region_dir / "weights_with_cycle_finetune.pth")
        )

        df_sum = pd.DataFrame([
            dict(Region=region, Method="DSAC (no cycle)",  **res_A),
            dict(Region=region, Method="DSAC (with cycle)", **res_B),
        ])
        df_sum.to_csv(region_dir / "summary_table_dsac.csv", index=False)
        print(f"[{region}] saved: {region_dir / 'summary_table_dsac.csv'}")
        rows_all.append(df_sum)

 # === risk ===
        if args.do_risk_sweep:
            print(f"[{region}] Q3 risk sweep betas={args.betas}")
            tab = risk_sweep(df_tr, df_va, df_te, region_dir, args, betas=args.betas)
            tab.insert(0, "Region", region)
            rows_sweep_all.append(tab)

 # === Fig.4 0/0.3/1/3 from risk_sweep save load===
        if args.do_fig4:
 # priority risk_sweep output sweepdiralreadyhas
            mp = {}
            for b in args.fig4_betas:
 # risk_sweep weights_beta_{b}.pthby
                wname = f"weights_beta_{str(b).replace('.','_')}.pth"
                wpath = region_dir / wname
                if not wpath.exists():
 print(f"[WARN] {wpath} notincan sweepwillthis β")
                    continue
                mp[float(b)] = str(wpath)

 # has 2 β has
            if len(mp) >= 2:
                print(f"[{region}] Fig.4 using {list(mp.keys())}")
                fig4.render_fig4(
                    input_csv=args.input_csv,
                    region=region,
                    target_col=args.target_col,
                    forecast_col=args.forecast_col,
                    train_end=args.train_end,
                    val_end=args.val_end,
                    test_end=args.test_end,
                    weight_map=mp,
                    betas=sorted(mp.keys()),
                    outdir=str(region_dir / "fig4_like"),
                    device=device,
                    n_atoms=args.n_atoms, Vmin=args.Vmin, Vmax=args.Vmax, var_rho=args.var_rho,
                    lr_actor=args.lr_actor, lr_critic=args.lr_critic, lr_alpha=args.lr_alpha, init_alpha=args.init_alpha
                )
            else:
 print(f"[{region}] Fig.4 to β ")

    if rows_all:
        pd.concat(rows_all, ignore_index=True).to_csv(out_root / "summary_all_regions.csv", index=False)
        print(f"[ALL] saved: {out_root / 'summary_all_regions.csv'}")
    if rows_sweep_all:
        pd.concat(rows_sweep_all, ignore_index=True).to_csv(out_root / "summary_risk_sweep_all_regions.csv", index=False)
        print(f"[ALL] saved: {out_root / 'summary_risk_sweep_all_regions.csv'}")

if __name__ == "__main__":
    main()
