# -*- coding: utf-8 -*-
# plot_dsac_policy_multibeta.py
# β 0, 0.3, 1, 3 DSAC strategySoC × price → Fig.4

import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import torch

import nz_dsac_arbitrage_tft as core

def _price_axis_from_train(csv_path, region, target_col, forecast_col, train_end, val_end, test_end):
    _, df_tr, _, _ = core.load_and_split(csv_path, region, target_col, forecast_col, train_end, val_end, test_end)
    p = df_tr["price_forecast"].dropna().values
    if len(p) < 10:
        return np.linspace(0, 500, 64), df_tr
    pmin, p95 = np.percentile(p, [5, 95])
    return np.linspace(pmin, p95, 64), df_tr

def _fresh_agent(beta, device, n_atoms, Vmin, Vmax, var_rho, lr_actor, lr_critic, lr_alpha, init_alpha):
    return core.DSACAgent(
        state_dim=5, n_actions=3, device=device,
        Vmin=Vmin, Vmax=Vmax, n_atoms=n_atoms,
        gamma=0.9995, tau=0.1,
        lr_actor=lr_actor, lr_critic=lr_critic, lr_alpha=lr_alpha, init_alpha=init_alpha,
        risk_beta=float(beta), var_rho=var_rho
    )

def _load_weights(agent, path, device):
    ckpt = torch.load(path, map_location=device)
    loaded = False
    if isinstance(ckpt, dict):
        if "actor" in ckpt:
            agent.actor.load_state_dict(ckpt["actor"]); loaded = True
        if "critic" in ckpt:
            agent.critic.load_state_dict(ckpt["critic"]); loaded = True
        if not loaded:
            try:
                agent.actor.load_state_dict(ckpt); loaded = True
            except Exception:
                pass
    if not loaded:
 raise RuntimeError(f"from {path} canload ")
    agent.target_critic.load_state_dict(agent.critic.state_dict())

def _policy_grid(agent, prices, socs, hour=12, dow=2, month=6):
    P, S = len(prices), len(socs)
    PP, SS = np.meshgrid(prices, socs)
    states = np.stack([
        np.full_like(PP, hour, dtype=np.float32),
        np.full_like(PP, dow, dtype=np.float32),
        np.full_like(PP, month, dtype=np.float32),
        SS.astype(np.float32),
        PP.astype(np.float32)
    ], axis=-1).reshape(-1, 5)
    with torch.no_grad():
        t = torch.tensor(states, device=agent.device)
        pi, _ = agent.actor(t)
        act = torch.argmax(pi, dim=-1).view(S, P).detach().cpu().numpy().astype(int)
    return act

def render_fig4(input_csv, region, target_col, forecast_col,
                train_end, val_end, test_end,
                weight_map: dict, betas, outdir,
                device="cuda" if torch.cuda.is_available() else "cpu",
                n_atoms=11, Vmin=-5000, Vmax=5000, var_rho=0.1,
                lr_actor=2e-5, lr_critic=1e-4, lr_alpha=3e-4, init_alpha=1.0,
                socs_n=64, hour=12, dow=2, month=6):
    device = torch.device(device)
    prices, df_tr = _price_axis_from_train(input_csv, region, target_col, forecast_col, train_end, val_end, test_end)
    socs = np.linspace(0.0, 1.0, socs_n)

    grids = {}
    for b in betas:
        wpath = weight_map[float(b)]
        agent = _fresh_agent(b, device, n_atoms, Vmin, Vmax, var_rho, lr_actor, lr_critic, lr_alpha, init_alpha)
        _load_weights(agent, wpath, device)
        grids[float(b)] = _policy_grid(agent, prices, socs, hour=hour, dow=dow, month=month)

    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)

 # 2×2 
    cmap = ListedColormap(["#d62728","#aaaaaa","#1f77b4"])
    labels = {0:"discharge", 1:"idle", 2:"charge"}
    fig, axes = plt.subplots(2,2, figsize=(10,8), sharex=True, sharey=True)
    axes = axes.ravel()
    for i,b in enumerate(betas):
        ax = axes[i]; grid = grids[float(b)]
        im = ax.imshow(grid, origin="lower", aspect="auto",
                       extent=[prices[0], prices[-1], socs[0], socs[-1]],
                       cmap=cmap, vmin=-0.5, vmax=2.5)
        ax.set_title(f"β = {b}")
        ax.set_xlabel("Forecasted price"); ax.set_ylabel("State of Charge")
        cbar = fig.colorbar(im, ax=ax, ticks=[0,1,2], fraction=0.046, pad=0.04)
        cbar.ax.set_yticklabels([f"{k}: {v}" for k,v in labels.items()])
    fig.suptitle("DSAC policy projection across betas (SoC vs forecast price)")
    plt.tight_layout(rect=[0,0,1,0.97])
    panel_path = outdir / "policy_projection_DSAC_betas.png"
    plt.savefig(panel_path, dpi=180); plt.close(fig)

 # 
    single_dir = outdir / "policy_by_beta"; single_dir.mkdir(parents=True, exist_ok=True)
    for b in betas:
        plt.figure(figsize=(6.6,5.2))
        grid = grids[float(b)]
        im = plt.imshow(grid, origin="lower", aspect="auto",
                        extent=[prices[0], prices[-1], socs[0], socs[-1]],
                        cmap=cmap, vmin=-0.5, vmax=2.5)
        cbar = plt.colorbar(ticks=[0,1,2]); cbar.ax.set_yticklabels([f"{k}: {v}" for k,v in labels.items()])
        plt.xlabel("Forecasted price"); plt.ylabel("State of Charge")
        plt.title(f"DSAC policy (β={b})"); plt.tight_layout()
        plt.savefig(single_dir / f"policy_heatmap_beta_{str(b).replace('.','_')}.png", dpi=180)
        plt.close()

 # savevalue
    np.savez_compressed(outdir / "policy_grids_DSAC_betas.npz",
                        prices=prices, socs=socs, **{f"grid_beta_{str(b).replace('.','_')}": grids[float(b)]})
    print(f"[OK] Fig4-like saved to: {panel_path} and {single_dir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--region", required=True)
    ap.add_argument("--target_col", default="price_NZ$/MWh")
    ap.add_argument("--forecast_col", default="tft_pred")
    ap.add_argument("--train_end", default="2022-12-31")
    ap.add_argument("--val_end", default="2023-12-31")
    ap.add_argument("--test_end", default="2024-12-31")
    ap.add_argument("--betas", nargs="+", type=float, default=[0.0,0.3,1.0,3.0])
    ap.add_argument("--weight_map", type=str, required=True,
 help='"0=path0;0.3=path03;1=path1;3=path3"')
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_atoms", type=int, default=11)
    ap.add_argument("--Vmin", type=float, default=-5000)
    ap.add_argument("--Vmax", type=float, default=5000)
    ap.add_argument("--var_rho", type=float, default=0.1)
    ap.add_argument("--lr_actor", type=float, default=2e-5)
    ap.add_argument("--lr_critic", type=float, default=1e-4)
    ap.add_argument("--lr_alpha", type=float, default=3e-4)
    ap.add_argument("--init_alpha", type=float, default=1.0)
    args = ap.parse_args()

 # 
    mp = {}
    for seg in args.weight_map.split(";"):
        if not seg.strip(): continue
        k, v = seg.split("=", 1)
        mp[float(k.strip())] = v.strip().strip('"').strip("'")

    render_fig4(args.input_csv, args.region, args.target_col, args.forecast_col,
                args.train_end, args.val_end, args.test_end,
                mp, args.betas, args.outdir,
                device=args.device, n_atoms=args.n_atoms, Vmin=args.Vmin, Vmax=args.Vmax, var_rho=args.var_rho,
                lr_actor=args.lr_actor, lr_critic=args.lr_critic, lr_alpha=args.lr_alpha, init_alpha=args.init_alpha)

if __name__ == "__main__":
    main()
