"""Generate 6 publication-grade 600 DPI English figures (PNG + PDF) for Elsevier Entertainment Computing (v4)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"

plt.rcParams["font.family"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 600
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

METHOD_META = {
    "B1_Static": ("Static", "#94A3B8", ":", 1.4),
    "B2_HeuristicDDA": ("Heuristic DDA", "#F59E0B", "--", 1.5),
    "B3_PID": ("PID", "#3B82F6", "-.", 1.5),
    "B4_MPC": ("RLS-MPC (2D)", "#10B981", "--", 1.8),
    "B4_MPC_Smooth": ("RLS-MPC (Smooth)", "#059669", "-.", 1.7),
    "B4_MPC_MultiObj": ("RLS-MPC (4D Multi-Obj)", "#0D9488", "--", 1.9),
    "B5_PurePPO": ("Pure PPO (4.9k)", "#C084FC", ":", 1.5),
    "B5_PurePPO_Long": ("Pure PPO (50.1k)", "#9333EA", "--", 1.5),
    "B5_PurePPO_FrameStack_4.9k": ("FS-PPO (4.9k)", "#6366F1", ":", 1.5),
    "B5_PurePPO_FrameStack": ("FS-PPO (50.1k)", "#4F46E5", "-.", 1.9),
    "Proposed_MPC_ResidualPPO": ("Proposed (4.9k)", "#DC2626", "-", 2.5),
    "Ablation_StaticBeta": ("w/o Error Gate", "#EC4899", "--", 1.5),
    "Ablation_NoSlewFilterOnly": ("w/o Slew Filter Only", "#FB923C", "-.", 1.5),
    "Ablation_NoSmoothRewardOnly": ("w/o Smooth Reward Only", "#FBBF24", "--", 1.5),
    "Ablation_NoSlewAndNoSmooth": ("w/o Slew & Smooth", "#B45309", ":", 1.5),
    "Ablation_WinRateOnly": ("w/o Exploit Reward", "#0EA5E9", ":", 1.5),
}


def fig1_training_curves() -> None:
    df_orig = pd.read_csv(DATA_DIR / "training_curves.csv")
    df_par = pd.read_csv(DATA_DIR / "training_curves_v4_parity.csv")
    df_long = pd.read_csv(DATA_DIR / "training_pure_ppo_long.csv")
    df_fs_long = pd.read_csv(DATA_DIR / "training_pure_ppo_framestack.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    series_specs = [
        (df_par, "proposed_v4", "Proposed (MPC + ResPPO, 4.9k)", "#DC2626", "-", 2.4),
        (df_par, "no_slew_only_v4", "Abl: w/o Slew Filter Only (4.9k)", "#FB923C", "-.", 1.7),
        (df_par, "winrate_only_v4", "Abl: w/o Exploit Reward (4.9k)", "#0EA5E9", ":", 1.7),
        (df_orig, "pure_ppo", "Pure PPO (4.9k)", "#C084FC", "--", 1.6),
        (df_par, "framestack_4.9k", "Frame-Stacked PPO (4.9k)", "#6366F1", "-.", 1.7),
    ]

    for src, mode, lbl, col, ls, lw in series_specs:
        sub = src[src["mode"] == mode].sort_values("update")
        x_k = sub["update"].to_numpy() * 108.0 / 1000.0
        y_ret = pd.Series(sub["mean_return"]).rolling(3, min_periods=1).mean().to_numpy()
        y_mae = pd.Series(sub["mean_win_mae"]).rolling(3, min_periods=1).mean().to_numpy()
        axes[0].plot(x_k, y_ret, label=lbl, color=col, linestyle=ls, linewidth=lw)
        axes[1].plot(x_k, y_mae, label=lbl, color=col, linestyle=ls, linewidth=lw)

    tail_ret_long = float(df_long.tail(15)["mean_return"].mean())
    tail_mae_long = float(df_long.tail(15)["mean_win_mae"].mean())
    tail_ret_fs = float(df_fs_long.tail(15)["mean_return"].mean())
    tail_mae_fs = float(df_fs_long.tail(15)["mean_win_mae"].mean())

    axes[0].axhline(tail_ret_long, color="#9333EA", linestyle=(0, (3, 2, 1, 2)), linewidth=1.4,
                    label=f"Pure PPO 50.1k Plateau ({tail_ret_long:.1f})")
    axes[0].axhline(tail_ret_fs, color="#4F46E5", linestyle=(0, (5, 2)), linewidth=1.5,
                    label=f"FS-PPO 50.1k Plateau ({tail_ret_fs:.1f})")
    axes[1].axhline(tail_mae_long, color="#9333EA", linestyle=(0, (3, 2, 1, 2)), linewidth=1.4,
                    label=f"Pure PPO 50.1k Plateau ({tail_mae_long:.3f})")
    axes[1].axhline(tail_mae_fs, color="#4F46E5", linestyle=(0, (5, 2)), linewidth=1.5,
                    label=f"FS-PPO 50.1k Plateau ({tail_mae_fs:.3f})")

    axes[0].set_title("(a) Domain-Randomized PPO Training Return (1x vs. 10.3x Budget)", fontsize=9.8, fontweight="bold")
    axes[0].set_xlabel("Training Control Steps (thousands)")
    axes[0].set_ylabel("Mean Episode Return")
    axes[0].grid(True, alpha=0.28)
    axes[0].legend(fontsize=7.2, loc="lower right", frameon=True, framealpha=0.92)

    axes[1].set_title("(b) Training Win-Rate Tracking Error (MAE)", fontsize=9.8, fontweight="bold")
    axes[1].set_xlabel("Training Control Steps (thousands)")
    axes[1].set_ylabel(r"Win-Rate MAE $|w_k - 0.50|$")
    axes[1].grid(True, alpha=0.28)
    axes[1].legend(fontsize=7.2, loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_training_curves.png", dpi=600)
    fig.savefig(FIG_DIR / "fig1_training_curves.pdf")
    plt.close(fig)


def fig2_closed_loop_response() -> None:
    npz = np.load(DATA_DIR / "trajectories_mean_std_v4.npz")
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.3))
    show_methods = [
        "B1_Static",
        "B3_PID",
        "B4_MPC_MultiObj",
        "B5_PurePPO_FrameStack",
        "Proposed_MPC_ResidualPPO",
    ]
    steps = np.arange(80)
    ci_mult = 1.96 / np.sqrt(30.0)

    panels = [
        (axes[0, 0], "S1_SF6_StepShift", "win_rate", "(a) S1 [2D-Style All-Rounder] Skill Step Shifts", "Player Win Rate", [25, 55], 0.50),
        (axes[0, 1], "S3_Dual_ExploitShock", "exploit", "(b) S3 [Cross-Archetype] Adversarial UCB1 Exploit Shock", r"Exploit Dominance ($E_k$)", [20, 50], 0.48),
        (axes[1, 0], "S4_SF6_RosterSwitch", "win_rate", "(c) S4 [2D-Style Profiles] Asymmetric Archetype Switch", "Player Win Rate", [20, 40, 60], 0.50),
        (axes[1, 1], "S5_T8_RosterSwitch", "win_rate", "(d) S5 [3D-Style Profiles] Asymmetric Archetype Switch", "Player Win Rate", [20, 40, 60], 0.50),
    ]

    for ax, sc_name, metric, title, ylabel, dist_steps, ref_line in panels:
        if ref_line is not None:
            ax.axhline(ref_line, color="#0F172A", linestyle="--", linewidth=1.0, alpha=0.65,
                       label="Target / Threshold")
            if metric == "win_rate":
                ax.axhspan(ref_line - 0.12, ref_line + 0.12, color="#22C55E", alpha=0.08)
        for ds in dist_steps:
            ax.axvline(ds, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.8)

        for m in show_methods:
            lbl, col, ls, lw = METHOD_META[m]
            mean = npz[f"{sc_name}__{m}__{metric}__mean"]
            std = npz[f"{sc_name}__{m}__{metric}__std"]
            ci95 = ci_mult * std
            alpha_line = 1.0 if m in ("Proposed_MPC_ResidualPPO", "B4_MPC_MultiObj") else 0.75
            ax.plot(steps, mean, label=lbl, color=col, linestyle=ls, linewidth=lw, alpha=alpha_line)
            if m in ("Proposed_MPC_ResidualPPO", "B4_MPC_MultiObj"):
                ax.fill_between(steps, mean - ci95, mean + ci95, color=col, alpha=0.16 if m == "Proposed_MPC_ResidualPPO" else 0.10)

        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.set_xlabel("Control Step k (M = 10 matches/step)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8.4, frameon=True, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=[0, 0.055, 1, 1])
    fig.savefig(FIG_DIR / "fig2_closed_loop_response.png", dpi=600)
    fig.savefig(FIG_DIR / "fig2_closed_loop_response.pdf")
    plt.close(fig)


def fig3_overall_boxplots() -> None:
    df = pd.read_csv(DATA_DIR / "benchmark_raw_30seeds_v4.csv")
    per_seed = df.groupby(["seed", "method"], as_index=False)[
        ["win_mae", "settling_time", "control_jitter", "episode_return"]
    ].mean()

    core_methods = [
        "B1_Static",
        "B2_HeuristicDDA",
        "B3_PID",
        "B4_MPC",
        "B4_MPC_Smooth",
        "B4_MPC_MultiObj",
        "B5_PurePPO_Long",
        "B5_PurePPO_FrameStack_4.9k",
        "B5_PurePPO_FrameStack",
        "Proposed_MPC_ResidualPPO",
    ]
    short_map = {
        "B1_Static": "Static",
        "B2_HeuristicDDA": "Heur.",
        "B3_PID": "PID",
        "B4_MPC": "MPC\n(2D)",
        "B4_MPC_Smooth": "MPC\n(Sm.)",
        "B4_MPC_MultiObj": "MPC\n(4D)",
        "B5_PurePPO_Long": "PPO\n(50k)",
        "B5_PurePPO_FrameStack_4.9k": "FS-PPO\n(4.9k)",
        "B5_PurePPO_FrameStack": "FS-PPO\n(50k)",
        "Proposed_MPC_ResidualPPO": "Prop.\n(4.9k)",
    }
    short_labels = [short_map[m] for m in core_methods]
    colors = [METHOD_META[m][1] for m in core_methods]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2))
    plot_specs = [
        (axes[0, 0], "win_mae", "(a) Win-Rate Tracking Error MAE (lower is better)", "Win-Rate MAE"),
        (axes[0, 1], "settling_time", "(b) Post-Disturbance Settling Time (lower is better)", "Steps to Settle"),
        (axes[1, 0], "control_jitter", "(c) Control Action Jitter (lower is smoother)", r"Mean $\|\Delta u_k\|_2$"),
        (axes[1, 1], "episode_return", "(d) Composite Multi-Objective Return (higher is better)", "Composite Episode Return"),
    ]

    for ax, col_name, title, ylabel in plot_specs:
        data_list = [per_seed[per_seed["method"] == m][col_name].to_numpy() for m in core_methods]
        bp = ax.boxplot(data_list, tick_labels=short_labels, patch_artist=True, widths=0.56)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.68)
        for med in bp["medians"]:
            med.set_color("#0F172A")
            med.set_linewidth(1.8)
        if col_name == "win_mae":
            ax.axhline(0.1230, color="#0F172A", linestyle="--", linewidth=1.2, alpha=0.75,
                       label="Binomial Oracle Floor (M=10: 0.123)")
            ax.legend(fontsize=7.8, loc="upper right", frameon=True)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelsize=7.8)
        ax.grid(True, axis="y", alpha=0.28)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_benchmark_boxplots.png", dpi=600)
    fig.savefig(FIG_DIR / "fig3_benchmark_boxplots.pdf")
    plt.close(fig)


def fig4_pareto_and_ablation() -> None:
    raw_df = pd.read_csv(DATA_DIR / "benchmark_raw_30seeds_v4.csv")
    per_seed = raw_df.groupby(["seed", "method"], as_index=False)[
        ["win_mae", "control_jitter", "episode_return", "sat_rate"]
    ].mean()
    means = per_seed.groupby("method")[["win_mae", "control_jitter", "episode_return", "sat_rate"]].mean().to_dict(orient="index")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

    scatter_methods = [
        "B1_Static",
        "B2_HeuristicDDA",
        "B3_PID",
        "B4_MPC",
        "B4_MPC_Smooth",
        "B4_MPC_MultiObj",
        "B5_PurePPO_Long",
        "B5_PurePPO_FrameStack_4.9k",
        "B5_PurePPO_FrameStack",
        "Proposed_MPC_ResidualPPO",
        "Ablation_StaticBeta",
        "Ablation_NoSlewFilterOnly",
        "Ablation_NoSlewAndNoSmooth",
    ]
    label_offsets = {
        "B1_Static": (-32, 14),
        "B2_HeuristicDDA": (14, 16),
        "B3_PID": (12, -4),
        "B4_MPC": (46, 20),
        "B4_MPC_Smooth": (-58, 56),
        "B4_MPC_MultiObj": (48, 52),
        "B5_PurePPO_Long": (10, -24),
        "B5_PurePPO_FrameStack_4.9k": (-16, 14),
        "B5_PurePPO_FrameStack": (-64, -8),
        "Proposed_MPC_ResidualPPO": (-42, -46),
        "Ablation_StaticBeta": (-4, -34),
        "Ablation_NoSlewFilterOnly": (42, -4),
        "Ablation_NoSlewAndNoSmooth": (6, 24),
    }

    for m in scatter_methods:
        lbl, col, _, _ = METHOD_META[m]
        d = means[m]
        sz = 210 if m == "Proposed_MPC_ResidualPPO" else 80
        marker = "*" if m == "Proposed_MPC_ResidualPPO" else "o"
        axes[0].scatter(d["win_mae"], d["control_jitter"], s=sz, color=col, marker=marker,
                        edgecolors="#0F172A", linewidths=0.8, zorder=5)
        ox, oy = label_offsets.get(m, (8, 4))
        axes[0].annotate(
            lbl,
            (d["win_mae"], d["control_jitter"]),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=7.3,
            fontweight="bold" if m == "Proposed_MPC_ResidualPPO" else "normal",
            arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.6},
        )

    axes[0].set_title("(a) Tracking Error (MAE) vs. Action Jitter Pareto View", fontsize=9.8, fontweight="bold")
    axes[0].set_xlabel("Win-Rate MAE (left is better)")
    axes[0].set_ylabel(r"Control Jitter $\|\Delta u_k\|_2$ (down is smoother)")
    axes[0].set_xlim(0.126, 0.226)
    axes[0].set_ylim(-0.02, 0.42)
    axes[0].grid(True, alpha=0.28)

    # Panel (b): Decoupled 2x2 Slew/Smooth + Component Ablation Study (Composite Return & Saturation Rate!)
    abl_methods = [
        ("Proposed_MPC_ResidualPPO", "Proposed\n(Full)"),
        ("B4_MPC_MultiObj", "4D Multi-Obj\nMPC Only"),
        ("Ablation_NoSmoothRewardOnly", "w/o Smooth\nReward Only"),
        ("Ablation_StaticBeta", "w/o Error\nGate"),
        ("Ablation_WinRateOnly", "w/o Exploit\nReward"),
        ("Ablation_NoSlewFilterOnly", "w/o Slew\nFilter Only"),
        ("B5_PurePPO_FrameStack_4.9k", "w/o MPC\n(FS 4.9k)"),
        ("Ablation_NoSlewAndNoSmooth", "w/o Slew &\nSmooth"),
    ]
    x = np.arange(len(abl_methods))
    rets = [means[m]["episode_return"] for m, _ in abl_methods]
    sats = [means[m]["sat_rate"] * 100.0 for m, _ in abl_methods]
    bar_cols = ["#DC2626", "#0D9488", "#FBBF24", "#EC4899", "#0EA5E9", "#FB923C", "#6366F1", "#B45309"]

    bars = axes[1].bar(x, rets, width=0.58, color=bar_cols, alpha=0.86, edgecolor="#0F172A", linewidth=0.6)
    for rect, r_val, sat_val in zip(bars, rets, sats):
        sat_txt = f"\n(Sat {sat_val:.1f}%)" if sat_val >= 1.0 else ""
        axes[1].text(rect.get_x() + rect.get_width() / 2.0, r_val - 0.45, f"{r_val:.2f}{sat_txt}",
                     ha="center", va="top", fontsize=7.0, fontweight="bold", color="#0F172A")

    axes[1].axhline(0.0, color="#0F172A", linewidth=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in abl_methods], fontsize=7.2)
    axes[1].set_title("(b) Decoupled Component Ablation (30-Seed Return & Saturation)", fontsize=9.8, fontweight="bold")
    axes[1].set_ylabel("Composite Episode Return (higher / less negative is better)")
    axes[1].set_ylim(-20.5, 1.0)
    axes[1].grid(True, axis="y", alpha=0.28)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_pareto_and_ablation.png", dpi=600)
    fig.savefig(FIG_DIR / "fig4_pareto_and_ablation.pdf")
    plt.close(fig)


def fig5_character_and_sensitivity() -> None:
    char_df = pd.read_csv(DATA_DIR / "per_character_30seeds_v4.csv")
    sdf = pd.read_csv(RES_DIR / "sensitivity_grid_30seeds.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    ax0, ax1 = axes[0], axes[1]

    chars = ["SF6_Ryu", "SF6_Cammy", "SF6_Zangief", "T8_Jin", "T8_Hwoarang", "T8_King"]
    short_c = ["A1\n2D-AllRnd", "A2\n2D-Rush", "A3\n2D-Grap", "B1\n3D-AllRnd", "B2\n3D-Rush", "B3\n3D-Grap"]
    x = np.arange(len(chars))
    w = 0.21

    for idx, (m_key, lbl, col) in enumerate([
        ("B1_Static", "Static", "#94A3B8"),
        ("B3_PID", "PID", "#3B82F6"),
        ("B4_MPC_MultiObj", "4D RLS-MPC", "#0D9488"),
        ("Proposed_MPC_ResidualPPO", "Proposed", "#DC2626"),
    ]):
        sub = char_df[char_df["method"] == m_key].groupby("character")["win_mae"].mean()
        vals = [float(sub.get(c, 0.0)) for c in chars]
        ax0.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.88)

    ax0.set_xticks(x)
    ax0.set_xticklabels(short_c, fontsize=8.2)
    ax0.set_title("(a) Per-Archetype Win-Rate MAE (30-Seed Mean)", fontsize=9.8, fontweight="bold")
    ax0.set_ylabel("Win-Rate MAE (lower is better)")
    ax0.set_ylim(0.0, 0.305)
    ax0.grid(True, axis="y", alpha=0.28)
    ax0.legend(fontsize=7.8, loc="upper right", frameon=True, ncol=2)

    piv = sdf.pivot(index="beta", columns="slew_limit", values="episode_return")
    arr = piv.to_numpy()
    im = ax1.imshow(arr, cmap="YlGnBu", aspect="auto")
    ax1.set_xticks(range(len(piv.columns)))
    ax1.set_xticklabels([f"{c:.2f}" for c in piv.columns], fontsize=9)
    ax1.set_yticks(range(len(piv.index)))
    ax1.set_yticklabels([f"{r:.2f}" for r in piv.index], fontsize=9)

    best_idx = np.unravel_index(int(np.argmax(arr)), arr.shape)
    vmin, vmax = float(arr.min()), float(arr.max())
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            norm_v = (val - vmin) / max(1e-9, vmax - vmin)
            txt_col = "white" if norm_v > 0.62 else "#0F172A"
            mark = "*" if (i, j) == best_idx else ("+" if (piv.index[i] == 0.28 and piv.columns[j] == 0.25) else "")
            ax1.text(j, i, f"{val:.2f}{mark}", ha="center", va="center",
                     fontsize=9.0, fontweight="bold", color=txt_col)

    # Highlight nominal operating point (beta_0=0.28, slew=0.25) with crisp red box
    nom_r = list(piv.index).index(0.28)
    nom_c = list(piv.columns).index(0.25)
    rect = patches.Rectangle((nom_c - 0.48, nom_r - 0.48), 0.96, 0.96,
                             linewidth=2.2, edgecolor="#DC2626", facecolor="none")
    ax1.add_patch(rect)

    ax1.set_xlabel(r"Slew-Rate Filter Limit ($\Delta u_{\max}$)")
    ax1.set_ylabel(r"Error-Gated Residual Scale ($\beta_0$)")
    ax1.set_title(r"(b) 30-Seed $(\beta_0, \Delta u_{\max})$ Grid ($\kappa=22$; box = nominal, * = max)", fontsize=9.4, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_character_and_sensitivity.png", dpi=600)
    fig.savefig(FIG_DIR / "fig5_character_and_sensitivity.pdf")
    plt.close(fig)


def fig6_kappa_and_sliding_window() -> None:
    kdf = pd.read_csv(RES_DIR / "sensitivity_kappa_30seeds.csv").sort_values("kappa")
    sldf = pd.read_csv(DATA_DIR / "sliding_window_30seeds_v4.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    # Panel (a): Error-Gate Decay kappa Sensitivity (30 seeds, dual-axis Return + Win-Rate MAE)
    ax0 = axes[0]
    k_vals = kdf["kappa"].to_numpy()
    ret_vals = kdf["episode_return"].to_numpy()
    ret_se = kdf["return_sd"].to_numpy() / np.sqrt(30.0)
    mae_vals = kdf["win_mae"].to_numpy()

    l1 = ax0.errorbar(k_vals, ret_vals, yerr=1.96 * ret_se, fmt="-o", color="#DC2626", linewidth=2.2,
                      capsize=3.5, label="Composite Return (left axis)")
    ax0.axvline(22.0, color="#64748B", linestyle="--", linewidth=1.1, alpha=0.8)
    ax0.text(23.5, -2.02, r"Nominal $\kappa=22$", fontsize=7.8, color="#334155")
    ax0.set_xlabel(r"Error-Gate Decay Coefficient ($\kappa$)")
    ax0.set_ylabel("Composite Episode Return (higher is better)", color="#DC2626")
    ax0.tick_params(axis="y", labelcolor="#DC2626")
    ax0.set_xticks(k_vals)
    ax0.grid(True, alpha=0.28)

    ax0_r = ax0.twinx()
    ax0_r.spines["top"].set_visible(False)
    l2 = ax0_r.plot(k_vals, mae_vals, "--s", color="#2563EB", linewidth=1.8, markersize=5.5,
                    label="Win-Rate MAE (right axis)")
    ax0_r.set_ylabel("Win-Rate MAE (lower is better)", color="#2563EB")
    ax0_r.tick_params(axis="y", labelcolor="#2563EB")
    ax0_r.set_ylim(0.145, 0.157)

    lines = [l1] + l2
    labels = [l.get_label() for l in lines]
    ax0.legend(lines, labels, fontsize=7.8, loc="lower right", frameon=True)
    ax0.set_title(r"(a) Error-Gate Decay $\kappa$ Sensitivity (30-Seed Mean $\pm$ 95% CI)", fontsize=9.6, fontweight="bold")

    # Panel (b): Single-Match / Sliding-Window Real-Time Responsiveness (Settling Time in MATCHES & Tension)
    ax1 = axes[1]
    sl_grp = sldf.groupby(["window_W", "method"])[["settling_matches", "tension"]].mean().reset_index()
    regimes = [("W=1\n(1-Match)", 1), ("W=5\n(Sliding)", 5), ("W=10\n(Sliding)", 10)]
    x = np.arange(len(regimes))
    w = 0.25
    compare_m = [
        ("B4_MPC", "RLS-MPC (2D)", "#10B981"),
        ("B4_MPC_MultiObj", "RLS-MPC (4D)", "#0D9488"),
        ("Proposed_MPC_ResidualPPO", "Proposed (Zero-Shot)", "#DC2626"),
    ]
    for idx, (m_key, lbl, col) in enumerate(compare_m):
        settl_vals = [
            float(sl_grp[(sl_grp["window_W"] == W) & (sl_grp["method"] == m_key)]["settling_matches"].iloc[0])
            for _, W in regimes
        ]
        tens_vals = [
            float(sl_grp[(sl_grp["window_W"] == W) & (sl_grp["method"] == m_key)]["tension"].iloc[0])
            for _, W in regimes
        ]
        bars = ax1.bar(x + (idx - 1) * w, settl_vals, width=w, label=lbl, color=col, alpha=0.86,
                       edgecolor="#0F172A", linewidth=0.5)
        for rect, sv, tv in zip(bars, settl_vals, tens_vals):
            ax1.text(rect.get_x() + rect.get_width() / 2.0, sv + 0.7, f"{sv:.1f}m\n({tv:.3f})",
                     ha="center", va="bottom", fontsize=6.6, fontweight="bold" if m_key == "Proposed_MPC_ResidualPPO" else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels([r for r, _ in regimes], fontsize=8.6)
    ax1.set_ylim(0, 44)
    ax1.set_ylabel("Match-Level Settling Time (Matches; lower is faster)")
    ax1.set_title("(b) Per-Match Update ($M_{upd}=1$): Settling & (Tension)", fontsize=9.4, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.28)
    ax1.legend(fontsize=7.6, loc="upper left", frameon=True)
    ax1.text(0.50, 26.5, "Ref: Batch M=10 settles in\n~82 matches (~6.5x slower)",
             fontsize=7.2, color="#334155", style="italic", ha="center",
             bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"})

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_kappa_and_sliding_window.png", dpi=600)
    fig.savefig(FIG_DIR / "fig6_kappa_and_sliding_window.pdf")
    plt.close(fig)


def fig7_multiseed_and_ood() -> None:
    r1 = json.loads((RES_DIR / "round1_fortification_summary.json").read_text(encoding="utf-8"))
    ind = r1["in_dist_5_train_seeds"]
    ood = r1["ood_benchmark"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel (a): 5-Training-Seed Reliability (In-Distribution Composite Return: Mean +/- Inter-Seed SD & Worst Seed)
    ax0 = axes[0]
    specs = [
        ("Proposed_4.9k", "Proposed\n(4.9k, 1x)", "#DC2626"),
        ("Proposed_Tactical_Retrained", "Tactical-Only\nRetrained (4.9k)", "#0D9488"),
        ("FS_PPO_50.1k", "FS-PPO\n(50.1k, 10.3x)", "#4F46E5"),
        ("FS_PPO_4.9k", "FS-PPO\n(4.9k, 1x)", "#94A3B8"),
    ]
    x = np.arange(len(specs))
    means = [ind[k]["return"]["mean"] for k, _, _ in specs]
    sds = [ind[k]["return"]["train_seed_sd"] for k, _, _ in specs]
    worsts = [ind[k]["return"]["worst"] for k, _, _ in specs]
    cols = [c for _, _, c in specs]

    bars = ax0.bar(x, means, yerr=sds, width=0.52, color=cols, alpha=0.84,
                   edgecolor="#0F172A", linewidth=0.7, capsize=5,
                   error_kw={"ecolor": "#0F172A", "elinewidth": 1.3})
    ax0.scatter(x, worsts, color="#FACC15", edgecolor="#0F172A", marker="D", s=68, zorder=6,
                label="Worst of 5 Training Seeds")
    for xi, m_val, sd_val, w_val in zip(x, means, sds, worsts):
        ax0.text(xi, 0.75, f"{m_val:.2f}±{sd_val:.2f}",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F172A")
        ax0.text(xi, w_val - 1.15, f"Worst: {w_val:.2f}",
                 ha="center", va="top", fontsize=7.0, color="#334155", style="italic")

    ax0.axhline(0.0, color="#0F172A", linewidth=0.8)
    if "B4_MPC_Smooth" in ind:
        mpc_sm = ind["B4_MPC_Smooth"]["return"]["mean"]
        ax0.axhline(mpc_sm, color="#059669", linestyle="--", linewidth=1.35, zorder=4,
                    label=f"Smooth RLS-MPC ({mpc_sm:.2f})")
    ax0.set_xticks(x)
    ax0.set_xticklabels([lbl for _, lbl, _ in specs], fontsize=8.2)
    ax0.set_ylim(-37.0, 4.2)
    ax0.set_ylabel("Composite Episode Return (higher is better)")
    ax0.set_title("(a) 5-Training-Seed Reliability (Mean ± Inter-Seed SD & Worst Seed)", fontsize=9.2, fontweight="bold")
    ax0.grid(True, axis="y", alpha=0.28)
    ax0.legend(fontsize=7.5, loc="lower left", frameon=True)

    # Panel (b): 3-Regime OOD Extreme Generalization (Win-Rate MAE, lower is better)
    ax1 = axes[1]
    regimes = [
        ("OOD1_ExtremeBossGlass", "OOD1: Extreme\nBoss vs Glass"),
        ("OOD2_LivePatchShift", "OOD2: Live-Patch\nActuator Shift"),
        ("OOD3_SlidingW5_ZeroShot", "OOD3: Per-Match\nSliding W=5"),
    ]
    ood_methods = [
        ("B1_Static", "Static", "#94A3B8"),
        ("FS_PPO_50.1k", "FS-PPO (50.1k)", "#4F46E5"),
        ("B4_MPC_MultiObj", "4D RLS-MPC", "#0D9488"),
        ("B4_MPC_Smooth", "Smooth MPC", "#059669"),
        ("Proposed_4.9k", "Proposed (4.9k)", "#DC2626"),
    ]
    xr = np.arange(len(regimes))
    w = 0.165
    for idx, (m_key, lbl, col) in enumerate(ood_methods):
        vals = [ood[rk][m_key]["win_mae"]["mean"] for rk, _ in regimes]
        errs = [ood[rk][m_key]["win_mae"]["sd"] for rk, _ in regimes]
        bars = ax1.bar(xr + (idx - 2) * w, vals, yerr=errs, width=w, label=lbl, color=col,
                       alpha=0.86, edgecolor="#0F172A", linewidth=0.5, capsize=2.2,
                       error_kw={"elinewidth": 0.9})
        if m_key in ("FS_PPO_50.1k", "Proposed_4.9k"):
            for rect, v, e in zip(bars, vals, errs):
                ax1.text(rect.get_x() + rect.get_width() / 2.0, v + e + 0.006, f"{v:.3f}",
                         ha="center", va="bottom", fontsize=6.6,
                         fontweight="bold" if m_key == "Proposed_4.9k" else "normal",
                         color="#DC2626" if m_key == "Proposed_4.9k" else "#3730A3")

    ax1.set_xticks(xr)
    ax1.set_xticklabels([rl for _, rl in regimes], fontsize=8.3)
    ax1.set_ylim(0.0, 0.435)
    ax1.set_ylabel("Win-Rate MAE (lower is better)")
    ax1.set_title("(b) OOD Extreme Generalization (5 Train × 15 Eval Seeds)", fontsize=9.2, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.28)
    ax1.legend(fontsize=7.4, loc="upper right", frameon=True, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_multiseed_and_ood.png", dpi=600)
    fig.savefig(FIG_DIR / "fig7_multiseed_and_ood.pdf")
    plt.close(fig)


def fig8_cross_engine_2d() -> None:
    r1 = json.loads((RES_DIR / "round1_fortification_summary.json").read_text(encoding="utf-8"))
    r2 = json.loads((RES_DIR / "round2_cross_engine_2d_summary.json").read_text(encoding="utf-8"))
    acf = r1["multilag_acf_stationary"]
    ov2d = r2["overall_2d"]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))

    # Panel (a): Multi-Lag Stationary ACF (lags 1..9) & Variance Ratio
    ax0 = axes[0]
    lags = np.arange(1, 10)
    for key, lbl, col, mk, ls in [
        ("W1", f"W=1 (VarRatio={acf['W1']['empirical_var_ratio_vs_iid']:.2f})", "#0EA5E9", "o", "-"),
        ("W5", f"W=5 (VarRatio={acf['W5']['empirical_var_ratio_vs_iid']:.2f})", "#DC2626", "s", "-"),
        ("W10", f"W=10 (VarRatio={acf['W10']['empirical_var_ratio_vs_iid']:.2f})", "#64748B", "^", "--"),
    ]:
        ys = [acf[key][f"rho_{h}"] for h in lags]
        ax0.plot(lags, ys, marker=mk, linestyle=ls, color=col, linewidth=2.0, markersize=5.5, label=lbl)

    ax0.axhline(0.0, color="#0F172A", linewidth=0.9)
    ax0.axvspan(3.7, 7.3, color="#FEE2E2", alpha=0.45, label="W=5 Delayed Neg. Feedback (Lags 4–7)")
    ax0.set_xticks(lags)
    ax0.set_ylim(-0.185, 0.175)
    ax0.set_xlabel("Match Lag $h$")
    ax0.set_ylabel(r"Stationary Win-Outcome ACF $\rho_h$")
    ax0.set_title("(a) Multi-Lag ACF Proof of Sub-Oracle Rolling-10 Variance", fontsize=9.4, fontweight="bold")
    ax0.grid(True, alpha=0.28)
    ax0.legend(fontsize=7.3, loc="upper right", frameon=True, framealpha=0.94)

    # Panel (b): Independent 60 Hz 2D Cross-Simulator Transfer (Composite Return)
    ax1 = axes[1]
    order_2d = [
        ("B1_Static", "Static", "#94A3B8"),
        ("B2_HeuristicDDA", "Heur.\nDDA", "#F59E0B"),
        ("B3_PID", "PID", "#3B82F6"),
        ("B4_MPC_Smooth", "Smooth\nMPC", "#059669"),
        ("B4_MPC_MultiObj", "4D\nMPC", "#0D9488"),
        ("FS_PPO_50.1k", "FS-PPO\n50.1k\n(0-Shot)", "#4F46E5"),
        ("Proposed_4.9k", "Proposed\n4.9k\n(0-Shot)", "#EF4444"),
    ]
    if "Proposed_2D_Adapted" in ov2d:
        order_2d.append(("Proposed_2D_Adapted", "Proposed\n2D-Adapt\n(+2.16k)", "#991B1B"))

    x2 = np.arange(len(order_2d))
    rets = [ov2d[k]["return"]["mean"] for k, _, _ in order_2d]
    sds = [ov2d[k]["return"]["sd"] for k, _, _ in order_2d]
    cols = [c for _, _, c in order_2d]

    bars = ax1.bar(x2, rets, yerr=sds, width=0.58, color=cols, alpha=0.86,
                   edgecolor="#0F172A", linewidth=0.6, capsize=3.2,
                   error_kw={"ecolor": "#0F172A", "elinewidth": 1.1})
    for rect, r_val, sd_val in zip(bars, rets, sds):
        ax1.text(rect.get_x() + rect.get_width() / 2.0, r_val - sd_val - 0.55, f"{r_val:.2f}",
                 ha="center", va="top", fontsize=7.1, fontweight="bold", color="#0F172A")

    ax1.axhline(ov2d["B1_Static"]["return"]["mean"], color="#64748B", linestyle=":", linewidth=1.1,
                label="Uncontrolled Static Baseline")
    ax1.axhline(0.0, color="#0F172A", linewidth=0.8)
    ax1.set_xticks(x2)
    ax1.set_xticklabels([lbl for _, lbl, _ in order_2d], fontsize=7.2)
    ax1.set_ylim(-29.5, 0.8)
    ax1.set_ylabel("Composite Episode Return (higher is better)")
    ax1.set_title("(b) Independent 60 Hz 2D Higher-Fidelity Cross-Simulator Transfer", fontsize=9.4, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.28)
    ax1.legend(fontsize=7.6, loc="lower left", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_cross_engine_2d.png", dpi=600)
    fig.savefig(FIG_DIR / "fig8_cross_engine_2d.pdf")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig1_training_curves()
    fig2_closed_loop_response()
    fig3_overall_boxplots()
    fig4_pareto_and_ablation()
    fig5_character_and_sensitivity()
    fig6_kappa_and_sliding_window()
    fig7_multiseed_and_ood()
    fig8_cross_engine_2d()
    print(f"Generated 8 publication-grade English 600 DPI figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
