"""Generate all 6 publication-grade vector figures for the Elsevier SIMPAT manuscript.
Saves PDF (fonttype=42) to results/figures/, manuscript/figures/, and overleaf_simpat/figures/,
plus 220-DPI PNG previews to results/figures/preview/ for visual inspection.
"""

from __future__ import annotations

from collections import deque
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cloud_edge_des.simulator import (
    ACTION_DIM,
    CloudEdgeDESPlant,
    SLA_LATENCY_MS,
    STATE_DIM,
    TARGET_SLA,
    load_trace,
    make_evaluation_scenarios,
)
from cloud_edge_des.controllers import (
    DelayAlignedRLSMPC,
    FrameStackedPPOController,
    GaussianMLPActorCritic,
    InnovationGatedResidualController,
)

# Elsevier publication styling (Okabe-Ito colorblind-safe palette, fonttype=42)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})

C_CRN   = "#0072B2"   # Deep blue (Proposed CRN-ResPPO)
C_STD   = "#56B4E9"   # Sky blue (Std-ResPPO)
C_MPC   = "#009E73"   # Teal green (Smooth RLS-MPC)
C_FS100 = "#D55E00"   # Vermilion (FS-PPO 100k)
C_FS10  = "#E69F00"   # Amber (FS-PPO 10k)
C_PID   = "#CC79A7"   # Muted purple (PID)
C_HPA   = "#7F7F7F"   # Neutral gray (HPA)
C_RED   = "#B22222"   # Accent crimson (Fault / Gate)

OUT_DIRS = [
    ROOT / "results" / "figures",
    ROOT / "manuscript" / "figures",
    ROOT / "overleaf_simpat" / "figures",
]
PREVIEW_DIR = ROOT / "results" / "figures" / "preview"


def _save_fig(fig: plt.Figure, stem: str) -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    pdf_main = OUT_DIRS[0] / f"{stem}.pdf"
    fig.savefig(pdf_main, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(PREVIEW_DIR / f"{stem}.png", format="png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    for d in OUT_DIRS[1:]:
        shutil.copy2(pdf_main, d / f"{stem}.pdf")
    plt.close(fig)
    print(f"  Saved {stem}.pdf (+ preview PNG)")


def _draw_box(ax, x, y, w, h, title, body, fc, ec, title_c="#111111"):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=3
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.74, title, ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=title_c, zorder=4)
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
            fontsize=7.1, color="#222222", zorder=4, linespacing=1.22)


def _draw_arrow(ax, x0, y0, x1, y1, color="#333333", ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=1.25, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=5
    )
    ax.add_patch(arr)


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.8, 4.95))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 0.64)
    ax.axis("off")

    lbl_box = dict(facecolor="#FAFAFA", edgecolor="none", pad=0.8)
    lbl_top = dict(facecolor="#F2F7FC", edgecolor="none", pad=0.8)

    # Offline CRN Twin Training dashed zone (top)
    crn_bg = FancyBboxPatch(
        (0.015, 0.440), 0.97, 0.185, boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="#F2F7FC", edgecolor=C_CRN, linewidth=1.15, linestyle="--", zorder=1
    )
    ax.add_patch(crn_bg)
    ax.text(0.03, 0.605, "Offline Substream-Synchronized CRN Training (Equal 20k Simulator Calls: 10k Twin A + 10k Twin B)",
            fontsize=8.3, fontweight="bold", color=C_CRN, ha="left", va="center")

    _draw_box(ax, 0.032, 0.462, 0.245, 0.116, "Twin A: Baseline DES Plant",
              "3D Smooth RLS-MPC only\nPer-epoch RNG substream $\\mathcal{S}(s, k)$", "#FFFFFF", C_MPC)
    _draw_box(ax, 0.355, 0.462, 0.265, 0.116, "Twin B: Coupled Hybrid DES Plant",
              "MPC + Gated Residual Policy\nIdentical substream $\\mathcal{S}(s, k)$", "#FFFFFF", C_CRN)
    _draw_box(ax, 0.705, 0.462, 0.262, 0.116, "CRN-Denoised PPO Update",
              "Differential reward: $r_B(k) - r_A(k)$\nNear-zero head $\\rightarrow$ safe warm-start", "#E8F3FC", C_CRN)

    _draw_arrow(ax, 0.286, 0.520, 0.346, 0.520, C_CRN, ls=":")
    ax.text(0.316, 0.548, "Sync\nCRN", fontsize=6.9, ha="center", va="center", color=C_CRN, fontweight="bold", bbox=lbl_top)
    _draw_arrow(ax, 0.629, 0.520, 0.696, 0.520, C_CRN)
    ax.text(0.662, 0.543, "$r_B - r_A$", fontsize=7.2, ha="center", va="center", color=C_CRN, fontweight="bold", bbox=lbl_top)

    # Online Closed-Loop Control zone (bottom)
    on_bg = FancyBboxPatch(
        (0.015, 0.014), 0.97, 0.376, boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="#FAFAFA", edgecolor="#555555", linewidth=1.0, zorder=1
    )
    ax.add_patch(on_bg)
    ax.text(0.03, 0.372, "Online Closed-Loop Deployment (3D Delay-Aligned RLS-MPC + Innovation-Gated Residual PPO)",
            fontsize=8.3, fontweight="bold", color="#222222", ha="left", va="center")

    _draw_box(ax, 0.032, 0.130, 0.195, 0.180, "Request-Level DES Plant",
              "Wikimedia Poisson arrivals\nPareto jobs, $G/G/c$ heaps\nCubic DVFS + cold-start boot", "#FFF7E6", C_FS10)
    _draw_box(ax, 0.285, 0.232, 0.205, 0.114, "3D Delay-Aligned RLS-MPC",
              "Timestamp lag $\\delta_k$ detection\nAligned RLS (SLA, P95, Tier Bal.)\nPGD-QP + downscale stab.", "#E9F7F2", C_MPC)
    _draw_box(ax, 0.285, 0.068, 0.205, 0.114, "Residual PPO Policy (MLP)",
              "18D ($\\mathbf{o}_k, \\mathbf{u}_{\\mathrm{MPC}}$) $\\rightarrow$ 32-32 $\\rightarrow \\mathbb{R}^4$\nLearns cubic DVFS vs. linear\ncloud & offload coordination", "#E8F3FC", C_CRN)
    _draw_box(ax, 0.562, 0.068, 0.200, 0.114, "Innovation Gate + CBF",
              "$\\beta_k = \\beta_0 \\exp(-\\kappa_1[\\Delta w]_+^2 - \\kappa_2 e_{\\mathrm{inn}}^2)$\n1-step OOD fallback +\nasymmetric warm-pool CBF", "#FDECEC", C_RED, C_RED)
    _draw_box(ax, 0.562, 0.232, 0.200, 0.114, "Summation & Mixing",
              "$\\mathbf{u}_{\\mathrm{cmd}} = \\mathbf{u}_{\\mathrm{MPC}} + \\beta_k \\mathbf{a}_{\\mathrm{safe}}$\nPreserves MPC stability\nunder severe OOD outage", "#F4F4F4", "#555555")
    _draw_box(ax, 0.804, 0.130, 0.166, 0.180, "Slew & Box Filter",
              "Asymmetric lag downscale\nEmergency DVFS boost\nOutputs $\\mathbf{u}_k \\in [-1, 1]^4$", "#F5EEF8", C_PID)

    # Online arrows with clean corridors and white pill label boxes (zero border overlap!)
    _draw_arrow(ax, 0.236, 0.275, 0.276, 0.275, "#333333")
    _draw_arrow(ax, 0.236, 0.165, 0.276, 0.128, "#333333")
    ax.text(0.256, 0.298, "$\\mathbf{y}_{k-\\delta}$", fontsize=7.2, ha="center", va="center", color="#333333", bbox=lbl_box, zorder=7)

    _draw_arrow(ax, 0.499, 0.290, 0.553, 0.290, C_MPC)
    ax.text(0.526, 0.312, "$\\mathbf{u}_{\\mathrm{MPC}}$", fontsize=7.0, ha="center", va="center", color=C_MPC, fontweight="bold", bbox=lbl_box, zorder=7)

    # u_MPC feed into Residual Policy (vertical corridor between y=0.224 and y=0.190)
    _draw_arrow(ax, 0.388, 0.223, 0.388, 0.191, C_MPC, ls=":")
    ax.text(0.348, 0.207, "$\\mathbf{u}_{\\mathrm{MPC}}$", fontsize=6.7, ha="center", va="center", color=C_MPC, bbox=lbl_box, zorder=7)

    # Innovation norm feed from MPC to Gate (clean diagonal in central corridor)
    _draw_arrow(ax, 0.499, 0.240, 0.553, 0.178, C_RED, ls="--")
    ax.text(0.526, 0.212, "$e_{\\mathrm{inn}}$", fontsize=7.0, ha="center", va="center", color=C_RED, fontweight="bold", bbox=lbl_box, zorder=7)

    _draw_arrow(ax, 0.499, 0.124, 0.553, 0.124, C_CRN)
    ax.text(0.526, 0.101, "$\\mathbf{a}_{\\mathrm{res}}$", fontsize=7.0, ha="center", va="center", color=C_CRN, fontweight="bold", bbox=lbl_box, zorder=7)

    _draw_arrow(ax, 0.662, 0.191, 0.662, 0.223, C_RED)
    ax.text(0.715, 0.207, "$\\beta_k \\mathbf{a}_{\\mathrm{safe}}$", fontsize=7.0, ha="center", va="center", color=C_RED, fontweight="bold", bbox=lbl_box, zorder=7)

    _draw_arrow(ax, 0.771, 0.268, 0.803, 0.268, "#333333")

    # Clean bottom feedback bus well below all boxes (y = 0.030)
    ax.plot([0.890, 0.890, 0.130, 0.130], [0.121, 0.030, 0.030, 0.121], color="#333333", lw=1.3, zorder=2)
    _draw_arrow(ax, 0.130, 0.080, 0.130, 0.121, "#333333")
    ax.text(0.510, 0.041, "Applied physical controls $\\mathbf{u}_k = (f_{\\mathrm{edge}}, C_{\\mathrm{cloud}}, p_{\\mathrm{edge}}, s_{\\mathrm{div}})$",
            fontsize=7.3, color="#222222", ha="center", va="center", bbox=lbl_box, zorder=7)

    # Clean orthogonal weight transfer arrow from Offline CRN -> Online Residual Policy via central corridor
    ax.plot([0.836, 0.836, 0.526, 0.526, 0.502], [0.453, 0.414, 0.414, 0.155, 0.155],
            color=C_CRN, lw=1.25, ls="--", zorder=6)
    _draw_arrow(ax, 0.526, 0.155, 0.499, 0.155, C_CRN, ls="--")
    ax.text(0.682, 0.414, "Trained residual weights $\\bm{\\theta}^*$" if False else "Trained residual weights $\\theta^*$",
            fontsize=7.2, color=C_CRN, fontweight="bold", ha="center", va="center",
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.2), zorder=8)

    _save_fig(fig, "fig1_architecture")


def make_fig2_traces_and_training(summary: dict) -> None:
    en = load_trace("enwiki")
    ja = load_trace("jawiki")
    hrs = np.arange(len(en)) / 24.0

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.7))

    # (a) Authentic Wikimedia traces
    ax = axes[0]
    ax.axvspan(0, 14, color="#E8F3FC", alpha=0.65, label="Train split (Days 1-14)")
    ax.axvspan(14, 30, color="#FFF3E0", alpha=0.55, label="Held-out test (Days 15-30)")
    ax.plot(hrs, en, color=C_CRN, lw=1.1, label="en.wikipedia.org (1.93x range)")
    ax.plot(hrs, ja, color=C_FS100, lw=0.95, alpha=0.85, label="ja.wikipedia.org (9.48x swing, S5)")
    ax.axvline(14.0, color="#333333", ls="--", lw=1.0)
    ax.set_xlabel("November 2024 Timeline (Days)")
    ax.set_ylabel("Normalized Arrival Rate Multiplier")
    ax.set_title("(a) Authentic Wikimedia Foundation Traffic Traces")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 2.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1)

    # (b) Fair equal-simulator-calls validation learning curves
    ax = axes[1]
    diags = summary["train_diags"]
    for mode, label, color, ls in [
        ("crn_resppo_20k", "CRN-ResPPO (20k sim, 10k pol)", C_CRN, "-"),
        ("std_resppo_20k", "Std-ResPPO (20k sim, equal)",   C_STD, "--"),
        ("std_resppo_10k", "Std-ResPPO (10k sim, 0.5x)",    C_MPC, ":"),
    ]:
        seeds = sorted(diags[mode].keys(), key=int)
        xs = np.array([pt[0] for pt in diags[mode][seeds[0]]["val_curve"]], dtype=np.float64) / 1000.0
        Y = np.array([[pt[1] for pt in diags[mode][s]["val_curve"]] for s in seeds], dtype=np.float64)
        mu = np.mean(Y, axis=0)
        sd = np.std(Y, axis=0, ddof=1)
        ax.plot(xs, mu, color=color, lw=1.8, ls=ls, label=label)
        ax.fill_between(xs, mu - sd, mu + sd, color=color, alpha=0.18)

    ax.axhline(0.0, color="#333333", ls="-.", lw=0.9, label="Smooth RLS-MPC baseline (0.0)")
    ax.set_xlabel("Cumulative Simulator Calls (x 1,000)")
    ax.set_ylabel("Validation Gain over Smooth MPC")
    ax.set_title("(b) Equal-Simulator-Budget Convergence (8 Seeds +/- 1 SD)")
    ax.set_xlim(0, 20.4)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    _save_fig(fig, "fig2_traces_and_training")


def make_fig3_closed_loop_dynamics(df: pd.DataFrame) -> None:
    """Plot closed-loop trajectories on S2 (Flash Crowd) and S3 (50% Edge Outage OOD)."""
    en, ja = load_trace("enwiki"), load_trace("jawiki")
    scenarios = make_evaluation_scenarios(en, ja)
    s2, s3 = scenarios[1], scenarios[2]
    npz = np.load(ROOT / "data" / "des_policies_8seed.npz")

    # Select median-performing seed for each RL family (no cherry-picking!)
    def _med_weights(mode_key: str, method_name: str) -> dict[str, np.ndarray]:
        sub = df[(df["method"] == method_name) & (df["scenario"] != "S4b_Lag2_Deploy")]
        per_s = sub.groupby("train_seed")["R_total"].mean()
        seed = int((per_s - float(per_s.median())).abs().idxmin())
        pref = f"{mode_key}__s{seed}__"
        return {k[len(pref):]: npz[k] for k in npz.files if k.startswith(pref)}

    w_crn = _med_weights("crn_resppo_20k", "CRN_ResPPO_20k")
    w_fs20 = _med_weights("fs_ppo_20k", "FS_PPO_20k")
    w_fs100 = _med_weights("fs_ppo_100k", "FS_PPO_100k")

    def _rollout_avg(sc: dict, spec: str) -> dict[str, np.ndarray]:
        T = len(sc["trace"])
        n_ep = 10
        sla, pwr, gate = np.zeros((n_ep, T)), np.zeros((n_ep, T)), np.zeros((n_ep, T))
        for ei in range(n_ep):
            if spec == "Smooth_MPC":
                ctrl = DelayAlignedRLSMPC(use_delay_align=True)
            elif spec == "CRN_ResPPO":
                p = GaussianMLPActorCritic(STATE_DIM + ACTION_DIM, ACTION_DIM, hidden=32); p.load_weights(w_crn)
                ctrl = InnovationGatedResidualController(p)
            elif spec == "FS_PPO_20k":
                p = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64); p.load_weights(w_fs20)
                ctrl = FrameStackedPPOController(p, stack_len=4)
            else:
                p = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64); p.load_weights(w_fs100)
                ctrl = FrameStackedPPOController(p, stack_len=4)
            ctrl.reset()
            plant = CloudEdgeDESPlant(seed=800000 + 1000 * ei + (50 if sc["name"] == "S2_FlashCrowd" else 100))
            tel = None
            for k in range(T):
                u = ctrl.act(tel)
                if spec == "CRN_ResPPO":
                    gate[ei, k] = ctrl.last_gate
                tel = plant.step(k, sc["load_fn"](k, float(sc["trace"][k])), u, sc["alpha_fn"](k), sc["edge_cap_fn"](k), sc["wan_fn"](k))
                sla[ei, k] = tel.sla_rate * 100.0
                pwr[ei, k] = tel.power_total
        return {
            "sla_m": sla.mean(0), "sla_s": sla.std(0),
            "pwr_m": pwr.mean(0), "pwr_s": pwr.std(0),
            "gate_m": gate.mean(0),
        }

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 5.7), sharex="col")
    ks = np.arange(80)
    styles = [
        ("Smooth_MPC",  "Smooth RLS-MPC",       C_MPC,   "--"),
        ("FS_PPO_20k",  "FS-PPO (20k equal)",   C_FS10,  ":"),
        ("FS_PPO_100k", "FS-PPO (100k, 5x)",    C_FS100, "-."),
        ("CRN_ResPPO",  "CRN-ResPPO (20k)",     C_CRN,   "-"),
    ]

    for col, (sc, title_top, shade_rng, shade_lbl) in enumerate([
        (s2, "(a) S2: Flash Crowd (1.85x Burst + Pareto alpha=1.75)", (25, 55), "Viral burst"),
        (s3, "(b) S3: Out-of-Distribution 75% Edge Outage", (20, 80), "75% edge loss"),
    ]):
        traces = {sp: _rollout_avg(sc, sp) for sp, *_ in styles}
        ax_top, ax_bot = axes[0, col], axes[1, col]
        ax_top.axvspan(shade_rng[0], shade_rng[1], color="#FDECEC", alpha=0.55)
        ax_bot.axvspan(shade_rng[0], shade_rng[1], color="#FDECEC", alpha=0.55)
        if col == 1:
            ax_top.axvline(45, color=C_RED, ls=":", lw=1.0)
            ax_bot.axvline(45, color=C_RED, ls=":", lw=1.0)
            ax_top.text(46, 54, "50 ms WAN", fontsize=7.3, color=C_RED)

        for sp, lbl, clr, ls in styles:
            tr = traces[sp]
            ax_top.plot(ks, tr["sla_m"], color=clr, ls=ls, lw=1.6, label=lbl)
            ax_bot.plot(ks, tr["pwr_m"], color=clr, ls=ls, lw=1.5, label=lbl)

        ax_top.axhline(90.0, color="#222222", ls="--", lw=0.9, alpha=0.8)
        ax_top.set_ylim(45, 102)
        ax_top.set_ylabel("SLA Compliance (%)" if col == 0 else "")
        ax_top.set_title(title_top)
        if col == 0:
            ax_top.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2)

        ax_bot.set_ylabel("Normalized Cluster Power" if col == 0 else "")
        ax_bot.set_xlabel("Control Epoch k (2.0 s/epoch)")
        ax_bot.set_ylim(0.8, 3.9)

        # Twin axis for Innovation-Aware Fault Gate beta_k
        ax_g = ax_bot.twinx()
        ax_g.spines["top"].set_visible(False)
        ax_g.plot(ks, traces["CRN_ResPPO"]["gate_m"], color=C_RED, lw=1.35, alpha=0.85, label="Innovation Gate $\\beta_k$ (right)")
        ax_g.set_ylim(0.0, 0.90)
        ax_g.set_ylabel("Innovation Gate $\\beta_k$" if col == 1 else "", color=C_RED)
        ax_g.tick_params(axis="y", colors=C_RED)
        if col == 0:
            ax_g.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)
        if col == 1:
            ax_g.annotate("1-step OOD\ngate drop", xy=(21, traces["CRN_ResPPO"]["gate_m"][21]),
                          xytext=(27, 0.44), arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.15),
                          fontsize=7.5, color=C_RED, fontweight="bold",
                          bbox=dict(facecolor="white", edgecolor=C_RED, alpha=0.92, boxstyle="round,pad=0.22", lw=0.7))

    fig.tight_layout(h_pad=1.1, w_pad=1.8)
    _save_fig(fig, "fig3_closed_loop_dynamics")


def make_fig4_benchmark_and_pareto(summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1))

    # (a) Per-scenario total return grouped bar chart
    ax = axes[0]
    sc_keys = ["S1_Diurnal", "S2_FlashCrowd", "S3_EdgeOutage_OOD", "S4_Realistic_Deploy", "S4b_Lag2_Deploy", "S5_JaWiki_External"]
    sc_lbls = ["S1\nDiurnal", "S2\nFlash", "S3\nOutage", "S4\nLag-1", "S4b\nLag-2", "S5\nja.wiki"]
    methods = [
        ("Threshold_HPA",  "HPA",              C_HPA),
        ("Smooth_MPC",     "Smooth MPC",       C_MPC),
        ("FS_PPO_20k",     "FS-PPO (20k)",     C_FS10),
        ("FS_PPO_100k",    "FS-PPO (100k)",    C_FS100),
        ("Std_ResPPO_20k", "Std-ResPPO (20k)", C_STD),
        ("CRN_ResPPO_20k", "CRN-ResPPO (20k)", C_CRN),
    ]
    x = np.arange(len(sc_keys))
    w = 0.13
    for i, (m, lbl, clr) in enumerate(methods):
        vals = [summary["per_scenario"][s][m]["R_total"] for s in sc_keys]
        errs = [summary["per_scenario"][s][m]["sd_ev"] for s in sc_keys]
        ax.bar(x + (i - 2.5) * w, vals, width=w, color=clr, label=lbl,
               edgecolor="#222222", linewidth=0.4, yerr=errs, capsize=1.5, error_kw={"lw": 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels(sc_lbls)
    ax.set_ylabel("Episode Total Return (Higher is Better)")
    ax.set_ylim(-770, 0)
    ax.set_title("(a) 8-Seed x 20-Eval Return Across Held-Out Scenarios")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, ncol=3, fontsize=7.0)

    # (b) Physical KPI Pareto Frontier: Power vs SLA Compliance (%) — zoomed into active 90%-94% region
    ax = axes[1]
    ov = summary["overall_S1_S5"]
    pts = [
        ("Threshold_HPA",  "HPA",              C_HPA,   "s", (-22, 16)),
        ("PID",            "PID",              C_PID,   "^", (8, -22)),
        ("Smooth_MPC",     "Smooth MPC",       C_MPC,   "D", (-60, 14)),
        ("4D_RLS_MPC",     "4D RLS-MPC",       "#2E8B57", "v", (-55, -24)),
        ("FS_PPO_20k",     "FS-PPO (20k)",     C_FS10,  "P", (-40, -24)),
        ("FS_PPO_100k",    "FS-PPO (100k)",    C_FS100, "o", (18, -22)),
        ("Std_ResPPO_20k", "Std-ResPPO (20k)", C_STD,   "p", (20, 10)),
        ("CRN_ResPPO_20k", "CRN-ResPPO (20k)", C_CRN,   "*", (-85, 12)),
    ]
    for m, lbl, clr, mk, offset in pts:
        pwr = ov[m]["power"]["mean"]
        sla = ov[m]["sla_pct"]["mean"]
        p95 = ov[m]["p95_ms"]["mean"]
        sz = 210 if m == "CRN_ResPPO_20k" else 75
        ax.scatter(pwr, sla, s=sz, color=clr, marker=mk, edgecolor="#111111", lw=0.75, zorder=4)
        ax.annotate(
            f"{lbl}\n(P95={p95:.0f} ms)", (pwr, sla), xytext=offset, textcoords="offset points",
            fontsize=7.2, fontweight="bold" if m == "CRN_ResPPO_20k" else "normal",
            color=C_CRN if m == "CRN_ResPPO_20k" else "#222222",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.65, shrinkA=0, shrinkB=4),
        )

    ax.axhline(90.0, color=C_RED, ls="--", lw=1.0, alpha=0.85)
    ax.text(2.58, 90.08, "90% SLA Target", fontsize=7.6, color=C_RED, ha="right", fontweight="bold")
    st_o = ov["Static"]
    ax.text(1.90, 90.28,
            f"Note: Static baseline off-scale\n(Power={st_o['power']['mean']:.2f}, SLA={st_o['sla_pct']['mean']:.1f}%, P95={st_o['p95_ms']['mean']:.0f} ms)",
            fontsize=7.0, color="#444444",
            bbox=dict(facecolor="#F7F7F7", edgecolor="#BBBBBB", boxstyle="round,pad=0.3"))
    ax.annotate("Pareto-optimal\n(lower power, higher SLA)", xy=(1.91, 93.65), xytext=(1.96, 93.30),
                arrowprops=dict(arrowstyle="->", color=C_CRN, lw=1.2), fontsize=7.5, color=C_CRN, fontweight="bold")
    ax.set_xlabel("Mean Normalized Cluster Power (Lower is Better)")
    ax.set_ylabel("Mean SLA Compliance (%) (Higher is Better)")
    ax.set_title("(b) Physical Efficiency Frontier (S1-S5 Active Region)")
    ax.set_xlim(1.88, 2.60)
    ax.set_ylim(89.7, 93.9)

    fig.tight_layout(w_pad=2.2)
    _save_fig(fig, "fig4_benchmark_and_pareto")


def make_fig5_ablation_and_crn(summary: dict, vv: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.85))

    # (a) Causal ablation
    ax = axes[0]
    sc_list = [("S3_EdgeOutage_OOD", "S3 Outage"), ("S4_Realistic_Deploy", "S4 Lag-1"), ("S4b_Lag2_Deploy", "S4b Lag-2"), ("OVERALL", "Overall S1-S5")]
    abls = [
        ("CRN_ResPPO_20k",   "Full CRN-ResPPO",     C_CRN),
        ("Abl_NoInnovGate",  "w/o Innovation Gate", C_RED),
        ("Abl_NoDelayAlign", "w/o Delay-Aligned RLS", C_FS10),
        ("Abl_NoSlewFilter", "w/o Hard Slew Filter", C_PID),
    ]
    x = np.arange(len(sc_list))
    w = 0.19
    for i, (m, lbl, clr) in enumerate(abls):
        vals = []
        for sk, _ in sc_list:
            if sk == "OVERALL":
                vals.append(summary["overall_S1_S5"][m]["R_total"]["mean"])
            else:
                vals.append(summary["per_scenario"][sk][m]["R_total"])
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=clr, label=lbl, edgecolor="#222222", lw=0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in sc_list])
    ax.set_ylabel("Episode Total Return (Higher is Better)")
    ax.set_title("(a) Causal Architecture Ablation (8 Train x 20 Eval Seeds)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # (b) 3-way CRN synchronization audit
    ax = axes[1]
    modes = ["IRN", "Scenario_CRN", "Substream_Sync_CRN"]
    lbls = ["Independent\nRandom Numbers\n(IRN)", "Scenario-Only\nCRN\n(Unsync DES)", "Substream-Sync\nCRN\n(Proposed)"]
    crn_m = vv["crn_3way_audit"]["modes"]
    vars_d = [crn_m[k]["var_diff"] for k in modes]
    vrfs = [crn_m[k]["vrf_empirical"] for k in modes]
    rhos = [crn_m[k]["corr_rho"] for k in modes]

    bars = ax.bar(np.arange(3), vars_d, width=0.52, color=[C_HPA, C_FS10, C_CRN], edgecolor="#222222", lw=0.6)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(lbls)
    ax.set_ylabel(r"Differential Return Variance $\mathrm{Var}(R_B - R_A)$ (log)")
    ax.set_title("(b) Controlled 3-Way CRN Synchronization Audit (N=100)")
    ax.set_ylim(min(vars_d) * 0.35, max(vars_d) * 3.5)
    for bar, v, vrf, rho in zip(bars, vars_d, vrfs, rhos):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.18,
                f"VRF = {vrf:.2f}x\nrho = {rho:+.3f}", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color="#111111")

    fig.tight_layout(w_pad=2.2)
    _save_fig(fig, "fig5_ablation_and_crn")


def make_fig6_scalability_and_sobol(vv: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.85))

    # (a) Isolated Single-Thread CPU Scalability
    ax = axes[0]
    grid = pd.DataFrame(vv["cpu_scalability"]["grid"])
    h_colors = {3: C_MPC, 5: C_CRN, 10: C_FS10, 15: C_FS100}
    h_markers = {3: "o", 5: "s", 10: "^", 15: "D"}
    for H in (3, 5, 10, 15):
        sub = grid[grid["H"] == H].sort_values("m")
        ax.plot(sub["m"], sub["median_ms"], marker=h_markers[H], color=h_colors[H], lw=1.6,
                label=f"Horizon H={H}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0.8, 4.9)
    ax.set_xlabel("Control Action Dimension m")
    ax.set_ylabel("Single-Thread CPU Latency (ms/step)")
    ax.set_title("(a) Single-Thread CPU Scalability (Full Control Loop)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, ncol=2)

    # (b) CRN-Controlled Sobol GSA
    ax = axes[1]
    idx = vv["sobol_gsa"]["indices"]
    # Sort by ST descending
    idx = sorted(idx, key=lambda r: r["ST"], reverse=True)
    name_map = {
        "beta0": r"$\beta_0$ (Res. Ceiling)",
        "kappa_sla": r"$\kappa_1$ (SLA Gate)",
        "kappa_innov": r"$\kappa_2$ (Innov. Gate)",
        "slew_limit": r"$\Delta u_{\max}$ (Slew)",
        "lambda_rls": r"$\lambda_{\mathrm{RLS}}$ (Forget)",
        "dist_alpha": r"$\alpha_d$ (Observer)",
    }
    labels = [name_map.get(r["param"], r["param"]) for r in idx]
    s1 = [r["S1"] for r in idx]
    s1_se = [r["S1_se"] for r in idx]
    st = [r["ST"] for r in idx]
    st_se = [r["ST_se"] for r in idx]
    y = np.arange(len(idx))
    h = 0.34
    ax.barh(y - h / 2, s1, height=h, xerr=s1_se, color=C_STD, edgecolor="#222222", lw=0.5,
            capsize=2.2, label=r"First-order $S_1$ ($\pm$ SE)")
    ax.barh(y + h / 2, st, height=h, xerr=st_se, color=C_CRN, edgecolor="#222222", lw=0.5,
            capsize=2.2, label=r"Total-effect $S_T$ ($\pm$ SE)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("CRN-Controlled Jansen Sobol Index (N = 2,048)")
    ax.set_title("(b) CRN-Controlled Sobol GSA (3-Seed Fixed Ensemble)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    _save_fig(fig, "fig6_scalability_and_sobol")


def main() -> None:
    print("Generating all 6 SIMPAT vector figures...")
    summary = json.loads((ROOT / "results" / "des_benchmark_summary.json").read_text(encoding="utf-8"))
    vv = json.loads((ROOT / "results" / "des_vv_audits.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / "data" / "des_benchmark_8seed.csv")

    make_fig1_architecture()
    make_fig2_traces_and_training(summary)
    make_fig3_closed_loop_dynamics(df)
    make_fig4_benchmark_and_pareto(summary)
    make_fig5_ablation_and_crn(summary, vv)
    make_fig6_scalability_and_sobol(vv)
    print("All 6 figures generated and synced to results/, manuscript/, and overleaf_simpat/.")


if __name__ == "__main__":
    main()
