"""Extract per-franchise, per-character, and S3 exploit action-shift statistics for the manuscript."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def main() -> None:
    char_df = pd.read_csv(DATA_DIR / "per_character_30seeds.csv")
    sc_df = pd.read_csv(DATA_DIR / "benchmark_raw_30seeds.csv")
    npz = np.load(DATA_DIR / "trajectories_mean_std.npz")

    # 1. Per-franchise summary (SF6 vs Tekken 8)
    fr_sum = (
        char_df.groupby(["franchise", "method"])[["win_mae", "win_rate", "tension", "exploit", "gr", "gb_rate"]]
        .mean()
        .round(4)
    )
    fr_sum.to_csv(RES_DIR / "summary_by_franchise.csv")
    print("=== PER-FRANCHISE SUMMARY ===")
    print(fr_sum.loc[(slice(None), ["B1_Static", "B3_PID", "B4_MPC", "B5_PurePPO", "Proposed_MPC_ResidualPPO"]), :].to_string())

    # 2. S3 Exploit Shock action share shift (Phase 1: k=0..19 Balanced, Phase 2: k=20..49 SF6 Cammy Light Spam, Phase 3: k=50..79 T8 King UCB)
    shift_rows = []
    for m in ["B1_Static", "B3_PID", "B4_MPC", "B5_PurePPO", "Proposed_MPC_ResidualPPO", "Ablation_WinRateOnly"]:
        l_s = npz[f"S3_Dual_ExploitShock__{m}__light_share__mean"]
        h_s = npz[f"S3_Dual_ExploitShock__{m}__heavy_share__mean"]
        j_s = npz[f"S3_Dual_ExploitShock__{m}__jump_share__mean"]
        exp = npz[f"S3_Dual_ExploitShock__{m}__exploit__mean"]
        wr = npz[f"S3_Dual_ExploitShock__{m}__win_rate__mean"]
        u_anti = npz[f"S3_Dual_ExploitShock__{m}__u_anti__mean"]

        for phase_name, sl in [
            ("P1_Normal(0-19)", slice(0, 20)),
            ("P2_CammyLightSpam(20-49)", slice(20, 50)),
            ("P3_KingAdaptiveUCB(50-79)", slice(50, 80)),
        ]:
            shift_rows.append(
                {
                    "method": m,
                    "phase": phase_name,
                    "win_rate": round(float(wr[sl].mean()), 3),
                    "exploit_dom": round(float(exp[sl].mean()), 3),
                    "light_share": round(float(l_s[sl].mean()), 3),
                    "heavy_share": round(float(h_s[sl].mean()), 3),
                    "jump_share": round(float(j_s[sl].mean()), 3),
                    "u_anti_mean": round(float(u_anti[sl].mean()), 3),
                }
            )
    sh_df = pd.DataFrame(shift_rows)
    sh_df.to_csv(RES_DIR / "s3_exploit_action_shift.csv", index=False)
    print("\n=== S3 EXPLOIT ACTION-SHARE SHIFT ===")
    print(sh_df[sh_df["phase"] != "P1_Normal(0-19)"].to_string(index=False))

    # 3. Scenario-by-scenario compact summary
    sc_sum = (
        sc_df.groupby(["scenario", "method"])[["win_mae", "control_jitter", "exploit_dominance", "tension", "game_refinement", "episode_return"]]
        .mean()
        .round(3)
    )
    print("\n=== SCENARIO SUMMARY (KEY METHODS) ===")
    print(sc_sum.loc[(slice(None), ["B1_Static", "B2_HeuristicDDA", "B3_PID", "B4_MPC", "B5_PurePPO", "Proposed_MPC_ResidualPPO"]), :].to_string())


if __name__ == "__main__":
    main()
