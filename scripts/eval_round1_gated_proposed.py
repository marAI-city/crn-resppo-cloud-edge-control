"""Evaluate Round-1 Error-Gated Proposed controller on the exact 30 paired seeds and merge results."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from combat_balance.controllers import (
    ACTION_DIM,
    ControlGuidedResidualPPOController,
    GaussianMLPActorCritic,
    STATE_DIM,
    TARGET_WIN_RATE,
    compute_step_reward,
)
from combat_balance.scenarios import ClosedLoopCombatPlant, make_all_scenarios
from combat_balance.simulator import ARCHETYPES
from run_benchmark import compute_max_overshoot, compute_settling_time, run_statistical_tests


def eval_gated_seed(args: tuple[int, dict[str, np.ndarray], int]) -> tuple[list[dict], list[dict], dict]:
    seed, weights, matches_per_step = args
    rows, char_rows = [], []
    trajs = {}

    for sc_idx, _ in enumerate(make_all_scenarios()):
        sc = make_all_scenarios()[sc_idx]
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights)
        ctrl = ControlGuidedResidualPPOController(
            pol,
            residual_scale=0.28,
            slew_limit=0.25,
            use_slew_barrier=True,
            error_gate_kappa=22.0,
            deterministic=True,
        )
        ctrl.reset()
        plant = ClosedLoopCombatPlant(matches_per_step=matches_per_step, seed=10_000 * seed + 100 * sc_idx)
        rng_ctrl = np.random.default_rng(50_000 * seed + sc_idx)

        T = sc.total_steps
        win_rates = np.zeros(T)
        tensions = np.zeros(T)
        entropies = np.zeros(T)
        exploits = np.zeros(T)
        grs = np.zeros(T)
        gbs = np.zeros(T)
        u_hist = np.zeros((T, ACTION_DIM))
        rewards = np.zeros(T)
        shares_hist = np.zeros((T, 3))
        ctrl_times_ms = np.zeros(T)
        per_char: dict[str, dict[str, list[float]]] = {}

        tel = None
        prev_u = np.zeros(ACTION_DIM)
        for k in range(T):
            bot, p_arch, o_arch = sc.get_step_config(k)
            t_c0 = time.perf_counter()
            u = ctrl.act(tel, rng_ctrl)
            ctrl_times_ms[k] = (time.perf_counter() - t_c0) * 1000.0
            tel = plant.step(k, bot, p_arch, o_arch, u)

            win_rates[k] = tel.win_rate
            tensions[k] = tel.tension
            entropies[k] = tel.entropy
            exploits[k] = tel.exploit_dominance
            grs[k] = tel.game_refinement
            gbs[k] = tel.guard_break_rate
            u_hist[k] = u
            shares_hist[k] = tel.action_shares
            rewards[k] = compute_step_reward(tel, u, prev_u, True, True)
            prev_u = u.copy()

            c_acc = per_char.setdefault(
                tel.player_arch,
                {"win_err": [], "win_rate": [], "tension": [], "exploit": [], "gr": [], "gb": []},
            )
            c_acc["win_err"].append(abs(tel.win_rate - TARGET_WIN_RATE))
            c_acc["win_rate"].append(tel.win_rate)
            c_acc["tension"].append(tel.tension)
            c_acc["exploit"].append(tel.exploit_dominance)
            c_acc["gr"].append(tel.game_refinement)
            c_acc["gb"].append(tel.guard_break_rate)

        du_norms = np.linalg.norm(np.diff(u_hist, axis=0), axis=1)
        win_err = np.abs(win_rates - TARGET_WIN_RATE)
        rows.append(
            {
                "seed": seed,
                "scenario": sc.name,
                "method": "Proposed_MPC_ResidualPPO",
                "win_mae": float(np.mean(win_err)),
                "win_rmse": float(np.sqrt(np.mean((win_rates - TARGET_WIN_RATE) ** 2))),
                "max_overshoot": compute_max_overshoot(win_rates, sc.disturbance_steps),
                "settling_time": compute_settling_time(win_rates, sc.disturbance_steps),
                "control_jitter": float(np.mean(du_norms)),
                "tension": float(np.mean(tensions)),
                "entropy": float(np.mean(entropies)),
                "exploit_dominance": float(np.mean(exploits)),
                "game_refinement": float(np.mean(grs)),
                "guard_break_rate": float(np.mean(gbs)),
                "ctrl_latency_ms": float(np.mean(ctrl_times_ms)),
                "episode_return": float(np.sum(rewards)),
            }
        )
        for cname, d in per_char.items():
            char_rows.append(
                {
                    "seed": seed,
                    "scenario": sc.name,
                    "method": "Proposed_MPC_ResidualPPO",
                    "character": cname,
                    "franchise": ARCHETYPES[cname].franchise,
                    "win_mae": float(np.mean(d["win_err"])),
                    "win_rate": float(np.mean(d["win_rate"])),
                    "tension": float(np.mean(d["tension"])),
                    "exploit": float(np.mean(d["exploit"])),
                    "gr": float(np.mean(d["gr"])),
                    "gb_rate": float(np.mean(d["gb"])),
                }
            )
        trajs[(sc.name, "Proposed_MPC_ResidualPPO")] = {
            "win_rate": win_rates,
            "tension": tensions,
            "exploit": exploits,
            "u_norm": np.linalg.norm(u_hist, axis=1),
            "u_anti": u_hist[:, 3],
            "light_share": shares_hist[:, 0],
            "heavy_share": shares_hist[:, 1],
            "jump_share": shares_hist[:, 2],
        }
    return rows, char_rows, trajs


def main() -> None:
    t0 = time.perf_counter()
    data_dir = ROOT / "data"
    res_dir = ROOT / "results"

    npz_w = np.load(data_dir / "trained_policies.npz")
    weights = {k.split("__", 1)[1]: npz_w[k] for k in npz_w.files if k.startswith("proposed__")}

    # Load existing 30-seed results and preserve v2.0 ungated Proposed as Ablation_StaticBeta
    old_df = pd.read_csv(data_dir / "benchmark_raw_30seeds.csv")
    old_char_df = pd.read_csv(data_dir / "per_character_30seeds.csv")
    old_df = old_df[old_df["method"] != "Ablation_StaticBeta"].copy()
    old_char_df = old_char_df[old_char_df["method"] != "Ablation_StaticBeta"].copy()
    old_df.loc[old_df["method"] == "Proposed_MPC_ResidualPPO", "method"] = "Ablation_StaticBeta"
    old_char_df.loc[old_char_df["method"] == "Proposed_MPC_ResidualPPO", "method"] = "Ablation_StaticBeta"

    new_rows, new_char_rows = [], []
    traj_acc: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r, cr, td in ex.map(eval_gated_seed, [(s, weights, 10) for s in range(30)]):
            new_rows.extend(r)
            new_char_rows.extend(cr)
            for key, d in td.items():
                if key not in traj_acc:
                    traj_acc[key] = {k: [] for k in d}
                for k, arr in d.items():
                    traj_acc[key][k].append(arr)

    df = pd.concat([old_df, pd.DataFrame(new_rows)], ignore_index=True)
    char_df = pd.concat([old_char_df, pd.DataFrame(new_char_rows)], ignore_index=True)
    df.to_csv(data_dir / "benchmark_raw_30seeds.csv", index=False)
    char_df.to_csv(data_dir / "per_character_30seeds.csv", index=False)

    # Update trajectories npz
    old_npz = dict(np.load(data_dir / "trajectories_mean_std.npz"))
    for (sc_name, m_name), d in traj_acc.items():
        for k, arr_list in d.items():
            stacked = np.stack(arr_list, axis=0)
            old_npz[f"{sc_name}__{m_name}__{k}__mean"] = stacked.mean(axis=0)
            old_npz[f"{sc_name}__{m_name}__{k}__std"] = stacked.std(axis=0, ddof=1)
    np.savez(data_dir / "trajectories_mean_std.npz", **old_npz)

    methods_order = [
        "B1_Static",
        "B2_HeuristicDDA",
        "B3_PID",
        "B4_MPC",
        "B5_PurePPO",
        "Proposed_MPC_ResidualPPO",
        "Ablation_StaticBeta",
        "Ablation_NoSlewCBF",
        "Ablation_WinRateOnly",
    ]
    metric_cols = [
        "win_mae",
        "win_rmse",
        "max_overshoot",
        "settling_time",
        "control_jitter",
        "tension",
        "exploit_dominance",
        "entropy",
        "game_refinement",
        "ctrl_latency_ms",
        "episode_return",
    ]
    overall = df.groupby("method")[metric_cols].agg(["mean", "std"]).loc[methods_order]
    overall.to_csv(res_dir / "summary_overall.csv")
    df.groupby(["scenario", "method"])[metric_cols].agg(["mean", "std"]).to_csv(res_dir / "summary_by_scenario.csv")
    char_df.groupby(["character", "method"])[["win_mae", "win_rate", "tension", "exploit", "gr", "gb_rate"]].agg(["mean", "std"]).to_csv(
        res_dir / "summary_by_character.csv"
    )

    # Statistical tests including Ablation_StaticBeta
    import run_benchmark
    run_benchmark.METHODS = methods_order
    stat_df = run_statistical_tests(df)
    stat_df.to_csv(res_dir / "statistical_tests.csv", index=False)

    summary_json = {
        "num_seeds": 30,
        "num_scenarios": 5,
        "matches_per_step": 10,
        "total_simulated_matches": int(len(df) * 80 * 10),
        "elapsed_eval_sec": round(time.perf_counter() - t0, 1),
        "overall_means": {
            m: {c: round(float(overall.loc[m, (c, "mean")]), 4) for c in metric_cols}
            for m in methods_order
        },
        "overall_stds": {
            m: {c: round(float(overall.loc[m, (c, "std")]), 4) for c in metric_cols}
            for m in methods_order
        },
    }
    (res_dir / "benchmark_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    print(f"Round-1 Error-Gated Proposed evaluated in {time.perf_counter() - t0:.1f}s (total benchmark matches: {summary_json['total_simulated_matches']:,})")
    print(f"{'Method':<25} | {'WinMAE':>6} | {'RMSE':>6} | {'OvrSh':>6} | {'Settl':>5} | {'Jitt':>6} | {'Tens':>6} | {'Expl':>6} | {'GR':>5} | {'Return':>7}")
    print("-" * 108)
    for m in methods_order:
        d = summary_json["overall_means"][m]
        print(
            f"{m:<25} | {d['win_mae']:6.3f} | {d['win_rmse']:6.3f} | {d['max_overshoot']:6.3f} | "
            f"{d['settling_time']:5.2f} | {d['control_jitter']:6.3f} | {d['tension']:6.3f} | "
            f"{d['exploit_dominance']:6.3f} | {d['game_refinement']:5.3f} | {d['episode_return']:7.2f}"
        )


if __name__ == "__main__":
    main()
