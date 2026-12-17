"""Train PPO policies and run the full 30-seed dual-franchise (SF6 + Tekken 8) benchmark."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from combat_balance.agents import (
    AggressiveRushBot,
    BalancedTacticalBot,
    DefensiveCounterBot,
    ExploitUCBBot,
    NoviceBot,
)
from combat_balance.controllers import (
    ACTION_DIM,
    BaseController,
    ControlGuidedResidualPPOController,
    GaussianMLPActorCritic,
    HeuristicDDAController,
    PIDController,
    PurePPOController,
    RLSMPCController,
    STATE_DIM,
    StaticController,
    TARGET_WIN_RATE,
    build_state_vector,
    compute_step_reward,
)
from combat_balance.scenarios import (
    ClosedLoopCombatPlant,
    make_all_scenarios,
)
from combat_balance.simulator import ARCHETYPES, Action


ARCH_LIST = list(ARCHETYPES.values())


def sample_random_training_segment(rng: np.random.Generator):
    kind = int(rng.integers(0, 5))
    if kind == 0:
        bot = NoviceBot(skill_level=float(rng.uniform(0.15, 0.35)))
    elif kind == 1:
        bot = BalancedTacticalBot(skill_level=float(rng.uniform(0.45, 0.85)))
    elif kind == 2:
        bot = AggressiveRushBot(skill_level=float(rng.uniform(0.65, 0.90)))
    elif kind == 3:
        bot = DefensiveCounterBot(skill_level=float(rng.uniform(0.75, 0.95)))
    else:
        pref = Action.LIGHT_PUNCH if rng.random() < 0.5 else None
        bot = ExploitUCBBot(preferred_exploit=pref, exploration_c=0.75)

    p_arch = ARCH_LIST[int(rng.integers(0, len(ARCH_LIST)))]
    o_arch = ARCH_LIST[int(rng.integers(0, len(ARCH_LIST)))]
    return bot, p_arch, o_arch


def train_ppo_policy(
    mode: str,
    num_updates: int = 45,
    episodes_per_update: int = 3,
    steps_per_ep: int = 36,
    matches_per_step: int = 8,
    seed: int = 2026,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    rng = np.random.default_rng(seed)
    policy = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32, seed=seed)
    gamma = 0.95
    lam = 0.92
    residual_scale = 0.35
    slew_limit = 0.25

    use_mpc = mode != "pure_ppo"
    use_slew = mode in ("proposed", "winrate_only")
    include_exploit = mode != "winrate_only"
    include_smooth = mode != "no_slew"

    history: list[dict] = []
    best_return = -1e9
    best_weights = policy.clone_weights()

    for upd in range(1, num_updates + 1):
        buf_S, buf_A, buf_logp, buf_R, buf_V, buf_D = [], [], [], [], [], []
        ep_returns = []
        ep_maes = []

        for _ in range(episodes_per_update):
            plant = ClosedLoopCombatPlant(matches_per_step=matches_per_step, seed=int(rng.integers(0, 10_000_000)))
            mpc = RLSMPCController(horizon=5, slew_limit=slew_limit)
            mpc.reset()

            prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
            err_ema = 0.0
            prev_err = 0.0
            exploit_ema = 0.45
            tel = None
            ep_ret = 0.0
            win_errs = []

            seg1 = sample_random_training_segment(rng)
            seg2 = sample_random_training_segment(rng)
            switch_k = int(rng.integers(12, steps_per_ep - 10))

            for k in range(steps_per_ep):
                bot, p_arch, o_arch = seg1 if k < switch_k else seg2

                if tel is not None:
                    err = tel.win_rate - TARGET_WIN_RATE
                    err_ema = 0.55 * err + 0.45 * err_ema
                    err_deriv = err - prev_err
                    prev_err = err
                    exploit_ema = 0.60 * tel.exploit_dominance + 0.40 * exploit_ema
                else:
                    err_deriv = 0.0

                state = build_state_vector(tel, prev_u, err_ema, err_deriv, exploit_ema)
                raw_act, logp, val = policy.sample_action(state, rng, deterministic=False)

                if use_mpc:
                    mpc.prev_u = prev_u.copy()
                    u_mpc = mpc.compute_mpc_action(tel)
                    u_cmd = u_mpc + residual_scale * raw_act
                    if tel is not None and tel.guard_break_rate > 0.35 and u_cmd[2] > 0.2:
                        shift = min(0.25, 0.45 * (tel.guard_break_rate - 0.35))
                        u_cmd[2] -= shift
                        u_cmd[0] += 0.6 * shift
                    if use_slew:
                        du = np.clip(u_cmd - prev_u, -slew_limit, slew_limit)
                        u_applied = np.clip(prev_u + du, -1.0, 1.0)
                    else:
                        u_applied = np.clip(u_cmd, -1.0, 1.0)
                else:
                    u_applied = np.clip(raw_act, -1.0, 1.0)

                next_tel = plant.step(k, bot, p_arch, o_arch, u_applied)
                rew = compute_step_reward(
                    next_tel,
                    u_applied,
                    prev_u,
                    include_exploit_terms=include_exploit,
                    include_smoothness=include_smooth,
                )

                buf_S.append(state)
                buf_A.append(raw_act)
                buf_logp.append(logp)
                buf_R.append(rew)
                buf_V.append(val)
                buf_D.append(1.0 if k == steps_per_ep - 1 else 0.0)

                prev_u = u_applied
                tel = next_tel
                ep_ret += rew
                win_errs.append(abs(next_tel.win_rate - TARGET_WIN_RATE))

            ep_returns.append(ep_ret)
            ep_maes.append(float(np.mean(win_errs)))

        S = np.asarray(buf_S, dtype=np.float64)
        A = np.asarray(buf_A, dtype=np.float64)
        old_logp = np.asarray(buf_logp, dtype=np.float64)
        R = np.asarray(buf_R, dtype=np.float64)
        V = np.asarray(buf_V, dtype=np.float64)
        D = np.asarray(buf_D, dtype=np.float64)

        adv = np.zeros_like(R)
        gae = 0.0
        for t in reversed(range(len(R))):
            next_val = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
            delta = R[t] + gamma * next_val * (1.0 - D[t]) - V[t]
            gae = delta + gamma * lam * (1.0 - D[t]) * gae
            adv[t] = gae
        returns = adv + V

        lr = 2.8e-3 * max(0.25, 1.0 - upd / (num_updates * 1.15))
        stats_upd = policy.ppo_update(S, A, old_logp, returns, adv, lr=lr, epochs=6)
        mean_ret = float(np.mean(ep_returns))
        mean_mae = float(np.mean(ep_maes))
        if mean_ret > best_return:
            best_return = mean_ret
            best_weights = policy.clone_weights()

        history.append(
            {
                "mode": mode,
                "update": upd,
                "mean_return": mean_ret,
                "mean_win_mae": mean_mae,
                "loss": stats_upd["loss"],
                "policy_std": stats_upd["std_mean"],
            }
        )

    return best_weights, history


def compute_settling_time(win_rates: np.ndarray, disturbance_steps: tuple[int, ...], band: float = 0.12) -> float:
    if not disturbance_steps:
        return 0.0
    times = []
    n = len(win_rates)
    for d in disturbance_steps:
        if d >= n - 3:
            continue
        settled = n - d
        for k in range(d, n - 2):
            if (
                abs(win_rates[k] - TARGET_WIN_RATE) <= band
                and abs(win_rates[k + 1] - TARGET_WIN_RATE) <= band
                and abs(win_rates[k + 2] - TARGET_WIN_RATE) <= band
            ):
                settled = k - d
                break
        times.append(float(settled))
    return float(np.mean(times)) if times else 0.0


def compute_max_overshoot(win_rates: np.ndarray, disturbance_steps: tuple[int, ...]) -> float:
    if not disturbance_steps:
        return float(np.max(np.abs(win_rates - TARGET_WIN_RATE)))
    peaks = []
    n = len(win_rates)
    for d in disturbance_steps:
        seg = win_rates[d : min(n, d + 12)]
        if len(seg) > 0:
            peaks.append(float(np.max(np.abs(seg - TARGET_WIN_RATE))))
    return float(np.mean(peaks)) if peaks else 0.0


def build_controller_from_weights(method_name: str, weights_map: dict[str, dict[str, np.ndarray]]) -> BaseController:
    if method_name == "B1_Static":
        return StaticController()
    if method_name == "B2_HeuristicDDA":
        return HeuristicDDAController()
    if method_name == "B3_PID":
        return PIDController()
    if method_name == "B4_MPC":
        return RLSMPCController(horizon=5, slew_limit=0.25)
    if method_name == "B5_PurePPO":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["pure_ppo"])
        return PurePPOController(pol, deterministic=True)
    if method_name == "Proposed_MPC_ResidualPPO":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["proposed"])
        return ControlGuidedResidualPPOController(
            pol, residual_scale=0.35, slew_limit=0.25, use_slew_barrier=True, deterministic=True
        )
    if method_name == "Ablation_NoSlewCBF":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["no_slew"])
        return ControlGuidedResidualPPOController(
            pol,
            residual_scale=0.35,
            slew_limit=0.25,
            use_slew_barrier=False,
            deterministic=True,
            custom_name="Ablation_NoSlewCBF",
        )
    if method_name == "Ablation_WinRateOnly":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["winrate_only"])
        return ControlGuidedResidualPPOController(
            pol,
            residual_scale=0.35,
            slew_limit=0.25,
            use_slew_barrier=True,
            deterministic=True,
            custom_name="Ablation_WinRateOnly",
        )
    raise ValueError(f"Unknown method: {method_name}")


METHODS = [
    "B1_Static",
    "B2_HeuristicDDA",
    "B3_PID",
    "B4_MPC",
    "B5_PurePPO",
    "Proposed_MPC_ResidualPPO",
    "Ablation_NoSlewCBF",
    "Ablation_WinRateOnly",
]


def eval_single_seed(args: tuple[int, dict[str, dict[str, np.ndarray]], int]) -> tuple[list[dict], list[dict], dict]:
    seed, weights_map, matches_per_step = args
    rows: list[dict] = []
    char_rows: list[dict] = []
    trajs: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for sc_idx, _ in enumerate(make_all_scenarios()):
        for m_name in METHODS:
            sc = make_all_scenarios()[sc_idx]
            ctrl = build_controller_from_weights(m_name, weights_map)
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

            # Per-character accumulator within this run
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
                    "method": m_name,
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
                        "method": m_name,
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
            trajs[(sc.name, m_name)] = {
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


def run_statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        ("win_mae", "lower"),
        ("win_rmse", "lower"),
        ("max_overshoot", "lower"),
        ("settling_time", "lower"),
        ("control_jitter", "lower"),
        ("tension", "higher"),
        ("exploit_dominance", "lower"),
        ("entropy", "higher"),
        ("episode_return", "higher"),
    ]
    per_seed = df.groupby(["seed", "method"], as_index=False)[[m for m, _ in metrics]].mean()
    prop_df = per_seed[per_seed["method"] == "Proposed_MPC_ResidualPPO"].sort_values("seed")

    stat_rows = []
    for other in METHODS:
        if other == "Proposed_MPC_ResidualPPO":
            continue
        oth_df = per_seed[per_seed["method"] == other].sort_values("seed")
        for metric, direction in metrics:
            x = prop_df[metric].to_numpy()
            y = oth_df[metric].to_numpy()
            diff = x - y
            if np.allclose(diff, 0.0):
                p_val, w_stat = 1.0, 0.0
            else:
                res = stats.wilcoxon(x, y, zero_method="wilcox")
                w_stat, p_val = float(res.statistic), float(res.pvalue)
            pooled_sd = float(np.sqrt(0.5 * (np.var(x, ddof=1) + np.var(y, ddof=1))) + 1e-12)
            cohen_d = float((np.mean(x) - np.mean(y)) / pooled_sd)
            improved = (np.mean(x) < np.mean(y)) if direction == "lower" else (np.mean(x) > np.mean(y))
            stat_rows.append(
                {
                    "comparison": f"Proposed vs {other}",
                    "metric": metric,
                    "direction": direction,
                    "proposed_mean": float(np.mean(x)),
                    "other_mean": float(np.mean(y)),
                    "delta": float(np.mean(x) - np.mean(y)),
                    "proposed_better": bool(improved),
                    "wilcoxon_stat": w_stat,
                    "p_value": p_val,
                    "cohen_d": cohen_d,
                }
            )

    sdf = pd.DataFrame(stat_rows)
    sdf["p_holm"] = 1.0
    for metric, _ in metrics:
        mask = sdf["metric"] == metric
        sub = sdf.loc[mask].sort_values("p_value")
        m_cnt = len(sub)
        adj = []
        running_max = 0.0
        for rank, (_, row) in enumerate(sub.iterrows()):
            val = min(1.0, row["p_value"] * (m_cnt - rank))
            running_max = max(running_max, val)
            adj.append(running_max)
        sdf.loc[sub.index, "p_holm"] = adj
    return sdf


def main() -> None:
    t0 = time.perf_counter()
    data_dir = ROOT / "data"
    res_dir = ROOT / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 1: Training 4 Neural PPO Policies on SF6+Tekken8 Roster (CPU 4 workers) ===")
    train_modes = ["pure_ppo", "proposed", "no_slew", "winrate_only"]
    weights_map: dict[str, dict[str, np.ndarray]] = {}
    all_train_hist: list[dict] = []

    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {
            mode: ex.submit(train_ppo_policy, mode, 45, 3, 36, 8, 2026 + i * 101)
            for i, mode in enumerate(train_modes)
        }
        for mode, fut in futs.items():
            w, hist = fut.result()
            weights_map[mode] = w
            all_train_hist.extend(hist)
            print(
                f"  Trained {mode:<14}: final_return={hist[-1]['mean_return']:+.2f}, "
                f"best_return={max(h['mean_return'] for h in hist):+.2f}, "
                f"final_mae={hist[-1]['mean_win_mae']:.3f}"
            )

    pd.DataFrame(all_train_hist).to_csv(data_dir / "training_curves.csv", index=False)
    flat_weights = {f"{m}__{k}": v for m, wd in weights_map.items() for k, v in wd.items()}
    np.savez(data_dir / "trained_policies.npz", **flat_weights)
    print(f"Phase 1 finished in {time.perf_counter() - t0:.1f}s")

    print("\n=== Phase 2: 30-Seed Dual-Franchise Benchmark (5 scenarios x 8 methods) ===")
    t1 = time.perf_counter()
    num_seeds = 30
    matches_per_step = 10
    all_rows: list[dict] = []
    all_char_rows: list[dict] = []
    traj_acc: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {}

    with ProcessPoolExecutor(max_workers=4) as ex:
        tasks = [(seed, weights_map, matches_per_step) for seed in range(num_seeds)]
        for seed_rows, seed_char_rows, seed_trajs in ex.map(eval_single_seed, tasks):
            all_rows.extend(seed_rows)
            all_char_rows.extend(seed_char_rows)
            for key, td in seed_trajs.items():
                if key not in traj_acc:
                    traj_acc[key] = {k: [] for k in td}
                for k, arr in td.items():
                    traj_acc[key][k].append(arr)

    df = pd.DataFrame(all_rows)
    df.to_csv(data_dir / "benchmark_raw_30seeds.csv", index=False)

    char_df = pd.DataFrame(all_char_rows)
    char_df.to_csv(data_dir / "per_character_30seeds.csv", index=False)

    traj_npz = {}
    for (sc_name, m_name), d in traj_acc.items():
        for k, arr_list in d.items():
            stacked = np.stack(arr_list, axis=0)
            traj_npz[f"{sc_name}__{m_name}__{k}__mean"] = stacked.mean(axis=0)
            traj_npz[f"{sc_name}__{m_name}__{k}__std"] = stacked.std(axis=0, ddof=1)
    np.savez(data_dir / "trajectories_mean_std.npz", **traj_npz)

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
    overall = df.groupby("method")[metric_cols].agg(["mean", "std"]).loc[METHODS]
    overall.to_csv(res_dir / "summary_overall.csv")

    by_scen = df.groupby(["scenario", "method"])[metric_cols].agg(["mean", "std"])
    by_scen.to_csv(res_dir / "summary_by_scenario.csv")

    by_char = char_df.groupby(["character", "method"])[["win_mae", "win_rate", "tension", "exploit", "gr", "gb_rate"]].agg(["mean", "std"])
    by_char.to_csv(res_dir / "summary_by_character.csv")

    stat_df = run_statistical_tests(df)
    stat_df.to_csv(res_dir / "statistical_tests.csv", index=False)

    summary_json = {
        "num_seeds": num_seeds,
        "num_scenarios": 5,
        "matches_per_step": matches_per_step,
        "total_simulated_matches": int(len(df) * 80 * matches_per_step),
        "elapsed_eval_sec": round(time.perf_counter() - t1, 1),
        "overall_means": {
            m: {c: round(float(overall.loc[m, (c, "mean")]), 4) for c in metric_cols}
            for m in METHODS
        },
        "overall_stds": {
            m: {c: round(float(overall.loc[m, (c, "std")]), 4) for c in metric_cols}
            for m in METHODS
        },
    }
    (res_dir / "benchmark_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    print(f"Phase 2 finished in {time.perf_counter() - t1:.1f}s (total matches: {summary_json['total_simulated_matches']:,})")
    print("\n=== OVERALL 30-SEED DUAL-FRANCHISE MEAN METRICS ===")
    print(
        f"{'Method':<25} | {'WinMAE':>6} | {'RMSE':>6} | {'OvrSh':>6} | {'Settl':>5} | "
        f"{'Jitt':>6} | {'Tens':>6} | {'Expl':>6} | {'GR':>5} | {'ms':>5} | {'Return':>7}"
    )
    print("-" * 116)
    for m in METHODS:
        d = summary_json["overall_means"][m]
        print(
            f"{m:<25} | {d['win_mae']:6.3f} | {d['win_rmse']:6.3f} | {d['max_overshoot']:6.3f} | "
            f"{d['settling_time']:5.2f} | {d['control_jitter']:6.3f} | {d['tension']:6.3f} | "
            f"{d['exploit_dominance']:6.3f} | {d['game_refinement']:5.3f} | {d['ctrl_latency_ms']:5.2f} | {d['episode_return']:7.2f}"
        )


if __name__ == "__main__":
    main()
