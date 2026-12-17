"""Run all Major-Revision experiments required by the 3-reviewer SCIE evaluation (12-worker parallel):
1. B5_PurePPO_Long: 50,112 control steps (10.3x budget, 116 updates x 12 parallel episodes x 36 steps).
2. B4_MPC_Smooth: sweep r_du to match Proposed's Jitter (~0.156), then 30 paired seeds.
3. Ablation_NoGuardBreakRule: 30 paired seeds isolating learned Residual PPO vs guard-break rule.
4. Pure-Tactical Believability Study (damage_scale locked to 1.00x via u[1] = -0.125):
   - B4_MPC_TacticalOnly (30 paired seeds)
   - Proposed_TacticalOnly (30 paired seeds)
5. Trajectory saturation & peak-jump diagnostics for Ablation_NoSlewFilter vs Proposed vs B4_MPC (10 paired seeds).
6. Unified 30-seed summary table (Mean +/- Seed-SD for ALL metrics) + paired Cohen's d_z + binomial noise floor.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from combat_balance.controllers import (
    ACTION_DIM,
    BaseController,
    ControlGuidedResidualPPOController,
    GaussianMLPActorCritic,
    PurePPOController,
    RLSMPCController,
    STATE_DIM,
    TARGET_WIN_RATE,
    build_state_vector,
    compute_step_reward,
)
from combat_balance.scenarios import ClosedLoopCombatPlant, make_all_scenarios
from combat_balance.simulator import ARCHETYPES
from run_benchmark import (
    compute_max_overshoot,
    compute_settling_time,
    sample_random_training_segment,
)

TACTICAL_U1_LOCK = -0.125  # 1.05 + 0.40 * (-0.125) == 1.000x exact damage scale


class TacticalOnlyWrapper(BaseController):
    """Wraps any controller and locks u[1] = -0.125 so damage_scale == 1.00x (zero rubber-banding)."""

    def __init__(self, inner: BaseController, custom_name: str) -> None:
        self.inner = inner
        self.name = custom_name
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.inner.reset()
        self.inner.prev_u[1] = TACTICAL_U1_LOCK
        self.prev_u[1] = TACTICAL_U1_LOCK

    def act(self, tel, rng=None) -> np.ndarray:
        u = self.inner.act(tel, rng)
        u[1] = TACTICAL_U1_LOCK
        self.inner.prev_u[1] = TACTICAL_U1_LOCK
        self.prev_u = u.copy()
        return u


def _rollout_pure_ppo_episode(args: tuple[dict[str, np.ndarray], int, int, int]) -> dict:
    weights, ep_seed, steps_per_ep, matches_per_step = args
    rng = np.random.default_rng(ep_seed)
    policy = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
    policy.load_weights(weights)
    plant = ClosedLoopCombatPlant(matches_per_step=matches_per_step, seed=int(rng.integers(0, 10_000_000)))

    prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
    err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
    tel = None
    seg1 = sample_random_training_segment(rng)
    seg2 = sample_random_training_segment(rng)
    switch_k = int(rng.integers(12, steps_per_ep - 10))

    S, A, LP, R, V, D = [], [], [], [], [], []
    win_errs = []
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
        u_applied = np.clip(raw_act, -1.0, 1.0)
        next_tel = plant.step(k, bot, p_arch, o_arch, u_applied)
        rew = compute_step_reward(next_tel, u_applied, prev_u, True, True)
        S.append(state)
        A.append(raw_act)
        LP.append(logp)
        R.append(rew)
        V.append(val)
        D.append(1.0 if k == steps_per_ep - 1 else 0.0)
        prev_u = u_applied
        tel = next_tel
        win_errs.append(abs(next_tel.win_rate - TARGET_WIN_RATE))

    return {
        "S": S,
        "A": A,
        "LP": LP,
        "R": R,
        "V": V,
        "D": D,
        "ep_ret": float(np.sum(R)),
        "ep_mae": float(np.mean(win_errs)),
    }


def train_pure_ppo_long_parallel(
    num_updates: int = 116,
    episodes_per_update: int = 12,
    steps_per_ep: int = 36,
    matches_per_step: int = 8,
    seed: int = 2026,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Train Pure PPO for 116 * 12 * 36 = 50,112 control steps (10.3x original budget) in parallel."""
    rng = np.random.default_rng(seed)
    policy = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32, seed=seed)
    gamma, lam = 0.95, 0.92
    history: list[dict] = []
    best_ret = -1e9
    best_weights = policy.clone_weights()

    with ProcessPoolExecutor(max_workers=12) as ex:
        for upd in range(1, num_updates + 1):
            w_cur = policy.clone_weights()
            ep_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(episodes_per_update)]
            results = list(ex.map(_rollout_pure_ppo_episode, [(w_cur, s, steps_per_ep, matches_per_step) for s in ep_seeds]))

            buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D = [], [], [], [], [], []
            ep_rets, ep_maes = [], []
            for res in results:
                buf_S.extend(res["S"])
                buf_A.extend(res["A"])
                buf_LP.extend(res["LP"])
                buf_R.extend(res["R"])
                buf_V.extend(res["V"])
                buf_D.extend(res["D"])
                ep_rets.append(res["ep_ret"])
                ep_maes.append(res["ep_mae"])

            S = np.asarray(buf_S, dtype=np.float64)
            A = np.asarray(buf_A, dtype=np.float64)
            old_lp = np.asarray(buf_LP, dtype=np.float64)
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

            lr = 2.5e-3 * max(0.20, 1.0 - upd / (num_updates * 1.15))
            st = policy.ppo_update(S, A, old_lp, returns, adv, lr=lr, epochs=6)
            mret = float(np.mean(ep_rets))
            mmae = float(np.mean(ep_maes))
            if mret > best_ret:
                best_ret = mret
                best_weights = policy.clone_weights()
            history.append(
                {
                    "mode": "pure_ppo_long",
                    "update": upd,
                    "steps": upd * episodes_per_update * steps_per_ep,
                    "mean_return": mret,
                    "mean_win_mae": mmae,
                    "loss": st["loss"],
                    "policy_std": st["std_mean"],
                }
            )
    return best_weights, history


def _make_controller(spec: str, weights_map: dict[str, dict[str, np.ndarray]], r_du_smooth: float = 2.6) -> BaseController:
    if spec == "Ablation_NoGuardBreakRule":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["proposed"])
        return ControlGuidedResidualPPOController(
            pol,
            residual_scale=0.28,
            slew_limit=0.25,
            use_slew_barrier=True,
            use_guard_break_rule=False,
            error_gate_kappa=22.0,
            deterministic=True,
            custom_name="Ablation_NoGuardBreakRule",
        )
    if spec == "B4_MPC_Smooth":
        ctrl = RLSMPCController(horizon=5, slew_limit=0.25, r_du=r_du_smooth)
        ctrl.name = "B4_MPC_Smooth"
        return ctrl
    if spec == "B5_PurePPO_Long":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["pure_ppo_long"])
        ctrl = PurePPOController(pol, deterministic=True)
        ctrl.name = "B5_PurePPO_Long"
        return ctrl
    if spec == "B4_MPC_TacticalOnly":
        return TacticalOnlyWrapper(RLSMPCController(horizon=5, slew_limit=0.25), "B4_MPC_TacticalOnly")
    if spec == "Proposed_TacticalOnly":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["proposed"])
        inner = ControlGuidedResidualPPOController(
            pol,
            residual_scale=0.28,
            slew_limit=0.25,
            use_slew_barrier=True,
            use_guard_break_rule=True,
            error_gate_kappa=22.0,
            deterministic=True,
        )
        return TacticalOnlyWrapper(inner, "Proposed_TacticalOnly")
    if spec == "Diag_Proposed":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["proposed"])
        return ControlGuidedResidualPPOController(
            pol, residual_scale=0.28, slew_limit=0.25, use_slew_barrier=True, error_gate_kappa=22.0, deterministic=True
        )
    if spec == "Diag_NoSlew":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["no_slew"])
        return ControlGuidedResidualPPOController(
            pol, residual_scale=0.35, slew_limit=0.25, use_slew_barrier=False, error_gate_kappa=0.0, deterministic=True
        )
    if spec == "Diag_MPC":
        return RLSMPCController(horizon=5, slew_limit=0.25)
    raise ValueError(spec)


def eval_seed_methods(args: tuple[int, list[str], dict[str, dict[str, np.ndarray]], float]) -> tuple[list[dict], list[dict]]:
    seed, method_specs, weights_map, r_du_smooth = args
    rows, char_rows = [], []

    for sc_idx, _ in enumerate(make_all_scenarios()):
        for spec in method_specs:
            sc = make_all_scenarios()[sc_idx]
            ctrl = _make_controller(spec, weights_map, r_du_smooth=r_du_smooth)
            ctrl.reset()
            plant = ClosedLoopCombatPlant(matches_per_step=10, seed=10_000 * seed + 100 * sc_idx)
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
            ctrl_times_ms = np.zeros(T)
            per_char: dict[str, dict[str, list[float]]] = {}

            tel = None
            prev_u = ctrl.prev_u.copy()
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
            sat_rate = float(np.mean(np.abs(u_hist) >= 0.99))
            peak_du = float(np.max(du_norms))
            mean_unorm = float(np.mean(np.linalg.norm(u_hist, axis=1)))

            rows.append(
                {
                    "seed": seed,
                    "scenario": sc.name,
                    "method": spec,
                    "win_mae": float(np.mean(win_err)),
                    "win_rmse": float(np.sqrt(np.mean((win_rates - TARGET_WIN_RATE) ** 2))),
                    "max_overshoot": compute_max_overshoot(win_rates, sc.disturbance_steps),
                    "settling_time": compute_settling_time(win_rates, sc.disturbance_steps),
                    "control_jitter": float(np.mean(du_norms)),
                    "peak_du": peak_du,
                    "sat_rate": sat_rate,
                    "mean_unorm": mean_unorm,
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
                        "method": spec,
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
    return rows, char_rows


def _eval_rdu_candidate(r_du: float) -> tuple[float, float, float, float]:
    jitters, rets, maes = [], [], []
    for seed in range(6):
        for sc_idx, sc in enumerate(make_all_scenarios()):
            ctrl = RLSMPCController(horizon=5, slew_limit=0.25, r_du=r_du)
            ctrl.reset()
            plant = ClosedLoopCombatPlant(matches_per_step=10, seed=10_000 * seed + 100 * sc_idx)
            tel = None
            prev_u = np.zeros(ACTION_DIM)
            u_hist = np.zeros((sc.total_steps, ACTION_DIM))
            rews, errs = [], []
            for k in range(sc.total_steps):
                bot, pa, oa = sc.get_step_config(k)
                u = ctrl.act(tel)
                tel = plant.step(k, bot, pa, oa, u)
                u_hist[k] = u
                errs.append(abs(tel.win_rate - TARGET_WIN_RATE))
                rews.append(compute_step_reward(tel, u, prev_u, True, True))
                prev_u = u.copy()
            jitters.append(float(np.mean(np.linalg.norm(np.diff(u_hist, axis=0), axis=1))))
            rets.append(float(np.sum(rews)))
            maes.append(float(np.mean(errs)))
    return r_du, float(np.mean(jitters)), float(np.mean(maes)), float(np.mean(rets))


def sweep_mpc_rdu() -> float:
    candidates = [2.0, 2.4, 2.8, 3.2, 3.8]
    target_jitter = 0.156
    print("=== Sweeping B4_MPC r_du in parallel to match Proposed Jitter (0.156) ===", flush=True)
    with ProcessPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(_eval_rdu_candidate, candidates))
    best_rdu, best_diff = 2.6, 1e9
    for r_du, mj, mmae, mret in results:
        print(f"  r_du={r_du:.1f} -> Jitter={mj:.4f}, WinMAE={mmae:.4f}, Return={mret:+.2f}", flush=True)
        if abs(mj - target_jitter) < best_diff:
            best_diff = abs(mj - target_jitter)
            best_rdu = r_du
    print(f"Selected r_du_smooth = {best_rdu:.1f}", flush=True)
    return best_rdu


def compute_paired_stats_dz(df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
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
    for other in methods:
        if other == "Proposed_MPC_ResidualPPO":
            continue
        oth_df = per_seed[per_seed["method"] == other].sort_values("seed")
        if len(oth_df) != len(prop_df):
            continue
        for metric, direction in metrics:
            x = prop_df[metric].to_numpy()
            y = oth_df[metric].to_numpy()
            diff = x - y
            if np.allclose(diff, 0.0):
                p_val, w_stat, dz = 1.0, 0.0, 0.0
            else:
                res = stats.wilcoxon(x, y, zero_method="wilcox")
                w_stat, p_val = float(res.statistic), float(res.pvalue)
                sd_diff = float(np.std(diff, ddof=1)) + 1e-12
                dz = float(np.mean(diff) / sd_diff)
            improved = (np.mean(x) < np.mean(y)) if direction == "lower" else (np.mean(x) > np.mean(y))
            stat_rows.append(
                {
                    "comparison": f"Proposed vs {other}",
                    "metric": metric,
                    "direction": direction,
                    "proposed_mean": float(np.mean(x)),
                    "other_mean": float(np.mean(y)),
                    "delta": float(np.mean(diff)),
                    "proposed_better": bool(improved),
                    "wilcoxon_stat": w_stat,
                    "p_value": p_val,
                    "cohen_dz": dz,
                }
            )

    sdf = pd.DataFrame(stat_rows)
    sdf["p_holm"] = 1.0
    for metric, _ in metrics:
        mask = sdf["metric"] == metric
        sub = sdf.loc[mask].sort_values("p_value")
        m_cnt = len(sub)
        adj, running_max = [], 0.0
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

    npz_w = np.load(data_dir / "trained_policies.npz")
    weights_map: dict[str, dict[str, np.ndarray]] = {}
    for k in npz_w.files:
        m, p = k.split("__", 1)
        weights_map.setdefault(m, {})[p] = npz_w[k]

    # 1. Train B5_PurePPO_Long in parallel (50,112 control steps = 10.3x budget)
    print("=== Step 1: Training B5_PurePPO_Long (50,112 steps = 10.3x budget, 12 workers) ===", flush=True)
    t1 = time.perf_counter()
    w_long, hist_long = train_pure_ppo_long_parallel(
        num_updates=116,
        episodes_per_update=12,
        steps_per_ep=36,
        matches_per_step=8,
        seed=2026,
    )
    weights_map["pure_ppo_long"] = w_long
    pd.DataFrame(hist_long).to_csv(data_dir / "training_pure_ppo_long.csv", index=False)
    print(
        f"  B5_PurePPO_Long trained in {time.perf_counter() - t1:.1f}s: "
        f"final_ret={hist_long[-1]['mean_return']:+.2f}, best_ret={max(h['mean_return'] for h in hist_long):+.2f}, "
        f"final_mae={hist_long[-1]['mean_win_mae']:.3f}",
        flush=True,
    )

    flat_weights = {f"{m}__{k}": v for m, wd in weights_map.items() for k, v in wd.items()}
    np.savez(data_dir / "trained_policies.npz", **flat_weights)

    # 2. Sweep B4_MPC r_du to match Proposed Jitter
    r_du_smooth = sweep_mpc_rdu()

    # 3. Evaluate 5 new benchmark methods across 30 paired seeds (12 workers)
    new_specs = [
        "Ablation_NoGuardBreakRule",
        "B4_MPC_Smooth",
        "B5_PurePPO_Long",
        "B4_MPC_TacticalOnly",
        "Proposed_TacticalOnly",
    ]
    print(f"\n=== Step 3: Evaluating {len(new_specs)} methods across 30 paired seeds (12 workers) ===", flush=True)
    t2 = time.perf_counter()
    all_rows, all_char_rows = [], []
    with ProcessPoolExecutor(max_workers=12) as ex:
        tasks = [(s, new_specs, weights_map, r_du_smooth) for s in range(30)]
        for r, cr in ex.map(eval_seed_methods, tasks):
            all_rows.extend(r)
            all_char_rows.extend(cr)

    # 4. Saturation & peak-jump diagnostics on 10 paired seeds
    diag_specs = ["Diag_Proposed", "Diag_NoSlew", "Diag_MPC"]
    diag_rows = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for r, _ in ex.map(eval_seed_methods, [(s, diag_specs, weights_map, r_du_smooth) for s in range(10)]):
            diag_rows.extend(r)

    sup_df = pd.DataFrame(all_rows)
    sup_char_df = pd.DataFrame(all_char_rows)
    diag_df = pd.DataFrame(diag_rows)
    sup_df.to_csv(data_dir / "supplementary_30seeds.csv", index=False)
    sup_char_df.to_csv(data_dir / "supplementary_char_30seeds.csv", index=False)
    diag_df.to_csv(data_dir / "diagnostics_saturation_10seeds.csv", index=False)
    print(f"Step 3+4 finished in {time.perf_counter() - t2:.1f}s", flush=True)

    print("\n=== SATURATION & PEAK-JUMP DIAGNOSTICS (10-seed x 5-scenario means) ===", flush=True)
    print(
        diag_df.groupby("method")[["control_jitter", "peak_du", "sat_rate", "mean_unorm", "win_mae", "episode_return"]]
        .mean()
        .round(4)
        .to_string(),
        flush=True,
    )

    # Merge into master 30-seed dataframe
    base_df = pd.read_csv(data_dir / "benchmark_raw_30seeds.csv")
    base_char_df = pd.read_csv(data_dir / "per_character_30seeds.csv")

    base_df = base_df[~base_df["method"].isin(new_specs)].copy()
    base_char_df = base_char_df[~base_char_df["method"].isin(new_specs)].copy()

    keep_cols = list(base_df.columns)
    full_df = pd.concat([base_df, sup_df[keep_cols]], ignore_index=True)
    full_char_df = pd.concat([base_char_df, sup_char_df], ignore_index=True)
    full_df.to_csv(data_dir / "benchmark_raw_30seeds_v3.csv", index=False)
    full_char_df.to_csv(data_dir / "per_character_30seeds_v3.csv", index=False)

    methods_order = [
        "B1_Static",
        "B2_HeuristicDDA",
        "B3_PID",
        "B4_MPC",
        "B4_MPC_Smooth",
        "B5_PurePPO",
        "B5_PurePPO_Long",
        "Proposed_MPC_ResidualPPO",
        "Ablation_StaticBeta",
        "Ablation_NoGuardBreakRule",
        "Ablation_NoSlewCBF",
        "Ablation_WinRateOnly",
        "B4_MPC_TacticalOnly",
        "Proposed_TacticalOnly",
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
    per_seed = full_df.groupby(["seed", "method"], as_index=False)[metric_cols].mean()
    seed_summary = per_seed.groupby("method")[metric_cols].agg(["mean", "std"]).loc[methods_order]
    seed_summary.to_csv(res_dir / "summary_overall_seedlevel_v3.csv")

    core_for_tests = [
        "B1_Static",
        "B2_HeuristicDDA",
        "B3_PID",
        "B4_MPC",
        "B4_MPC_Smooth",
        "B5_PurePPO",
        "B5_PurePPO_Long",
        "Proposed_MPC_ResidualPPO",
        "Ablation_StaticBeta",
        "Ablation_NoGuardBreakRule",
        "Ablation_NoSlewCBF",
        "Ablation_WinRateOnly",
    ]
    stat_df = compute_paired_stats_dz(full_df, core_for_tests)
    stat_df.to_csv(res_dir / "statistical_tests_v3.csv", index=False)

    ps_tac = per_seed[per_seed["method"].isin(["Proposed_TacticalOnly", "B4_MPC_TacticalOnly"])]
    p_tac = ps_tac[ps_tac["method"] == "Proposed_TacticalOnly"].sort_values("seed")
    m_tac = ps_tac[ps_tac["method"] == "B4_MPC_TacticalOnly"].sort_values("seed")
    tac_tests = {}
    for col in ["win_mae", "control_jitter", "tension", "exploit_dominance", "episode_return"]:
        diff = p_tac[col].to_numpy() - m_tac[col].to_numpy()
        res = stats.wilcoxon(p_tac[col], m_tac[col], zero_method="wilcox")
        tac_tests[col] = {
            "prop_mean": round(float(p_tac[col].mean()), 4),
            "mpc_mean": round(float(m_tac[col].mean()), 4),
            "delta": round(float(diff.mean()), 4),
            "p_value": float(res.pvalue),
            "cohen_dz": round(float(diff.mean() / (np.std(diff, ddof=1) + 1e-12)), 2),
        }

    M = 10
    oracle_mae = sum(math.comb(M, j) * (0.5 ** M) * abs(j / M - 0.5) for j in range(M + 1))
    oracle_rmse = math.sqrt(0.25 / M)
    prop_rmse = float(seed_summary.loc["Proposed_MPC_ResidualPPO", ("win_rmse", "mean")])
    pure_ctrl_rmse = math.sqrt(max(0.0, prop_rmse ** 2 - oracle_rmse ** 2))

    grappler_df = (
        full_char_df[
            full_char_df["character"].isin(["SF6_Zangief", "T8_King"])
            & full_char_df["method"].isin(["B1_Static", "B4_MPC", "Proposed_MPC_ResidualPPO", "Ablation_NoGuardBreakRule"])
        ]
        .groupby(["character", "method"])[["win_mae", "win_rate", "tension", "exploit", "gb_rate"]]
        .mean()
        .round(4)
    )

    out_summary = {
        "r_du_smooth": r_du_smooth,
        "oracle_noise_floor": {
            "M": M,
            "oracle_mae": round(oracle_mae, 4),
            "oracle_rmse": round(oracle_rmse, 4),
            "proposed_rmse": round(prop_rmse, 4),
            "proposed_pure_control_rmse": round(pure_ctrl_rmse, 4),
        },
        "tactical_only_comparison": tac_tests,
        "saturation_diagnostics": diag_df.groupby("method")[["control_jitter", "peak_du", "sat_rate", "mean_unorm", "win_mae", "episode_return"]]
        .mean()
        .round(4)
        .to_dict(orient="index"),
        "seed_level_means": {
            m: {c: round(float(seed_summary.loc[m, (c, "mean")]), 4) for c in metric_cols}
            for m in methods_order
        },
        "seed_level_stds": {
            m: {c: round(float(seed_summary.loc[m, (c, "std")]), 4) for c in metric_cols}
            for m in methods_order
        },
    }
    (res_dir / "review_v3_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    print("\n=== UNIFIED 30-SEED SUMMARY (Mean +/- Seed-SD) ===", flush=True)
    for m in methods_order:
        d = out_summary["seed_level_means"][m]
        s = out_summary["seed_level_stds"][m]
        print(
            f"{m:<26} | MAE {d['win_mae']:.3f}±{s['win_mae']:.3f} | RMSE {d['win_rmse']:.3f}±{s['win_rmse']:.3f} | "
            f"Jitt {d['control_jitter']:.3f}±{s['control_jitter']:.3f} | Tens {d['tension']:.3f}±{s['tension']:.3f} | "
            f"Expl {d['exploit_dominance']:.3f}±{s['exploit_dominance']:.3f} | GR {d['game_refinement']:.3f}±{s['game_refinement']:.3f} | "
            f"Ret {d['episode_return']:+6.2f}±{s['episode_return']:.2f}",
            flush=True,
        )

    print("\n=== GRAPPLER CAUSAL ABLATION (NoGuardBreakRule vs Proposed) ===", flush=True)
    print(grappler_df.to_string(), flush=True)

    print("\n=== TACTICAL-ONLY (damage_scale = 1.00x FIXED) COMPARISON ===", flush=True)
    print(json.dumps(tac_tests, indent=2), flush=True)

    print("\n=== BINOMIAL NOISE FLOOR (M=10) ===", flush=True)
    print(json.dumps(out_summary["oracle_noise_floor"], indent=2), flush=True)

    print(f"\nAll review v3 experiments finished in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
