"""Final parity refinement for v4 Entertainment Computing submission:
- Trains Proposed & decoupled ablations cleanly with exact Lipschitz-normalized PGD MPC (r_du = 2.4,
  exact parity with B4_MPC_Smooth & B4_MPC_MultiObj, NO dead guard-break rule) at 4,860 steps (1x budget).
- Trains B5_PurePPO_FrameStack_4.9k at the exact same 4,860-step budget (1x budget) to prove sample-efficiency
  against 10.3x-budget B5_PurePPO_FrameStack (50.1k steps).
- Re-evaluates ONLY the updated methods across all 30 paired seeds and merges with existing v4 baselines.
- Re-runs 30-seed kappa sensitivity, 30-seed (beta_0 x slew_limit) grid, and Proposed sliding-window (W=1,5,10).
- Runs T8_Jin S5 bias diagnosis and per-character Tactical-Only analysis.
"""

from __future__ import annotations

from collections import deque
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

from combat_balance.agents import ControllableOpponentAI
from combat_balance.controllers import (
    ACTION_DIM,
    BaseController,
    ControlGuidedResidualPPOController,
    FrameStackedPPOController,
    GaussianMLPActorCritic,
    RLSMPCController,
    STATE_DIM,
    TARGET_WIN_RATE,
    build_state_vector,
    compute_step_reward,
)
from combat_balance.scenarios import (
    ClosedLoopCombatPlant,
    WindowTelemetry,
    make_all_scenarios,
)
from combat_balance.simulator import (
    ARCHETYPES,
    Action,
    CombatSimulator,
    OpponentControlParams,
)
from run_benchmark import (
    compute_max_overshoot,
    compute_settling_time,
    sample_random_training_segment,
)
from run_ec_review_v4 import (
    TACTICAL_U1_LOCK,
    TacticalOnlyWrapper,
    compute_paired_stats_v4,
)

R_DU_PARITY = 2.4


def train_parity_policy(args: tuple[str, int]) -> tuple[str, dict[str, np.ndarray], list[dict]]:
    mode, seed = args
    rng = np.random.default_rng(seed)
    gamma, lam = 0.95, 0.92
    num_updates, episodes_per_update, steps_per_ep, matches_per_step = 45, 3, 36, 8  # exact 4,860 steps!

    if mode == "framestack_4.9k":
        stack_len = 4
        policy = GaussianMLPActorCritic(STATE_DIM * stack_len, ACTION_DIM, hidden=64, seed=seed)
        history, best_ret, best_w = [], -1e9, policy.clone_weights()
        for upd in range(1, num_updates + 1):
            buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D, ep_rets, ep_maes = [], [], [], [], [], [], [], []
            for _ in range(episodes_per_update):
                plant = ClosedLoopCombatPlant(matches_per_step=matches_per_step, seed=int(rng.integers(0, 10_000_000)))
                prev_u = np.zeros(ACTION_DIM)
                err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
                hist = [np.zeros(STATE_DIM) for _ in range(stack_len)]
                tel, ep_ret, w_errs = None, 0.0, []
                seg1, seg2 = sample_random_training_segment(rng), sample_random_training_segment(rng)
                sw = int(rng.integers(12, steps_per_ep - 10))
                for k in range(steps_per_ep):
                    bot, pa, oa = seg1 if k < sw else seg2
                    if tel is not None:
                        err = tel.win_rate - TARGET_WIN_RATE
                        err_ema = 0.55 * err + 0.45 * err_ema
                        err_deriv = err - prev_err
                        prev_err = err
                        exploit_ema = 0.60 * tel.exploit_dominance + 0.40 * exploit_ema
                    else:
                        err_deriv = 0.0
                    hist.pop(0)
                    hist.append(build_state_vector(tel, prev_u, err_ema, err_deriv, exploit_ema))
                    st = np.concatenate(hist, axis=0)
                    raw_act, logp, val = policy.sample_action(st, rng, deterministic=False)
                    u_app = np.clip(raw_act, -1.0, 1.0)
                    ntel = plant.step(k, bot, pa, oa, u_app)
                    rew = compute_step_reward(ntel, u_app, prev_u, True, True)
                    buf_S.append(st); buf_A.append(raw_act); buf_LP.append(logp)
                    buf_R.append(rew); buf_V.append(val); buf_D.append(1.0 if k == steps_per_ep - 1 else 0.0)
                    prev_u, tel = u_app, ntel
                    ep_ret += rew; w_errs.append(abs(ntel.win_rate - TARGET_WIN_RATE))
                ep_rets.append(ep_ret); ep_maes.append(float(np.mean(w_errs)))
            S, A, old_lp, R, V, D = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D))
            adv, gae = np.zeros_like(R), 0.0
            for t in reversed(range(len(R))):
                nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
                delta = R[t] + gamma * nv * (1.0 - D[t]) - V[t]
                gae = delta + gamma * lam * (1.0 - D[t]) * gae
                adv[t] = gae
            lr = 2.5e-3 * max(0.25, 1.0 - upd / (num_updates * 1.15))
            st_upd = policy.ppo_update(S, A, old_lp, adv + V, adv, lr=lr, epochs=6)
            mret = float(np.mean(ep_rets))
            if mret > best_ret:
                best_ret, best_w = mret, policy.clone_weights()
            history.append({"mode": mode, "update": upd, "mean_return": mret, "mean_win_mae": float(np.mean(ep_maes)), "loss": st_upd["loss"]})
        return mode, best_w, history

    # Residual PPO modes trained cleanly with normalized-PGD RLS-MPC (r_du=2.4) and error gate kappa=22.0
    use_slew = mode in ("proposed_v4", "no_smooth_only_v4", "winrate_only_v4")
    include_smooth = mode in ("proposed_v4", "no_slew_only_v4", "winrate_only_v4")
    include_exploit = mode != "winrate_only_v4"
    residual_scale = 0.28
    slew_limit = 0.25
    kappa = 22.0

    policy = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32, seed=seed)
    history, best_ret, best_w = [], -1e9, policy.clone_weights()

    for upd in range(1, num_updates + 1):
        buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D, ep_rets, ep_maes = [], [], [], [], [], [], [], []
        for _ in range(episodes_per_update):
            plant = ClosedLoopCombatPlant(matches_per_step=matches_per_step, seed=int(rng.integers(0, 10_000_000)))
            mpc = RLSMPCController(horizon=5, slew_limit=slew_limit, r_du=R_DU_PARITY)
            mpc.reset()
            prev_u = np.zeros(ACTION_DIM)
            err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
            tel, ep_ret, w_errs = None, 0.0, []
            seg1, seg2 = sample_random_training_segment(rng), sample_random_training_segment(rng)
            sw = int(rng.integers(12, steps_per_ep - 10))
            for k in range(steps_per_ep):
                bot, pa, oa = seg1 if k < sw else seg2
                if tel is not None:
                    err = tel.win_rate - TARGET_WIN_RATE
                    err_ema = 0.55 * err + 0.45 * err_ema
                    err_deriv = err - prev_err
                    prev_err = err
                    exploit_ema = 0.60 * tel.exploit_dominance + 0.40 * exploit_ema
                else:
                    err_deriv = 0.0
                st = build_state_vector(tel, prev_u, err_ema, err_deriv, exploit_ema)
                raw_act, logp, val = policy.sample_action(st, rng, deterministic=False)
                mpc.prev_u = prev_u.copy()
                u_mpc = mpc.compute_mpc_action(tel)
                eff_beta = residual_scale * float(np.exp(-kappa * (err_ema ** 2)))
                u_cmd = u_mpc + eff_beta * raw_act
                if use_slew:
                    du = np.clip(u_cmd - prev_u, -slew_limit, slew_limit)
                    u_app = np.clip(prev_u + du, -1.0, 1.0)
                else:
                    u_app = np.clip(u_cmd, -1.0, 1.0)
                ntel = plant.step(k, bot, pa, oa, u_app)
                rew = compute_step_reward(ntel, u_app, prev_u, include_exploit, include_smooth)
                buf_S.append(st); buf_A.append(raw_act); buf_LP.append(logp)
                buf_R.append(rew); buf_V.append(val); buf_D.append(1.0 if k == steps_per_ep - 1 else 0.0)
                prev_u, tel = u_app, ntel
                ep_ret += rew; w_errs.append(abs(ntel.win_rate - TARGET_WIN_RATE))
            ep_rets.append(ep_ret); ep_maes.append(float(np.mean(w_errs)))
        S, A, old_lp, R, V, D = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D))
        adv, gae = np.zeros_like(R), 0.0
        for t in reversed(range(len(R))):
            nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
            delta = R[t] + gamma * nv * (1.0 - D[t]) - V[t]
            gae = delta + gamma * lam * (1.0 - D[t]) * gae
            adv[t] = gae
        lr = 2.8e-3 * max(0.25, 1.0 - upd / (num_updates * 1.15))
        st_upd = policy.ppo_update(S, A, old_lp, adv + V, adv, lr=lr, epochs=6)
        mret = float(np.mean(ep_rets))
        if mret > best_ret:
            best_ret, best_w = mret, policy.clone_weights()
        history.append({"mode": mode, "update": upd, "mean_return": mret, "mean_win_mae": float(np.mean(ep_maes)), "loss": st_upd["loss"]})
    return mode, best_w, history


UPDATED_SPECS = [
    "B5_PurePPO_FrameStack_4.9k",
    "Proposed_MPC_ResidualPPO",
    "Ablation_StaticBeta",
    "Ablation_NoSlewFilterOnly",
    "Ablation_NoSmoothRewardOnly",
    "Ablation_WinRateOnly",
    "Proposed_TacticalOnly",
]


def make_updated_ctrl(spec: str, weights_map: dict[str, dict[str, np.ndarray]]) -> BaseController:
    if spec == "B5_PurePPO_FrameStack_4.9k":
        pol = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64)
        pol.load_weights(weights_map["framestack_4.9k"])
        c = FrameStackedPPOController(pol, stack_len=4, deterministic=True)
        c.name = "B5_PurePPO_FrameStack_4.9k"
        return c
    if spec == "Proposed_MPC_ResidualPPO":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["proposed_v4"])
        return ControlGuidedResidualPPOController(
            pol, residual_scale=0.28, slew_limit=0.25, r_du=R_DU_PARITY,
            use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True,
        )
    if spec == "Ablation_StaticBeta":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["proposed_v4"])
        return ControlGuidedResidualPPOController(
            pol, residual_scale=0.35, slew_limit=0.25, r_du=R_DU_PARITY,
            use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=0.0, deterministic=True,
            custom_name="Ablation_StaticBeta",
        )
    if spec == "Ablation_NoSlewFilterOnly":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["no_slew_only_v4"])
        return ControlGuidedResidualPPOController(
            pol, residual_scale=0.28, slew_limit=0.25, r_du=R_DU_PARITY,
            use_slew_barrier=False, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True,
            custom_name="Ablation_NoSlewFilterOnly",
        )
    if spec == "Ablation_NoSmoothRewardOnly":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["no_smooth_only_v4"])
        return ControlGuidedResidualPPOController(
            pol, residual_scale=0.28, slew_limit=0.25, r_du=R_DU_PARITY,
            use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True,
            custom_name="Ablation_NoSmoothRewardOnly",
        )
    if spec == "Ablation_WinRateOnly":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["winrate_only_v4"])
        return ControlGuidedResidualPPOController(
            pol, residual_scale=0.28, slew_limit=0.25, r_du=R_DU_PARITY,
            use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True,
            custom_name="Ablation_WinRateOnly",
        )
    if spec == "Proposed_TacticalOnly":
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(weights_map["proposed_v4"])
        inner = ControlGuidedResidualPPOController(
            pol, residual_scale=0.28, slew_limit=0.25, r_du=R_DU_PARITY,
            use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True,
        )
        return TacticalOnlyWrapper(inner, "Proposed_TacticalOnly")
    raise ValueError(spec)


def eval_seed_updated(args: tuple[int, dict[str, dict[str, np.ndarray]]]) -> tuple[list[dict], list[dict], list[dict], dict]:
    seed, weights_map = args
    rows, char_rows, s3_rows = [], [], []
    trajs: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for sc_idx, _ in enumerate(make_all_scenarios()):
        for spec in UPDATED_SPECS:
            sc = make_all_scenarios()[sc_idx]
            ctrl = make_updated_ctrl(spec, weights_map)
            ctrl.reset()
            rng_sim = np.random.default_rng(10_000 * seed + 100 * sc_idx)
            sim = CombatSimulator(rng_sim)
            opp_ai = ControllableOpponentAI()
            rng_ctrl = np.random.default_rng(50_000 * seed + sc_idx)

            T, M = sc.total_steps, 10
            win_rates, tensions, entropies, exploits, grs, gbs = (np.zeros(T) for _ in range(6))
            close_rates, spam60_rates, spam65_rates, rewards = (np.zeros(T) for _ in range(4))
            u_hist = np.zeros((T, ACTION_DIM))
            per_char: dict[str, dict[str, list[float]]] = {}
            s3_p2 = {k: [] for k in ("win", "exp", "spam60", "spam65", "viol55", "viol60", "lp", "hs", "js")}
            s3_p3 = {k: [] for k in ("win", "exp", "spam60", "spam65", "viol55", "viol60", "lp", "hs", "js")}

            tel = None
            prev_u = ctrl.prev_u.copy()
            for k in range(T):
                bot, pa, oa = sc.get_step_config(k)
                u = ctrl.act(tel, rng_ctrl)
                params = OpponentControlParams.from_vector(u)
                wins = 0.0
                ts_m, es_m, xs_m, gr_m, gb_m, du_m = [], [], [], [], [], []
                atk_tot = np.zeros(3)
                close_cnt, sp60_cnt, sp65_cnt = 0, 0, 0
                for _ in range(M):
                    res = sim.run_match(bot, opp_ai, pa, oa, params)
                    wins += 0.5 if res.draw else (1.0 if res.player_won else 0.0)
                    ts_m.append(res.tension); es_m.append(res.player_attack_entropy)
                    xs_m.append(res.player_exploit_dominance); gr_m.append(res.game_refinement)
                    gb_m.append(res.guard_break_rate); du_m.append(res.duration_ticks)
                    if res.tension >= 0.75: close_cnt += 1
                    if res.player_exploit_dominance >= 0.60: sp60_cnt += 1
                    if res.player_exploit_dominance >= 0.65: sp65_cnt += 1
                    atk_tot[0] += res.player_action_counts[int(Action.LIGHT_PUNCH)]
                    atk_tot[1] += res.player_action_counts[int(Action.HEAVY_STRIKE)]
                    atk_tot[2] += res.player_action_counts[int(Action.JUMP_STRIKE)]
                asum = max(1.0, float(atk_tot.sum()))
                shares = (float(atk_tot[0]/asum), float(atk_tot[1]/asum), float(atk_tot[2]/asum))
                tel = WindowTelemetry(
                    step=k, win_rate=float(wins/M), tension=float(np.mean(ts_m)), entropy=float(np.mean(es_m)),
                    exploit_dominance=float(np.mean(xs_m)), game_refinement=float(np.mean(gr_m)),
                    guard_break_rate=float(np.mean(gb_m)), avg_duration=float(np.mean(du_m)),
                    player_type=bot.name, player_arch=pa.name, franchise=pa.franchise, action_shares=shares,
                )
                win_rates[k], tensions[k], entropies[k] = tel.win_rate, tel.tension, tel.entropy
                exploits[k], grs[k], gbs[k] = tel.exploit_dominance, tel.game_refinement, tel.guard_break_rate
                u_hist[k] = u
                close_rates[k], spam60_rates[k], spam65_rates[k] = close_cnt/M, sp60_cnt/M, sp65_cnt/M
                rewards[k] = compute_step_reward(tel, u, prev_u, True, True)
                prev_u = u.copy()

                c_acc = per_char.setdefault(tel.player_arch, {k: [] for k in ("win_err", "win_rate", "tension", "exploit", "gr", "gb", "sat")})
                c_acc["win_err"].append(abs(tel.win_rate - TARGET_WIN_RATE))
                c_acc["win_rate"].append(tel.win_rate); c_acc["tension"].append(tel.tension)
                c_acc["exploit"].append(tel.exploit_dominance); c_acc["gr"].append(tel.game_refinement)
                c_acc["gb"].append(tel.guard_break_rate); c_acc["sat"].append(float(np.mean(np.abs(u) >= 0.99)))

                if sc.name == "S3_Dual_ExploitShock":
                    b = s3_p2 if (20 <= k < 50) else (s3_p3 if k >= 50 else None)
                    if b is not None:
                        b["win"].append(tel.win_rate); b["exp"].append(tel.exploit_dominance)
                        b["spam60"].append(sp60_cnt/M); b["spam65"].append(sp65_cnt/M)
                        b["viol55"].append(1.0 if tel.exploit_dominance > 0.55 else 0.0)
                        b["viol60"].append(1.0 if tel.exploit_dominance > 0.60 else 0.0)
                        b["lp"].append(shares[0]); b["hs"].append(shares[1]); b["js"].append(shares[2])

            du_norms = np.linalg.norm(np.diff(u_hist, axis=0), axis=1)
            win_err = np.abs(win_rates - TARGET_WIN_RATE)
            rows.append({
                "seed": seed, "scenario": sc.name, "method": spec,
                "win_mae": float(np.mean(win_err)), "win_rmse": float(np.sqrt(np.mean((win_rates - TARGET_WIN_RATE)**2))),
                "max_overshoot": compute_max_overshoot(win_rates, sc.disturbance_steps),
                "settling_time": compute_settling_time(win_rates, sc.disturbance_steps),
                "control_jitter": float(np.mean(du_norms)), "peak_du": float(np.max(du_norms)),
                "sat_rate": float(np.mean(np.abs(u_hist) >= 0.99)), "mean_unorm": float(np.mean(np.linalg.norm(u_hist, axis=1))),
                "tension": float(np.mean(tensions)), "close_match_rate": float(np.mean(close_rates)),
                "entropy": float(np.mean(entropies)), "exploit_dominance": float(np.mean(exploits)),
                "spam60_rate": float(np.mean(spam60_rates)), "spam65_rate": float(np.mean(spam65_rates)),
                "game_refinement": float(np.mean(grs)), "guard_break_rate": float(np.mean(gbs)),
                "episode_return": float(np.sum(rewards)),
            })
            for cname, d in per_char.items():
                char_rows.append({
                    "seed": seed, "scenario": sc.name, "method": spec, "character": cname,
                    "franchise": ARCHETYPES[cname].franchise, "win_mae": float(np.mean(d["win_err"])),
                    "win_rate": float(np.mean(d["win_rate"])), "tension": float(np.mean(d["tension"])),
                    "exploit": float(np.mean(d["exploit"])), "gr": float(np.mean(d["gr"])),
                    "gb_rate": float(np.mean(d["gb"])), "sat_rate": float(np.mean(d["sat"])),
                })
            if sc.name == "S3_Dual_ExploitShock":
                for pname, b in [("P2_Cammy_LP", s3_p2), ("P3_King_Free", s3_p3)]:
                    s3_rows.append({
                        "seed": seed, "method": spec, "phase": pname,
                        "win_rate": float(np.mean(b["win"])), "exploit": float(np.mean(b["exp"])),
                        "spam60_rate": float(np.mean(b["spam60"])), "spam65_rate": float(np.mean(b["spam65"])),
                        "viol55_rate": float(np.mean(b["viol55"])), "viol60_rate": float(np.mean(b["viol60"])),
                        "lp": float(np.mean(b["lp"])), "hs": float(np.mean(b["hs"])), "js": float(np.mean(b["js"])),
                    })
            if spec == "Proposed_MPC_ResidualPPO":
                trajs[(sc.name, spec)] = {
                    "win_rate": win_rates, "tension": tensions, "exploit": exploits,
                    "u_norm": np.linalg.norm(u_hist, axis=1),
                }
    return rows, char_rows, s3_rows, trajs


def eval_sens_v4(args: tuple[float, float, float, dict[str, np.ndarray], int]) -> dict:
    beta, slew, kappa, weights, n_seeds = args
    seed_rows = []
    for seed in range(n_seeds):
        s_mae, s_jitt, s_tens, s_exp, s_settl, s_ret = [], [], [], [], [], []
        for sc_idx, sc in enumerate(make_all_scenarios()):
            pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
            pol.load_weights(weights)
            ctrl = ControlGuidedResidualPPOController(
                pol, residual_scale=beta, slew_limit=slew, r_du=R_DU_PARITY,
                use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=kappa, deterministic=True,
            )
            ctrl.reset()
            plant = ClosedLoopCombatPlant(matches_per_step=10, seed=10_000 * seed + 100 * sc_idx)
            rng_c = np.random.default_rng(50_000 * seed + sc_idx)
            tel, prev_u = None, np.zeros(ACTION_DIM)
            u_hist, w_hist = np.zeros((sc.total_steps, ACTION_DIM)), np.zeros(sc.total_steps)
            exps, tens, rews = [], [], []
            for k in range(sc.total_steps):
                bot, pa, oa = sc.get_step_config(k)
                u = ctrl.act(tel, rng_c)
                tel = plant.step(k, bot, pa, oa, u)
                u_hist[k] = u; w_hist[k] = tel.win_rate
                exps.append(tel.exploit_dominance); tens.append(tel.tension)
                rews.append(compute_step_reward(tel, u, prev_u, True, True))
                prev_u = u.copy()
            s_mae.append(float(np.mean(np.abs(w_hist - TARGET_WIN_RATE))))
            s_jitt.append(float(np.mean(np.linalg.norm(np.diff(u_hist, axis=0), axis=1))))
            s_tens.append(float(np.mean(tens))); s_exp.append(float(np.mean(exps)))
            s_settl.append(compute_settling_time(w_hist, sc.disturbance_steps))
            s_ret.append(float(np.sum(rews)))
        seed_rows.append((np.mean(s_mae), np.mean(s_jitt), np.mean(s_tens), np.mean(s_exp), np.mean(s_settl), np.mean(s_ret)))
    arr = np.asarray(seed_rows)
    return {
        "beta": beta, "slew_limit": slew, "kappa": kappa,
        "win_mae": float(arr[:, 0].mean()), "win_mae_sd": float(arr[:, 0].std(ddof=1)),
        "control_jitter": float(arr[:, 1].mean()), "tension": float(arr[:, 2].mean()),
        "exploit_dominance": float(arr[:, 3].mean()), "settling_time": float(arr[:, 4].mean()),
        "episode_return": float(arr[:, 5].mean()), "return_sd": float(arr[:, 5].std(ddof=1)),
    }


def eval_sliding_proposed(args: tuple[int, dict[str, np.ndarray]]) -> list[dict]:
    seed, prop_w = args
    rows = []
    total_matches, scale_m = 320, 4
    for W in (1, 5, 10):
        for sc_idx, sc in enumerate(make_all_scenarios()):
            pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
            pol.load_weights(prop_w)
            ctrl = ControlGuidedResidualPPOController(
                pol, residual_scale=0.28, slew_limit=0.25, r_du=R_DU_PARITY,
                use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True,
            )
            ctrl.reset()
            sim = CombatSimulator(np.random.default_rng(70_000 * seed + 100 * sc_idx + W))
            opp_ai = ControllableOpponentAI()
            rng_c = np.random.default_rng(90_000 * seed + sc_idx)
            buf_win, buf_tens, buf_ent, buf_exp, buf_gr, buf_gb, buf_dur, buf_sh = (deque(maxlen=W) for _ in range(8))
            eval_win_q = deque(maxlen=10)
            eval_win_traj = np.zeros(total_matches)
            u_hist = np.zeros((total_matches, ACTION_DIM))
            tens_arr, exp_arr, close_arr, spam60_arr = (np.zeros(total_matches) for _ in range(4))
            tel = None
            for m in range(total_matches):
                bot, pa, oa = sc.get_step_config(min(sc.total_steps - 1, m // scale_m))
                u = ctrl.act(tel, rng_c)
                res = sim.run_match(bot, opp_ai, pa, oa, OpponentControlParams.from_vector(u))
                w_val = 0.5 if res.draw else (1.0 if res.player_won else 0.0)
                buf_win.append(w_val); buf_tens.append(res.tension); buf_ent.append(res.player_attack_entropy)
                buf_exp.append(res.player_exploit_dominance); buf_gr.append(res.game_refinement)
                buf_gb.append(res.guard_break_rate); buf_dur.append(res.duration_ticks)
                at = (res.player_action_counts[int(Action.LIGHT_PUNCH)], res.player_action_counts[int(Action.HEAVY_STRIKE)], res.player_action_counts[int(Action.JUMP_STRIKE)])
                asum = max(1.0, float(sum(at)))
                buf_sh.append((at[0]/asum, at[1]/asum, at[2]/asum))
                eval_win_q.append(w_val); eval_win_traj[m] = float(np.mean(eval_win_q))
                u_hist[m] = u; tens_arr[m] = res.tension; exp_arr[m] = res.player_exploit_dominance
                close_arr[m] = 1.0 if res.tension >= 0.75 else 0.0
                spam60_arr[m] = 1.0 if res.player_exploit_dominance >= 0.60 else 0.0
                sh_arr = np.mean(np.asarray(buf_sh), axis=0)
                tel = WindowTelemetry(
                    step=m, win_rate=float(np.mean(buf_win)), tension=float(np.mean(buf_tens)),
                    entropy=float(np.mean(buf_ent)), exploit_dominance=float(np.mean(buf_exp)),
                    game_refinement=float(np.mean(buf_gr)), guard_break_rate=float(np.mean(buf_gb)),
                    avg_duration=float(np.mean(buf_dur)), player_type=bot.name, player_arch=pa.name,
                    franchise=pa.franchise, action_shares=(float(sh_arr[0]), float(sh_arr[1]), float(sh_arr[2])),
                )
            dist_matches = tuple(d * scale_m for d in sc.disturbance_steps if d * scale_m < total_matches - 10)
            settl_list = []
            for dm in dist_matches:
                settled = total_matches - dm
                for idx in range(dm, total_matches - 8):
                    if np.all(np.abs(eval_win_traj[idx : idx + 8] - TARGET_WIN_RATE) <= 0.12):
                        settled = idx - dm
                        break
                settl_list.append(float(settled))
            rows.append({
                "seed": seed, "window_W": W, "scenario": sc.name, "method": "Proposed_MPC_ResidualPPO",
                "rolling10_win_mae": float(np.mean(np.abs(eval_win_traj[9:] - TARGET_WIN_RATE))),
                "settling_matches": float(np.mean(settl_list)) if settl_list else 0.0,
                "match_jitter": float(np.mean(np.linalg.norm(np.diff(u_hist, axis=0), axis=1))),
                "tension": float(np.mean(tens_arr)), "close_match_rate": float(np.mean(close_arr)),
                "exploit": float(np.mean(exp_arr)), "spam60_rate": float(np.mean(spam60_arr)),
            })
    return rows


def diagnose_s5_jin(prop_w: dict[str, np.ndarray]) -> dict:
    segs = {"P1_Jin_Bal": [], "P4_Jin_Novice": []}
    for seed in range(30):
        sc = make_all_scenarios()[4]
        pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
        pol.load_weights(prop_w)
        ctrl = ControlGuidedResidualPPOController(
            pol, residual_scale=0.28, slew_limit=0.25, r_du=R_DU_PARITY,
            use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True,
        )
        ctrl.reset()
        plant = ClosedLoopCombatPlant(matches_per_step=10, seed=10_000 * seed + 400)
        rng_c = np.random.default_rng(50_000 * seed + 4)
        tel = None
        for k in range(sc.total_steps):
            bot, pa, oa = sc.get_step_config(k)
            u = ctrl.act(tel, rng_c)
            eff_beta = ctrl.residual_scale * float(np.exp(-ctrl.error_gate_kappa * (ctrl.err_ema ** 2)))
            st = build_state_vector(tel, ctrl.prev_u, ctrl.err_ema, 0.0, ctrl.exploit_ema)
            res_raw, _, _ = ctrl.policy.sample_action(st, rng_c, deterministic=True)
            tel = plant.step(k, bot, pa, oa, u)
            row = (tel.win_rate, u[0], u[1], u[2], eff_beta, float(eff_beta * res_raw[0]), float(eff_beta * res_raw[1]))
            if k < 20: segs["P1_Jin_Bal"].append(row)
            elif k >= 60: segs["P4_Jin_Novice"].append(row)
    out = {}
    for seg, vals in segs.items():
        a = np.asarray(vals)
        out[seg] = {
            "mean_win_rate": round(float(a[:, 0].mean()), 4),
            "mean_u_skill": round(float(a[:, 1].mean()), 4),
            "mean_u_dmg": round(float(a[:, 2].mean()), 4),
            "mean_u_def": round(float(a[:, 3].mean()), 4),
            "mean_eff_beta": round(float(a[:, 4].mean()), 4),
            "mean_res_skill": round(float(a[:, 5].mean()), 4),
            "mean_res_dmg": round(float(a[:, 6].mean()), 4),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    data_dir = ROOT / "data"
    res_dir = ROOT / "results"

    npz_w = np.load(data_dir / "trained_policies.npz")
    weights_map: dict[str, dict[str, np.ndarray]] = {}
    for k in npz_w.files:
        m, p = k.split("__", 1)
        weights_map.setdefault(m, {})[p] = npz_w[k]

    print("=== 1. Training Parity Policies (4.86k steps each, r_du=2.4 normalized PGD, 5 parallel workers) ===", flush=True)
    train_jobs = [
        ("proposed_v4", 2127),
        ("no_slew_only_v4", 2228),
        ("no_smooth_only_v4", 2329),
        ("winrate_only_v4", 2430),
        ("framestack_4.9k", 2531),
    ]
    train_hists = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for mode, w, hist in ex.map(train_parity_policy, train_jobs):
            weights_map[mode] = w
            train_hists.extend(hist)
            print(f"  {mode:<20}: final_ret={hist[-1]['mean_return']:+.2f}, best_ret={max(h['mean_return'] for h in hist):+.2f}, final_mae={hist[-1]['mean_win_mae']:.3f}", flush=True)
    pd.DataFrame(train_hists).to_csv(data_dir / "training_curves_v4_parity.csv", index=False)
    flat_weights = {f"{m}__{k}": v for m, wd in weights_map.items() for k, v in wd.items()}
    np.savez(data_dir / "trained_policies.npz", **flat_weights)

    print("\n=== 2. Evaluating 7 Updated Methods across 30 Paired Seeds (12 workers) ===", flush=True)
    t2 = time.perf_counter()
    new_rows, new_char, new_s3 = [], [], []
    prop_traj_acc: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for r, cr, s3r, tr in ex.map(eval_seed_updated, [(s, weights_map) for s in range(30)]):
            new_rows.extend(r); new_char.extend(cr); new_s3.extend(s3r)
            for key, td in tr.items():
                if key not in prop_traj_acc:
                    prop_traj_acc[key] = {k: [] for k in td}
                for k, arr in td.items():
                    prop_traj_acc[key][k].append(arr)
    print(f"  Done in {time.perf_counter()-t2:.1f}s", flush=True)

    # Merge into v4 master CSVs
    base_df = pd.read_csv(data_dir / "benchmark_raw_30seeds_v4.csv")
    base_char = pd.read_csv(data_dir / "per_character_30seeds_v4.csv")
    base_s3 = pd.read_csv(data_dir / "s3_detailed_30seeds_v4.csv")

    base_df = base_df[~base_df["method"].isin(UPDATED_SPECS)].copy()
    base_char = base_char[~base_char["method"].isin(UPDATED_SPECS)].copy()
    base_s3 = base_s3[~base_s3["method"].isin(UPDATED_SPECS)].copy()

    df = pd.concat([base_df, pd.DataFrame(new_rows)], ignore_index=True)
    char_df = pd.concat([base_char, pd.DataFrame(new_char)], ignore_index=True)
    s3_df = pd.concat([base_s3, pd.DataFrame(new_s3)], ignore_index=True)

    df.to_csv(data_dir / "benchmark_raw_30seeds_v4.csv", index=False)
    char_df.to_csv(data_dir / "per_character_30seeds_v4.csv", index=False)
    s3_df.to_csv(data_dir / "s3_detailed_30seeds_v4.csv", index=False)

    # Update trajectories_mean_std_v4.npz with updated Proposed
    old_tr = dict(np.load(data_dir / "trajectories_mean_std_v4.npz"))
    for (sc_name, m_name), d in prop_traj_acc.items():
        for k, arr_list in d.items():
            st = np.stack(arr_list, axis=0)
            old_tr[f"{sc_name}__{m_name}__{k}__mean"] = st.mean(axis=0)
            old_tr[f"{sc_name}__{m_name}__{k}__std"] = st.std(axis=0, ddof=1)
    np.savez(data_dir / "trajectories_mean_std_v4.npz", **old_tr)

    ALL_METHODS_FINAL = [
        "B1_Static",
        "B2_HeuristicDDA",
        "B3_PID",
        "B4_MPC",
        "B4_MPC_Smooth",
        "B4_MPC_MultiObj",
        "B5_PurePPO",
        "B5_PurePPO_Long",
        "B5_PurePPO_FrameStack_4.9k",
        "B5_PurePPO_FrameStack",
        "Proposed_MPC_ResidualPPO",
        "Ablation_StaticBeta",
        "Ablation_NoSlewFilterOnly",
        "Ablation_NoSmoothRewardOnly",
        "Ablation_NoSlewAndNoSmooth",
        "Ablation_WinRateOnly",
        "B4_MPC_TacticalOnly",
        "Proposed_TacticalOnly",
    ]
    metric_cols = [
        "win_mae", "win_rmse", "max_overshoot", "settling_time",
        "control_jitter", "peak_du", "sat_rate", "mean_unorm",
        "tension", "close_match_rate", "exploit_dominance", "spam60_rate", "spam65_rate",
        "entropy", "game_refinement", "episode_return",
    ]
    per_seed = df.groupby(["seed", "method"], as_index=False)[metric_cols].mean()
    seed_summary = per_seed.groupby("method")[metric_cols].agg(["mean", "std"]).loc[ALL_METHODS_FINAL]
    seed_summary.to_csv(res_dir / "summary_overall_seedlevel_v4.csv")
    df.groupby(["scenario", "method"])[["win_mae", "control_jitter", "exploit_dominance", "tension", "episode_return"]].mean().to_csv(res_dir / "summary_by_scenario_v4.csv")
    char_df.groupby(["character", "method"])[["win_mae", "win_rate", "tension", "exploit", "gr", "gb_rate", "sat_rate"]].mean().to_csv(res_dir / "summary_by_character_v4.csv")
    s3_df.groupby(["phase", "method"])[["win_rate", "exploit", "spam60_rate", "spam65_rate", "viol55_rate", "viol60_rate", "lp", "hs", "js"]].mean().to_csv(res_dir / "s3_detailed_summary_v4.csv")

    core_methods = [m for m in ALL_METHODS_FINAL if not m.endswith("TacticalOnly")]
    stat_df = compute_paired_stats_v4(df, core_methods)
    stat_df.to_csv(res_dir / "statistical_tests_v4.csv", index=False)

    print("\n=== 3. Running 30-Seed Kappa + (beta_0 x slew) Sensitivity for Proposed_v4 ===", flush=True)
    t3 = time.perf_counter()
    prop_w = weights_map["proposed_v4"]
    k_tasks = [(0.28, 0.25, kap, prop_w, 30) for kap in (0.0, 5.0, 12.0, 22.0, 40.0, 60.0)]
    g_tasks = [(b, s, 22.0, prop_w, 30) for b in (0.00, 0.15, 0.28, 0.45) for s in (0.15, 0.25, 0.40)]
    with ProcessPoolExecutor(max_workers=12) as ex:
        all_sens = list(ex.map(eval_sens_v4, k_tasks + g_tasks))
    k_df = pd.DataFrame(all_sens[: len(k_tasks)])
    g_df = pd.DataFrame(all_sens[len(k_tasks) :])
    k_df.to_csv(res_dir / "sensitivity_kappa_30seeds.csv", index=False)
    g_df.to_csv(res_dir / "sensitivity_grid_30seeds.csv", index=False)
    print(f"  Sensitivity done in {time.perf_counter()-t3:.1f}s", flush=True)
    print(k_df[["kappa", "win_mae", "settling_time", "control_jitter", "tension", "episode_return"]].round(4).to_string(index=False), flush=True)

    print("\n=== 4. Updating Proposed on Sliding-Window Real-Time Benchmark (W=1,5,10, 30 seeds) ===", flush=True)
    t4 = time.perf_counter()
    sl_prop = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for r in ex.map(eval_sliding_proposed, [(s, prop_w) for s in range(30)]):
            sl_prop.extend(r)
    sl_old = pd.read_csv(data_dir / "sliding_window_30seeds_v4.csv")
    sl_old = sl_old[sl_old["method"] != "Proposed_MPC_ResidualPPO"].copy()
    sl_df = pd.concat([sl_old, pd.DataFrame(sl_prop)], ignore_index=True)
    sl_df.to_csv(data_dir / "sliding_window_30seeds_v4.csv", index=False)
    sl_per_seed = sl_df.groupby(["seed", "window_W", "method"], as_index=False)[
        ["rolling10_win_mae", "settling_matches", "match_jitter", "tension", "close_match_rate", "exploit", "spam60_rate"]
    ].mean()
    sl_per_seed.groupby(["window_W", "method"])[
        ["rolling10_win_mae", "settling_matches", "match_jitter", "tension", "close_match_rate", "exploit", "spam60_rate"]
    ].agg(["mean", "std"]).to_csv(res_dir / "sliding_window_summary_v4.csv")
    print(f"  Sliding-Window done in {time.perf_counter()-t4:.1f}s", flush=True)
    print(sl_per_seed.groupby(["window_W", "method"])[["rolling10_win_mae", "settling_matches", "match_jitter", "tension", "exploit"]].mean().round(4).to_string(), flush=True)

    # Tactical-Only paired tests + T8_Jin diagnosis + Oracle floor
    p_tac = per_seed[per_seed["method"] == "Proposed_TacticalOnly"].sort_values("seed")
    m_tac = per_seed[per_seed["method"] == "B4_MPC_TacticalOnly"].sort_values("seed")
    tac_tests = {}
    for col in ["win_mae", "settling_time", "control_jitter", "tension", "close_match_rate", "exploit_dominance", "episode_return"]:
        diff = p_tac[col].to_numpy() - m_tac[col].to_numpy()
        res = stats.wilcoxon(p_tac[col], m_tac[col], zero_method="wilcox")
        tac_tests[col] = {
            "prop_mean": round(float(p_tac[col].mean()), 4), "mpc_mean": round(float(m_tac[col].mean()), 4),
            "delta": round(float(diff.mean()), 4), "p_value": float(res.pvalue),
            "cohen_dz": round(float(diff.mean() / (np.std(diff, ddof=1) + 1e-12)), 2),
        }

    prev_sum = json.loads((res_dir / "review_v4_summary.json").read_text(encoding="utf-8"))
    M = 10
    oracle_mae = sum(math.comb(M, j) * (0.5 ** M) * abs(j / M - 0.5) for j in range(M + 1))
    oracle_rmse = math.sqrt(0.25 / M)
    prop_rmse = float(seed_summary.loc["Proposed_MPC_ResidualPPO", ("win_rmse", "mean")])
    pure_ctrl_rmse = math.sqrt(max(0.0, prop_rmse ** 2 - oracle_rmse ** 2))

    prev_sum.update({
        "r_du_parity": R_DU_PARITY,
        "oracle_noise_floor": {
            "M": M, "oracle_mae": round(oracle_mae, 4), "oracle_rmse": round(oracle_rmse, 4),
            "proposed_rmse": round(prop_rmse, 4), "proposed_pure_control_rmse": round(pure_ctrl_rmse, 4),
        },
        "tactical_only_comparison": tac_tests,
        "t8_jin_s5_diagnosis": diagnose_s5_jin(prop_w),
        "seed_level_means": {m: {c: round(float(seed_summary.loc[m, (c, "mean")]), 4) for c in metric_cols} for m in ALL_METHODS_FINAL},
        "seed_level_stds": {m: {c: round(float(seed_summary.loc[m, (c, "std")]), 4) for c in metric_cols} for m in ALL_METHODS_FINAL},
    })
    (res_dir / "review_v4_summary.json").write_text(json.dumps(prev_sum, indent=2), encoding="utf-8")

    print("\n=== FINAL 18-METHOD 30-SEED SUMMARY (r_du=2.4 PARITY, EXACT LIPSCHITZ PGD) ===", flush=True)
    for m in ALL_METHODS_FINAL:
        dm = {c: float(seed_summary.loc[m, (c, "mean")]) for c in metric_cols}
        ds = {c: float(seed_summary.loc[m, (c, "std")]) for c in metric_cols}
        print(
            f"{m:<28} | MAE {dm['win_mae']:.3f}±{ds['win_mae']:.3f} | Settl {dm['settling_time']:5.2f} | "
            f"Jitt {dm['control_jitter']:.3f} | Sat {dm['sat_rate']*100:5.2f}% | "
            f"Tens {dm['tension']:.3f} | Close {dm['close_match_rate']*100:4.1f}% | "
            f"Expl {dm['exploit_dominance']:.3f} | Ret {dm['episode_return']:+6.2f}±{ds['episode_return']:.2f}",
            flush=True,
        )

    print(f"\nALL FINAL PARITY REFINEMENTS DONE in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
