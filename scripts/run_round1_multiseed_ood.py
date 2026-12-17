"""Round 1 Fortification Experiment Suite (12-worker parallel):
Eliminates ALL Option-B structural weaknesses identified in 261216_리뷰.pdf:
1. Multi-Training-Seed Rigor (5 independent training seeds: 101, 202, 303, 404, 505):
   - Proposed (4.86k steps) x 5 seeds
   - Proposed_TacticalOnly_Retrained (4.86k steps, damage_scale locked 1.00x during training!) x 5 seeds
   - B5_PurePPO_FrameStack_4.9k (4.86k steps) x 5 seeds
   - B5_PurePPO_FrameStack (50.1k steps, 10.3x budget!) x 5 seeds
2. Out-of-Distribution (OOD) Generalization & FS-PPO (50.1k) Paradox Resolution (5 train seeds x 20 eval seeds):
   - OOD1_ExtremeBossAndGlass: Unseen Boss (HP=165, dmg=1.65, gb=2.0) & Glass-Cannon (HP=65, v=0.19, dmg=1.55)
   - OOD2_LivePatchActuatorShift: Abrupt live-service patch scaling opponent actuator gain (0.50x / 1.70x) + bias shift
   - OOD3_SlidingW5_PerMatch: Zero-shot transfer of FS-PPO (50.1k) vs Proposed vs 2D/4D MPC to M_upd=1, W=5 sliding window
3. Exact Statistical & Safety Hole Closures:
   - Multi-lag win-outcome ACF (lags h=1..9) & exact rolling-10 variance ratio for W=1, 5, 10
   - Exact peak_du (worst-case single-step jump) & Jitter across slew_limit in {0.15, 0.25, 0.40}
"""

from __future__ import annotations

from collections import deque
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
sys.path.insert(0, str(ROOT / "scripts"))

from combat_balance.agents import (
    AggressiveRushBot,
    BalancedTacticalBot,
    ControllableOpponentAI,
    DefensiveCounterBot,
    ExploitUCBBot,
    NoviceBot,
)
from combat_balance.controllers import (
    ACTION_DIM,
    ControlGuidedResidualPPOController,
    FrameStackedPPOController,
    GaussianMLPActorCritic,
    HeuristicDDAController,
    MultiObjectiveRLSMPCController,
    PIDController,
    RLSMPCController,
    STATE_DIM,
    StaticController,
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
    CharacterArchetype,
    CombatSimulator,
    OpponentControlParams,
)
from run_benchmark import (
    compute_max_overshoot,
    compute_settling_time,
    sample_random_training_segment,
)
from run_ec_v4_final_parity import R_DU_PARITY, TACTICAL_U1_LOCK, TacticalOnlyWrapper

TRAIN_SEEDS = [101, 202, 303, 404, 505]


# ---------------------------------------------------------------------------
# 1. Multi-Seed Trainers (Proposed 4.86k, TacticalOnly Retrained 4.86k,
#    FS-PPO 4.86k, FS-PPO 50.1k)
# ---------------------------------------------------------------------------

def train_single_4k_job(args: tuple[str, int]) -> tuple[str, int, dict[str, np.ndarray], float]:
    mode, seed = args
    rng = np.random.default_rng(seed)
    gamma, lam = 0.95, 0.92
    num_updates, episodes_per_update, steps_per_ep, matches_per_step = 45, 3, 36, 8

    if mode == "framestack_4.9k":
        stack_len = 4
        policy = GaussianMLPActorCritic(STATE_DIM * stack_len, ACTION_DIM, hidden=64, seed=seed)
        best_ret, best_w = -1e9, policy.clone_weights()
        for upd in range(1, num_updates + 1):
            buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D, ep_rets = [], [], [], [], [], [], []
            for _ in range(episodes_per_update):
                plant = ClosedLoopCombatPlant(matches_per_step=matches_per_step, seed=int(rng.integers(0, 10_000_000)))
                prev_u = np.zeros(ACTION_DIM)
                err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
                hist = [np.zeros(STATE_DIM) for _ in range(stack_len)]
                tel, ep_ret = None, 0.0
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
                    prev_u, tel = u_app, ntel; ep_ret += rew
                ep_rets.append(ep_ret)
            S, A, old_lp, R, V, D = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D))
            adv, gae = np.zeros_like(R), 0.0
            for t in reversed(range(len(R))):
                nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
                delta = R[t] + gamma * nv * (1.0 - D[t]) - V[t]
                gae = delta + gamma * lam * (1.0 - D[t]) * gae
                adv[t] = gae
            lr = 2.5e-3 * max(0.25, 1.0 - upd / (num_updates * 1.15))
            policy.ppo_update(S, A, old_lp, adv + V, adv, lr=lr, epochs=6)
            mret = float(np.mean(ep_rets))
            if mret > best_ret:
                best_ret, best_w = mret, policy.clone_weights()
        return mode, seed, best_w, best_ret

    # Proposed or TacticalOnly Retrained
    is_tactical = mode == "proposed_tactical_retrained"
    policy = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32, seed=seed)
    residual_scale, slew_limit, kappa = 0.28, 0.25, 22.0
    best_ret, best_w = -1e9, policy.clone_weights()

    for upd in range(1, num_updates + 1):
        buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D, ep_rets = [], [], [], [], [], [], []
        for _ in range(episodes_per_update):
            plant = ClosedLoopCombatPlant(matches_per_step=matches_per_step, seed=int(rng.integers(0, 10_000_000)))
            mpc = RLSMPCController(horizon=5, slew_limit=slew_limit, r_du=R_DU_PARITY)
            mpc.reset()
            prev_u = np.zeros(ACTION_DIM)
            if is_tactical:
                prev_u[1] = TACTICAL_U1_LOCK
                mpc.prev_u[1] = TACTICAL_U1_LOCK
            err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
            tel, ep_ret = None, 0.0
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
                du = np.clip(u_cmd - prev_u, -slew_limit, slew_limit)
                u_app = np.clip(prev_u + du, -1.0, 1.0)
                if is_tactical:
                    u_app[1] = TACTICAL_U1_LOCK
                ntel = plant.step(k, bot, pa, oa, u_app)
                rew = compute_step_reward(ntel, u_app, prev_u, True, True)
                buf_S.append(st); buf_A.append(raw_act); buf_LP.append(logp)
                buf_R.append(rew); buf_V.append(val); buf_D.append(1.0 if k == steps_per_ep - 1 else 0.0)
                prev_u, tel = u_app, ntel; ep_ret += rew
            ep_rets.append(ep_ret)
        S, A, old_lp, R, V, D = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D))
        adv, gae = np.zeros_like(R), 0.0
        for t in reversed(range(len(R))):
            nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
            delta = R[t] + gamma * nv * (1.0 - D[t]) - V[t]
            gae = delta + gamma * lam * (1.0 - D[t]) * gae
            adv[t] = gae
        lr = 2.8e-3 * max(0.25, 1.0 - upd / (num_updates * 1.15))
        policy.ppo_update(S, A, old_lp, adv + V, adv, lr=lr, epochs=6)
        mret = float(np.mean(ep_rets))
        if mret > best_ret:
            best_ret, best_w = mret, policy.clone_weights()
    return mode, seed, best_w, best_ret


def _rollout_fs_50k_ep(args: tuple[dict[str, np.ndarray], int]) -> dict:
    weights, ep_seed = args
    rng = np.random.default_rng(ep_seed)
    policy = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64)
    policy.load_weights(weights)
    plant = ClosedLoopCombatPlant(matches_per_step=8, seed=int(rng.integers(0, 10_000_000)))
    prev_u = np.zeros(ACTION_DIM)
    err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
    hist = [np.zeros(STATE_DIM) for _ in range(4)]
    tel = None
    seg1, seg2 = sample_random_training_segment(rng), sample_random_training_segment(rng)
    sw = int(rng.integers(12, 26))
    S, A, LP, R, V, D = [], [], [], [], [], []
    for k in range(36):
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
        S.append(st); A.append(raw_act); LP.append(logp)
        R.append(rew); V.append(val); D.append(1.0 if k == 35 else 0.0)
        prev_u, tel = u_app, ntel
    return {"S": S, "A": A, "LP": LP, "R": R, "V": V, "D": D, "ep_ret": float(np.sum(R))}


def train_fs_50k_seed(seed: int, ex: ProcessPoolExecutor) -> tuple[dict[str, np.ndarray], float]:
    rng = np.random.default_rng(seed)
    policy = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64, seed=seed)
    gamma, lam = 0.95, 0.92
    num_updates = 116
    best_ret, best_w = -1e9, policy.clone_weights()
    for upd in range(1, num_updates + 1):
        w_cur = policy.clone_weights()
        ep_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(12)]
        results = list(ex.map(_rollout_fs_50k_ep, [(w_cur, s) for s in ep_seeds]))
        buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D, ep_rets = [], [], [], [], [], [], []
        for res in results:
            buf_S.extend(res["S"]); buf_A.extend(res["A"]); buf_LP.extend(res["LP"])
            buf_R.extend(res["R"]); buf_V.extend(res["V"]); buf_D.extend(res["D"])
            ep_rets.append(res["ep_ret"])
        S, A, old_lp, R, V, D = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D))
        adv, gae = np.zeros_like(R), 0.0
        for t in reversed(range(len(R))):
            nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
            delta = R[t] + gamma * nv * (1.0 - D[t]) - V[t]
            gae = delta + gamma * lam * (1.0 - D[t]) * gae
            adv[t] = gae
        lr = 2.2e-3 * max(0.20, 1.0 - upd / (num_updates * 1.15))
        policy.ppo_update(S, A, old_lp, adv + V, adv, lr=lr, epochs=6)
        mret = float(np.mean(ep_rets))
        if mret > best_ret:
            best_ret, best_w = mret, policy.clone_weights()
    return best_w, best_ret


# ---------------------------------------------------------------------------
# 2. Multi-Seed In-Distribution + OOD Extreme Scenarios
# ---------------------------------------------------------------------------

OOD_BOSS = CharacterArchetype(
    name="OOD_TitanBoss", franchise="OOD", role="Boss",
    max_hp=165.0, move_speed=0.075, damage_mult=1.65,
    stamina_regen=0.45, startup_offset=1, guard_break_mult=2.00,
)
OOD_GLASS = CharacterArchetype(
    name="OOD_GlassHyper", franchise="OOD", role="HyperRush",
    max_hp=65.0, move_speed=0.195, damage_mult=1.55,
    stamina_regen=0.95, startup_offset=-2, guard_break_mult=0.85,
)


def _eval_multiseed_in_dist_worker(args: tuple[int, str, dict[str, np.ndarray], list[int]]) -> list[dict]:
    tseed, spec, weights, eval_seeds = args
    rows = []
    for eseed in eval_seeds:
        for sc_idx, sc in enumerate(make_all_scenarios()):
            if spec == "Proposed_4.9k":
                pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
                pol.load_weights(weights)
                ctrl = ControlGuidedResidualPPOController(
                    pol, residual_scale=0.28, slew_limit=0.25, r_du=R_DU_PARITY,
                    use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True,
                )
            elif spec == "Proposed_Tactical_Retrained":
                pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
                pol.load_weights(weights)
                inner = ControlGuidedResidualPPOController(
                    pol, residual_scale=0.28, slew_limit=0.25, r_du=R_DU_PARITY,
                    use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True,
                )
                ctrl = TacticalOnlyWrapper(inner, "Proposed_Tactical_Retrained")
            elif spec == "FS_PPO_4.9k":
                pol = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64)
                pol.load_weights(weights)
                ctrl = FrameStackedPPOController(pol, stack_len=4, deterministic=True)
            elif spec == "FS_PPO_50.1k":
                pol = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64)
                pol.load_weights(weights)
                ctrl = FrameStackedPPOController(pol, stack_len=4, deterministic=True)
            else:
                raise ValueError(spec)
            ctrl.reset()
            plant = ClosedLoopCombatPlant(matches_per_step=10, seed=10_000 * eseed + 100 * sc_idx)
            rng_c = np.random.default_rng(50_000 * eseed + sc_idx)
            T = sc.total_steps
            w_h, t_h, x_h, r_h = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
            u_h = np.zeros((T, ACTION_DIM))
            tel, prev_u = None, ctrl.prev_u.copy()
            for k in range(T):
                bot, pa, oa = sc.get_step_config(k)
                u = ctrl.act(tel, rng_c)
                tel = plant.step(k, bot, pa, oa, u)
                w_h[k], t_h[k], x_h[k], u_h[k] = tel.win_rate, tel.tension, tel.exploit_dominance, u
                r_h[k] = compute_step_reward(tel, u, prev_u, True, True)
                prev_u = u.copy()
            du = np.linalg.norm(np.diff(u_h, axis=0), axis=1)
            rows.append({
                "train_seed": tseed, "eval_seed": eseed, "scenario": sc.name, "method": spec,
                "win_mae": float(np.mean(np.abs(w_h - TARGET_WIN_RATE))),
                "settling": compute_settling_time(w_h, sc.disturbance_steps),
                "jitter": float(np.mean(du)), "peak_du": float(np.max(du)),
                "sat_rate": float(np.mean(np.abs(u_h) >= 0.99)),
                "tension": float(np.mean(t_h)), "exploit": float(np.mean(x_h)),
                "return": float(np.sum(r_h)),
            })
    return rows


def _eval_ood_worker(args: tuple[str, int, dict[str, np.ndarray] | None, list[int]]) -> list[dict]:
    """Evaluate OOD1 (Extreme Boss/Glass-Cannon), OOD2 (Live-Patch Actuator Gain/Bias Shift),
    and OOD3 (Per-Match Sliding Window W=5 Zero-Shot) across eval_seeds."""
    spec, tseed, weights, eval_seeds = args

    def build_ctrl():
        if spec == "B1_Static": return StaticController()
        if spec == "B4_MPC_Smooth": return RLSMPCController(horizon=5, slew_limit=0.25, r_du=2.4)
        if spec == "B4_MPC_MultiObj": return MultiObjectiveRLSMPCController(horizon=5, slew_limit=0.25, q_tension=5.0, q_entropy=3.0, r_du=2.4)
        if spec == "Proposed_4.9k":
            pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32); pol.load_weights(weights)
            return ControlGuidedResidualPPOController(pol, residual_scale=0.28, slew_limit=0.25, r_du=2.4, use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True)
        if spec == "FS_PPO_50.1k":
            pol = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64); pol.load_weights(weights)
            return FrameStackedPPOController(pol, stack_len=4, deterministic=True)
        raise ValueError(spec)

    rows = []
    for eseed in eval_seeds:
        # --- OOD1: Extreme Boss & Hyper Glass-Cannon DLC Archetypes (80 steps, M=10) ---
        # k<20: Ryu vs OOD_Boss (extreme player handicap)
        # 20<=k<40: OOD_Boss (Counter) vs Ryu (extreme player advantage)
        # 40<=k<60: OOD_Glass (Rush) vs OOD_Boss
        # 60<=k<80: OOD_Boss (ExploitUCB) vs OOD_Glass
        ctrl = build_ctrl(); ctrl.reset()
        plant = ClosedLoopCombatPlant(matches_per_step=10, seed=300_000 + 1000 * eseed)
        rng_c = np.random.default_rng(400_000 + eseed)
        bots = [
            BalancedTacticalBot(skill_level=0.72),
            DefensiveCounterBot(skill_level=0.90),
            AggressiveRushBot(skill_level=0.88),
            ExploitUCBBot(preferred_exploit=None, exploration_c=0.70),
        ]
        T = 80
        w_h, t_h, x_h, r_h, u_h = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T), np.zeros((T, ACTION_DIM))
        tel, prev_u = None, np.zeros(ACTION_DIM)
        for k in range(T):
            if k < 20: bot, pa, oa = bots[0], ARCHETYPES["SF6_Ryu"], OOD_BOSS
            elif k < 40: bot, pa, oa = bots[1], OOD_BOSS, ARCHETYPES["SF6_Ryu"]
            elif k < 60: bot, pa, oa = bots[2], OOD_GLASS, OOD_BOSS
            else: bot, pa, oa = bots[3], OOD_BOSS, OOD_GLASS
            u = ctrl.act(tel, rng_c)
            tel = plant.step(k, bot, pa, oa, u)
            w_h[k], t_h[k], x_h[k], u_h[k] = tel.win_rate, tel.tension, tel.exploit_dominance, u
            r_h[k] = compute_step_reward(tel, u, prev_u, True, True)
            prev_u = u.copy()
        du = np.linalg.norm(np.diff(u_h, axis=0), axis=1)
        rows.append({
            "ood_regime": "OOD1_ExtremeBossGlass", "method": spec, "train_seed": tseed, "eval_seed": eseed,
            "win_mae": float(np.mean(np.abs(w_h - TARGET_WIN_RATE))),
            "settling": compute_settling_time(w_h, (20, 40, 60)),
            "jitter": float(np.mean(du)), "tension": float(np.mean(t_h)),
            "exploit": float(np.mean(x_h)), "return": float(np.sum(r_h)),
        })

        # --- OOD2: Live-Service Patch Actuator Re-Calibration Shift (80 steps, M=10) ---
        # Simulates a live balance patch that changes opponent engine parameter response:
        # k<25: nominal u; 25<=k<55: patch halves opponent skill/dmg responsiveness + shifts neutral offset (+0.45);
        # k>=55: patch amplifies opponent responsiveness 1.55x + shifts neutral offset (-0.45)
        ctrl = build_ctrl(); ctrl.reset()
        plant = ClosedLoopCombatPlant(matches_per_step=10, seed=500_000 + 1000 * eseed)
        rng_c = np.random.default_rng(600_000 + eseed)
        bot_p = BalancedTacticalBot(skill_level=0.75)
        w_h, t_h, x_h, r_h, u_h = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T), np.zeros((T, ACTION_DIM))
        tel, prev_u = None, np.zeros(ACTION_DIM)
        for k in range(T):
            u = ctrl.act(tel, rng_c)
            if k < 25:
                u_eff = u.copy()
            elif k < 55:
                u_eff = np.clip(0.55 * u + np.array([-0.55, -0.55, -0.35, 0.0]), -1.0, 1.0)
            else:
                u_eff = np.clip(1.45 * u + np.array([+0.55, +0.55, +0.35, 0.0]), -1.0, 1.0)
            tel = plant.step(k, bot_p, ARCHETYPES["SF6_Ryu"], ARCHETYPES["T8_King"], u_eff)
            w_h[k], t_h[k], x_h[k], u_h[k] = tel.win_rate, tel.tension, tel.exploit_dominance, u
            r_h[k] = compute_step_reward(tel, u, prev_u, True, True)
            prev_u = u.copy()
        du = np.linalg.norm(np.diff(u_h, axis=0), axis=1)
        rows.append({
            "ood_regime": "OOD2_LivePatchShift", "method": spec, "train_seed": tseed, "eval_seed": eseed,
            "win_mae": float(np.mean(np.abs(w_h - TARGET_WIN_RATE))),
            "settling": compute_settling_time(w_h, (25, 55)),
            "jitter": float(np.mean(du)), "tension": float(np.mean(t_h)),
            "exploit": float(np.mean(x_h)), "return": float(np.sum(r_h)),
        })

        # --- OOD3: Per-Match Online Update (M_upd=1, Sliding Window W=5) Zero-Shot ---
        # Tests FS-PPO (50.1k) vs Proposed vs 2D/4D MPC on overlapping W=5 telemetry stream!
        W = 5
        total_m, scale_m = 320, 4
        sc_maes, sc_settls, sc_jitts, sc_tens, sc_exps = [], [], [], [], []
        for sc_idx, sc in enumerate(make_all_scenarios()):
            ctrl = build_ctrl(); ctrl.reset()
            sim = CombatSimulator(np.random.default_rng(70_000 * eseed + 100 * sc_idx + W))
            opp_ai = ControllableOpponentAI()
            rng_c = np.random.default_rng(90_000 * eseed + sc_idx)
            buf_w, buf_t, buf_e, buf_x, buf_g, buf_gb, buf_d = (deque(maxlen=W) for _ in range(7))
            eval_q = deque(maxlen=10)
            eval_traj = np.zeros(total_m)
            u_m = np.zeros((total_m, ACTION_DIM))
            t_m, x_m = np.zeros(total_m), np.zeros(total_m)
            tel = None
            for m in range(total_m):
                bot, pa, oa = sc.get_step_config(min(sc.total_steps - 1, m // scale_m))
                u = ctrl.act(tel, rng_c)
                res = sim.run_match(bot, opp_ai, pa, oa, OpponentControlParams.from_vector(u))
                wv = 0.5 if res.draw else (1.0 if res.player_won else 0.0)
                buf_w.append(wv); buf_t.append(res.tension); buf_e.append(res.player_attack_entropy)
                buf_x.append(res.player_exploit_dominance); buf_g.append(res.game_refinement)
                buf_gb.append(res.guard_break_rate); buf_d.append(res.duration_ticks)
                eval_q.append(wv); eval_traj[m] = float(np.mean(eval_q))
                u_m[m], t_m[m], x_m[m] = u, res.tension, res.player_exploit_dominance
                tel = WindowTelemetry(
                    step=m, win_rate=float(np.mean(buf_w)), tension=float(np.mean(buf_t)),
                    entropy=float(np.mean(buf_e)), exploit_dominance=float(np.mean(buf_x)),
                    game_refinement=float(np.mean(buf_g)), guard_break_rate=float(np.mean(buf_gb)),
                    avg_duration=float(np.mean(buf_d)), player_type=bot.name, player_arch=pa.name,
                    franchise=pa.franchise, action_shares=(0.34, 0.33, 0.33),
                )
            d_ms = tuple(d * scale_m for d in sc.disturbance_steps if d * scale_m < total_m - 10)
            sl = []
            for dm in d_ms:
                settled = total_m - dm
                for idx in range(dm, total_m - 8):
                    if np.all(np.abs(eval_traj[idx : idx + 8] - TARGET_WIN_RATE) <= 0.12):
                        settled = idx - dm
                        break
                sl.append(float(settled))
            sc_maes.append(float(np.mean(np.abs(eval_traj[9:] - TARGET_WIN_RATE))))
            sc_settls.append(float(np.mean(sl)) if sl else 0.0)
            sc_jitts.append(float(np.mean(np.linalg.norm(np.diff(u_m, axis=0), axis=1))))
            sc_tens.append(float(np.mean(t_m)))
            sc_exps.append(float(np.mean(x_m)))
        rows.append({
            "ood_regime": "OOD3_SlidingW5_ZeroShot", "method": spec, "train_seed": tseed, "eval_seed": eseed,
            "win_mae": float(np.mean(sc_maes)), "settling": float(np.mean(sc_settls)),
            "jitter": float(np.mean(sc_jitts)), "tension": float(np.mean(sc_tens)),
            "exploit": float(np.mean(sc_exps)), "return": 0.0,
        })
    return rows


# ---------------------------------------------------------------------------
# 3. Exact Multi-Lag ACF (h=1..9) & Slew-Limit Peak-Jump Safety Diagnostics
# ---------------------------------------------------------------------------

def compute_multilag_acf_and_slew_safety(prop_w: dict[str, np.ndarray]) -> dict:
    # A. Multi-lag ACF (lags 1..9) and empirical vs i.i.d. rolling-10 variance ratio for W=1, 5, 10
    acf_out = {}
    for W in (1, 5, 10):
        lag_rhos = {h: [] for h in range(1, 10)}
        var_ratios = []
        for seed in range(10):
            # Evaluate on stationary S1 P2 (Balanced Ryu mirror, 300 matches) so regime shifts don't confound ACF!
            pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32); pol.load_weights(prop_w)
            ctrl = ControlGuidedResidualPPOController(pol, residual_scale=0.28, slew_limit=0.25, r_du=2.4, use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True)
            ctrl.reset()
            sim = CombatSimulator(np.random.default_rng(770_000 + 100 * seed + W))
            opp_ai = ControllableOpponentAI()
            bot = BalancedTacticalBot(skill_level=0.72)
            arch = ARCHETYPES["SF6_Ryu"]
            buf_w, buf_t, buf_e, buf_x, buf_g, buf_gb, buf_d = (deque(maxlen=W) for _ in range(7))
            wins = []
            tel = None
            for m in range(320):
                u = ctrl.act(tel)
                res = sim.run_match(bot, opp_ai, arch, arch, OpponentControlParams.from_vector(u))
                wv = 0.5 if res.draw else (1.0 if res.player_won else 0.0)
                wins.append(wv)
                buf_w.append(wv); buf_t.append(res.tension); buf_e.append(res.player_attack_entropy)
                buf_x.append(res.player_exploit_dominance); buf_g.append(res.game_refinement)
                buf_gb.append(res.guard_break_rate); buf_d.append(res.duration_ticks)
                tel = WindowTelemetry(
                    step=m, win_rate=float(np.mean(buf_w)), tension=float(np.mean(buf_t)),
                    entropy=float(np.mean(buf_e)), exploit_dominance=float(np.mean(buf_x)),
                    game_refinement=float(np.mean(buf_g)), guard_break_rate=float(np.mean(buf_gb)),
                    avg_duration=float(np.mean(buf_d)), player_type=bot.name, player_arch=arch.name,
                    franchise=arch.franchise, action_shares=(0.34, 0.33, 0.33),
                )
            arr = np.asarray(wins[20:])  # steady-state after 20-match warmup
            v0 = float(np.var(arr))
            for h in range(1, 10):
                lag_rhos[h].append(float(np.corrcoef(arr[:-h], arr[h:])[0, 1]))
            r10 = np.convolve(arr, np.ones(10) / 10.0, mode="valid")
            var_ratios.append(float(np.var(r10) / max(1e-9, v0 / 10.0)))
        mean_rhos = {f"rho_{h}": round(float(np.mean(lag_rhos[h])), 4) for h in range(1, 10)}
        weighted_cov_sum = sum((10 - h) * mean_rhos[f"rho_{h}"] for h in range(1, 10))
        acf_out[f"W{W}"] = {
            **mean_rhos,
            "weighted_multilag_sum": round(float(weighted_cov_sum), 4),
            "empirical_var_ratio_vs_iid": round(float(np.mean(var_ratios)), 4),
        }

    # B. Exact peak_du, p95_du, jitter across slew_limit in {0.15, 0.25, 0.40} (beta_0=0.28, kappa=22, 15 seeds)
    slew_safety = {}
    for slew in (0.15, 0.25, 0.40):
        peaks, p95s, jitts, rets = [], [], [], []
        for seed in range(15):
            for sc_idx, sc in enumerate(make_all_scenarios()):
                pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32); pol.load_weights(prop_w)
                ctrl = ControlGuidedResidualPPOController(pol, residual_scale=0.28, slew_limit=slew, r_du=2.4, use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True)
                ctrl.reset()
                plant = ClosedLoopCombatPlant(matches_per_step=10, seed=10_000 * seed + 100 * sc_idx)
                tel, prev_u = None, np.zeros(ACTION_DIM)
                u_h, rews = np.zeros((sc.total_steps, ACTION_DIM)), []
                for k in range(sc.total_steps):
                    bot, pa, oa = sc.get_step_config(k)
                    u = ctrl.act(tel)
                    tel = plant.step(k, bot, pa, oa, u)
                    u_h[k] = u
                    rews.append(compute_step_reward(tel, u, prev_u, True, True))
                    prev_u = u.copy()
                du = np.linalg.norm(np.diff(u_h, axis=0), axis=1)
                peaks.append(float(np.max(du))); p95s.append(float(np.percentile(du, 95)))
                jitts.append(float(np.mean(du))); rets.append(float(np.sum(rews)))
        slew_safety[f"slew_{slew:.2f}"] = {
            "hard_cap_2slew": round(2.0 * slew, 2),
            "mean_peak_du": round(float(np.mean(peaks)), 4),
            "mean_p95_du": round(float(np.mean(p95s)), 4),
            "mean_jitter": round(float(np.mean(jitts)), 4),
            "mean_return": round(float(np.mean(rets)), 2),
        }
    return {"multilag_acf_stationary": acf_out, "slew_safety_tradeoff": slew_safety}


def main() -> None:
    t0 = time.perf_counter()
    data_dir = ROOT / "data"
    res_dir = ROOT / "results"

    # Step 1: Train 5 independent seeds for Proposed (4.86k), Tactical_Retrained (4.86k), FS-PPO (4.86k)
    print("=== Round 1 Step 1: Training 5 Independent Seeds (Proposed 4.9k, Tactical_Retrained 4.9k, FS-PPO 4.9k) ===", flush=True)
    jobs_4k = [(m, s) for m in ("proposed_4.9k", "proposed_tactical_retrained", "framestack_4.9k") for s in TRAIN_SEEDS]
    ms_weights: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for mode, seed, w, bret in ex.map(train_single_4k_job, jobs_4k):
            ms_weights.setdefault(mode, {})[seed] = w
            print(f"  Trained {mode:<28} seed={seed} -> best_train_ret={bret:+.2f}", flush=True)

    # Step 2: Train 5 independent seeds for FS-PPO (50.1k steps = 10.3x budget!)
    print("\n=== Round 1 Step 2: Training 5 Independent Seeds for FS-PPO (50.1k steps = 10.3x budget) ===", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        for seed in TRAIN_SEEDS:
            ts = time.perf_counter()
            w, bret = train_fs_50k_seed(seed, ex)
            ms_weights.setdefault("framestack_50.1k", {})[seed] = w
            print(f"  Trained framestack_50.1k seed={seed} in {time.perf_counter()-ts:.1f}s -> best_train_ret={bret:+.2f}", flush=True)

    # Save all 5-seed checkpoints cleanly!
    flat_ms = {f"{m}__s{s}__{k}": v for m, sd in ms_weights.items() for s, wd in sd.items() for k, v in wd.items()}
    np.savez(data_dir / "multiseed_5x_policies.npz", **flat_ms)

    # Step 3: Evaluate all 5 training seeds x 20 paired eval seeds In-Distribution (12 workers)
    print("\n=== Round 1 Step 3: Evaluating 5 Train Seeds x 20 Eval Seeds In-Distribution ===", flush=True)
    eval_seeds_20 = list(range(20))
    id_tasks = []
    for s in TRAIN_SEEDS:
        id_tasks.append((s, "Proposed_4.9k", ms_weights["proposed_4.9k"][s], eval_seeds_20))
        id_tasks.append((s, "Proposed_Tactical_Retrained", ms_weights["proposed_tactical_retrained"][s], eval_seeds_20))
        id_tasks.append((s, "FS_PPO_4.9k", ms_weights["framestack_4.9k"][s], eval_seeds_20))
        id_tasks.append((s, "FS_PPO_50.1k", ms_weights["framestack_50.1k"][s], eval_seeds_20))
    id_rows = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for r in ex.map(_eval_multiseed_in_dist_worker, id_tasks):
            id_rows.extend(r)
    id_df = pd.DataFrame(id_rows)
    id_df.to_csv(data_dir / "round1_multiseed_indist.csv", index=False)

    # Aggregate at training-seed level (N=5 independent training runs!)
    per_tseed = id_df.groupby(["method", "train_seed"], as_index=False)[["win_mae", "settling", "jitter", "sat_rate", "tension", "exploit", "return"]].mean()
    print("\n--- 5-TRAINING-SEED IN-DISTRIBUTION SUMMARY (Mean ± Inter-Training-Seed SD; Worst Seed) ---", flush=True)
    id_summary = {}
    for m, grp in per_tseed.groupby("method"):
        id_summary[m] = {
            c: {"mean": round(float(grp[c].mean()), 4), "train_seed_sd": round(float(grp[c].std(ddof=1)), 4), "worst": round(float(grp[c].min() if c in ("return", "tension") else grp[c].max()), 4)}
            for c in ["win_mae", "settling", "jitter", "sat_rate", "tension", "exploit", "return"]
        }
        r = id_summary[m]
        print(
            f"  {m:<28} | MAE {r['win_mae']['mean']:.3f}±{r['win_mae']['train_seed_sd']:.3f} | "
            f"Jitt {r['jitter']['mean']:.3f}±{r['jitter']['train_seed_sd']:.3f} | "
            f"Tens {r['tension']['mean']:.3f}±{r['tension']['train_seed_sd']:.3f} | "
            f"Ret {r['return']['mean']:+6.2f}±{r['return']['train_seed_sd']:.2f} (worst {r['return']['worst']:+6.2f})",
            flush=True,
        )

    # Step 4: Evaluate OOD1, OOD2, OOD3 (5 train seeds x 15 paired eval seeds!)
    print("\n=== Round 1 Step 4: Evaluating OOD Extreme Regimes (Boss/Glass, Live-Patch Shift, W=5 Zero-Shot) ===", flush=True)
    eval_seeds_15 = list(range(15))
    ood_tasks = [
        ("B1_Static", 0, None, eval_seeds_15),
        ("B4_MPC_Smooth", 0, None, eval_seeds_15),
        ("B4_MPC_MultiObj", 0, None, eval_seeds_15),
    ]
    for s in TRAIN_SEEDS:
        ood_tasks.append(("Proposed_4.9k", s, ms_weights["proposed_4.9k"][s], eval_seeds_15))
        ood_tasks.append(("FS_PPO_50.1k", s, ms_weights["framestack_50.1k"][s], eval_seeds_15))
    ood_rows = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for r in ex.map(_eval_ood_worker, ood_tasks):
            ood_rows.extend(r)
    ood_df = pd.DataFrame(ood_rows)
    ood_df.to_csv(data_dir / "round1_ood_benchmark.csv", index=False)

    print("\n--- OOD GENERALIZATION SUMMARY (5 Train Seeds x 15 Eval Seeds) ---", flush=True)
    print(ood_df.groupby(["ood_regime", "method"])[["win_mae", "settling", "jitter", "tension", "exploit", "return"]].mean().round(4).to_string(), flush=True)

    # Step 5: Multi-lag ACF (h=1..9) & Slew-limit peak_du safety tradeoff
    print("\n=== Round 1 Step 5: Computing Multi-Lag ACF (h=1..9) & Slew Peak-Jump Safety Tradeoff ===", flush=True)
    npz_v4 = np.load(data_dir / "trained_policies.npz")
    prop_v4_w = {k.split("__", 1)[1]: npz_v4[k] for k in npz_v4.files if k.startswith("proposed_v4__")}
    acf_safety = compute_multilag_acf_and_slew_safety(prop_v4_w)
    print(json.dumps(acf_safety, indent=2), flush=True)

    # Build OOD summary JSON with paired Wilcoxon tests (eval-seed averaged across 5 train seeds!)
    ood_summary = {}
    for reg, grp in ood_df.groupby("ood_regime"):
        per_e = grp.groupby(["method", "eval_seed"], as_index=False)[["win_mae", "settling", "jitter", "tension", "exploit", "return"]].mean()
        ood_summary[reg] = {}
        for m, mg in per_e.groupby("method"):
            ood_summary[reg][m] = {c: {"mean": round(float(mg[c].mean()), 4), "sd": round(float(mg[c].std(ddof=1)), 4)} for c in ["win_mae", "settling", "jitter", "tension", "exploit", "return"]}
        # Paired p-value: Proposed vs FS_PPO_50.1k and vs B4_MPC_MultiObj
        p_df = per_e[per_e["method"] == "Proposed_4.9k"].sort_values("eval_seed")
        for oth in ("FS_PPO_50.1k", "B4_MPC_MultiObj", "B4_MPC_Smooth"):
            o_df = per_e[per_e["method"] == oth].sort_values("eval_seed")
            ood_summary[reg][f"p_Proposed_vs_{oth}"] = {
                c: float(stats.wilcoxon(p_df[c], o_df[c], zero_method="wilcox").pvalue)
                for c in ["win_mae", "jitter", "tension", "return"] if not np.allclose(p_df[c], o_df[c])
            }

    out = {
        "train_seeds": TRAIN_SEEDS,
        "in_dist_5_train_seeds": id_summary,
        "ood_benchmark": ood_summary,
        **acf_safety,
    }
    (res_dir / "round1_fortification_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nROUND 1 FORTIFICATION COMPLETE in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
