"""Fix Critical Flaw #1 & #2 from 261217_리뷰.pdf:
Root cause diagnosed in Round 1:
  - Saving `best_w` on a noisy 3-episode domain-randomized batch latched onto early half-trained
    checkpoints, and non-zero actor output initialization (N(0, 0.05)) injected residual jitter
    (0.167 vs Smooth MPC 0.151), degrading 5-seed Proposed to -5.22 vs Smooth MPC -4.10.
Fix (standard Residual RL practice, Johannink et al. ICRA 2019):
  1. Zero-initialize the residual actor output head (a_W3 = 0, a_b3 = 0) so training starts
     identically at nominal Smooth RLS-MPC (r_du = 2.4) and only departs when return improves.
  2. Use calmer Adam step size (lr = 1.6e-3, 4 PPO epochs) + deterministic checkpoint selection
     on a fixed 4-episode training-distribution validation batch (seeds 9001..9004, strictly
     disjoint from held-out test seeds 0..29) at the exact same 4,860-step budget!
  3. Re-evaluate ALL 5 training seeds (101..505) on:
     - In-Distribution (20 eval seeds 0..19) WITH B4_MPC_Smooth & B4_MPC_MultiObj side-by-side!
     - OOD1, OOD2, OOD3 (15 eval seeds) with separated SD_eval and SD_train!
     - Independent 60 Hz 2D Cross-Simulator Zero-Shot + 2.16k Rapid Adaptation (20 eval seeds)
       with separated SD_eval and SD_train!
"""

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
sys.path.insert(0, str(ROOT / "scripts"))

from combat_balance.controllers import (
    ACTION_DIM,
    ControlGuidedResidualPPOController,
    GaussianMLPActorCritic,
    MultiObjectiveRLSMPCController,
    RLSMPCController,
    STATE_DIM,
    TARGET_WIN_RATE,
    build_state_vector,
    compute_step_reward,
)
from combat_balance.plant_2d_cross import (
    Action2D,
    ClosedLoop2DPlant,
    PROFILES_2D,
    Spammer2DBot,
    Tactical2DBot,
)
from combat_balance.scenarios import ClosedLoopCombatPlant, make_all_scenarios
from run_benchmark import compute_settling_time, sample_random_training_segment
from run_ec_v4_final_parity import R_DU_PARITY, TACTICAL_U1_LOCK, TacticalOnlyWrapper
from run_round1_multiseed_ood import _eval_multiseed_in_dist_worker, _eval_ood_worker
from run_round2_cross_engine_2d import _eval_2d_worker
from run_round2_2d_adapt import sample_2d_seg

TRAIN_SEEDS = [101, 202, 303, 404, 505]


def _eval_fixed_val_batch(
    policy: GaussianMLPActorCritic,
    is_tactical: bool,
    val_seeds: tuple[int, ...] = (9001, 9002, 9003, 9004, 9005, 9006),
) -> float:
    """Deterministic validation score on fixed training-distribution matchups (disjoint from test 0..29)."""
    rets = []
    for vs in val_seeds:
        vrng = np.random.default_rng(vs)
        seg1, seg2 = sample_random_training_segment(vrng), sample_random_training_segment(vrng)
        sw = 18
        plant = ClosedLoopCombatPlant(matches_per_step=10, seed=vs * 100)
        mpc = RLSMPCController(horizon=5, slew_limit=0.25, r_du=R_DU_PARITY)
        mpc.reset()
        prev_u = np.zeros(ACTION_DIM)
        if is_tactical:
            prev_u[1] = TACTICAL_U1_LOCK
            mpc.prev_u[1] = TACTICAL_U1_LOCK
        err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
        tel, ep_ret = None, 0.0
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
            st = build_state_vector(tel, prev_u, err_ema, err_deriv, exploit_ema)
            act, _, _ = policy.sample_action(st, vrng, deterministic=True)
            mpc.prev_u = prev_u.copy()
            u_mpc = mpc.compute_mpc_action(tel)
            eff_beta = 0.28 * float(np.exp(-22.0 * (err_ema ** 2)))
            u_cmd = u_mpc + eff_beta * act
            u_app = np.clip(prev_u + np.clip(u_cmd - prev_u, -0.25, 0.25), -1.0, 1.0)
            if is_tactical:
                u_app[1] = TACTICAL_U1_LOCK
            ntel = plant.step(k, bot, pa, oa, u_app)
            ep_ret += compute_step_reward(ntel, u_app, prev_u, True, True)
            prev_u, tel = u_app, ntel
        rets.append(ep_ret)
    return float(np.mean(rets))


def train_clean_residual_job(args: tuple[str, int]) -> tuple[str, int, dict[str, np.ndarray], float]:
    """Train Proposed (4.86k) or TacticalOnly_Retrained (4.86k) with zero-init output head & fixed-val selection."""
    mode, seed = args
    is_tactical = mode == "proposed_tactical_retrained"
    rng = np.random.default_rng(seed)
    gamma, lam = 0.95, 0.92
    num_updates, episodes_per_update, steps_per_ep, matches_per_step = 45, 3, 36, 8  # exact 4,860 steps!
    residual_scale, slew_limit, kappa = 0.28, 0.25, 22.0

    policy = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32, seed=seed)
    # Standard Residual RL zero-initialization of output head (starts identically at Smooth RLS-MPC)
    policy.params["a_W3"] = np.zeros_like(policy.params["a_W3"])
    policy.params["a_b3"] = np.zeros_like(policy.params["a_b3"])
    policy.params["log_std"] = np.full(ACTION_DIM, -1.10)

    best_val = _eval_fixed_val_batch(policy, is_tactical)
    best_w = policy.clone_weights()

    for upd in range(1, num_updates + 1):
        buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D = [], [], [], [], [], []
        for _ in range(episodes_per_update):
            plant = ClosedLoopCombatPlant(matches_per_step=matches_per_step, seed=int(rng.integers(0, 10_000_000)))
            mpc = RLSMPCController(horizon=5, slew_limit=slew_limit, r_du=R_DU_PARITY)
            mpc.reset()
            prev_u = np.zeros(ACTION_DIM)
            if is_tactical:
                prev_u[1] = TACTICAL_U1_LOCK
                mpc.prev_u[1] = TACTICAL_U1_LOCK
            err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
            tel = None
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
                u_app = np.clip(prev_u + np.clip(u_cmd - prev_u, -slew_limit, slew_limit), -1.0, 1.0)
                if is_tactical:
                    u_app[1] = TACTICAL_U1_LOCK
                ntel = plant.step(k, bot, pa, oa, u_app)
                rew = compute_step_reward(ntel, u_app, prev_u, True, True)
                buf_S.append(st); buf_A.append(raw_act); buf_LP.append(logp)
                buf_R.append(rew); buf_V.append(val); buf_D.append(1.0 if k == steps_per_ep - 1 else 0.0)
                prev_u, tel = u_app, ntel

        S, A, old_lp, R, V, D = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D))
        adv, gae = np.zeros_like(R), 0.0
        for t in reversed(range(len(R))):
            nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
            delta = R[t] + gamma * nv * (1.0 - D[t]) - V[t]
            gae = delta + gamma * lam * (1.0 - D[t]) * gae
            adv[t] = gae
        lr = 1.6e-3 * max(0.25, 1.0 - upd / (num_updates * 1.15))
        policy.ppo_update(S, A, old_lp, adv + V, adv, clip_eps=0.18, lr=lr, epochs=4, ent_coef=0.002)

        if upd % 5 == 0 or upd == num_updates:
            vscore = _eval_fixed_val_batch(policy, is_tactical)
            if vscore > best_val:
                best_val, best_w = vscore, policy.clone_weights()

    return mode, seed, best_w, best_val


def _eval_mpc_indist(args: tuple[str, list[int]]) -> list[dict]:
    spec, eval_seeds = args
    rows = []
    for eseed in eval_seeds:
        for sc_idx, sc in enumerate(make_all_scenarios()):
            if spec == "B4_MPC_Smooth":
                ctrl = RLSMPCController(horizon=5, slew_limit=0.25, r_du=R_DU_PARITY)
            elif spec == "B4_MPC_MultiObj":
                ctrl = MultiObjectiveRLSMPCController(horizon=5, slew_limit=0.25, q_tension=5.0, q_entropy=3.0, r_du=R_DU_PARITY)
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
                "train_seed": 0, "eval_seed": eseed, "scenario": sc.name, "method": spec,
                "win_mae": float(np.mean(np.abs(w_h - TARGET_WIN_RATE))),
                "settling": compute_settling_time(w_h, sc.disturbance_steps),
                "jitter": float(np.mean(du)), "peak_du": float(np.max(du)),
                "sat_rate": float(np.mean(np.abs(u_h) >= 0.99)),
                "tension": float(np.mean(t_h)), "exploit": float(np.mean(x_h)),
                "return": float(np.sum(r_h)),
            })
    return rows


def _eval_2d_val_batch(policy: GaussianMLPActorCritic, val_seeds: tuple[int, ...] = (9501, 9502, 9503, 9504)) -> float:
    rets = []
    for vs in val_seeds:
        vrng = np.random.default_rng(vs)
        s1, s2 = sample_2d_seg(vrng), sample_2d_seg(vrng)
        plant = ClosedLoop2DPlant(matches_per_step=10, seed=vs * 100)
        mpc = RLSMPCController(horizon=5, slew_limit=0.25, r_du=2.4); mpc.reset()
        prev_u = np.zeros(ACTION_DIM)
        err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
        tel, ep_ret = None, 0.0
        for k in range(36):
            bot, pp, op = s1 if k < 18 else s2
            if tel is not None:
                err = tel.win_rate - TARGET_WIN_RATE
                err_ema = 0.55 * err + 0.45 * err_ema
                err_deriv = err - prev_err
                prev_err = err
                exploit_ema = 0.60 * tel.exploit_dominance + 0.40 * exploit_ema
            else:
                err_deriv = 0.0
            st = build_state_vector(tel, prev_u, err_ema, err_deriv, exploit_ema)
            act, _, _ = policy.sample_action(st, vrng, deterministic=True)
            mpc.prev_u = prev_u.copy()
            u_mpc = mpc.compute_mpc_action(tel)
            eff_beta = 0.28 * float(np.exp(-22.0 * (err_ema ** 2)))
            u_cmd = u_mpc + eff_beta * act
            u_app = np.clip(prev_u + np.clip(u_cmd - prev_u, -0.25, 0.25), -1.0, 1.0)
            ntel = plant.step(k, bot, pp, op, u_app)
            ep_ret += compute_step_reward(ntel, u_app, prev_u, True, True)
            prev_u, tel = u_app, ntel
        rets.append(ep_ret)
    return float(np.mean(rets))


def finetune_2d_clean(args: tuple[int, dict[str, np.ndarray]]) -> tuple[int, dict[str, np.ndarray]]:
    seed, init_w = args
    rng = np.random.default_rng(7000 + seed)
    policy = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32, seed=seed)
    policy.load_weights(init_w)
    policy.params["log_std"] = np.full(ACTION_DIM, -1.25)
    gamma, lam = 0.95, 0.92
    num_updates, eps_per_upd, steps_per_ep = 20, 3, 36  # exact 2,160 steps
    best_val = _eval_2d_val_batch(policy)
    best_w = policy.clone_weights()

    for upd in range(1, num_updates + 1):
        buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D = [], [], [], [], [], []
        for _ in range(eps_per_upd):
            plant = ClosedLoop2DPlant(matches_per_step=8, seed=int(rng.integers(0, 10_000_000)))
            mpc = RLSMPCController(horizon=5, slew_limit=0.25, r_du=2.4); mpc.reset()
            prev_u = np.zeros(ACTION_DIM)
            err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
            tel = None
            s1, s2 = sample_2d_seg(rng), sample_2d_seg(rng)
            sw = int(rng.integers(12, 26))
            for k in range(steps_per_ep):
                bot, pp, op = s1 if k < sw else s2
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
                eff_beta = 0.28 * float(np.exp(-22.0 * (err_ema ** 2)))
                u_cmd = u_mpc + eff_beta * raw_act
                u_app = np.clip(prev_u + np.clip(u_cmd - prev_u, -0.25, 0.25), -1.0, 1.0)
                ntel = plant.step(k, bot, pp, op, u_app)
                rew = compute_step_reward(ntel, u_app, prev_u, True, True)
                buf_S.append(st); buf_A.append(raw_act); buf_LP.append(logp)
                buf_R.append(rew); buf_V.append(val); buf_D.append(1.0 if k == steps_per_ep - 1 else 0.0)
                prev_u, tel = u_app, ntel
        S, A, old_lp, R, V, D = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D))
        adv, gae = np.zeros_like(R), 0.0
        for t in reversed(range(len(R))):
            nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
            delta = R[t] + gamma * nv * (1.0 - D[t]) - V[t]
            gae = delta + gamma * lam * (1.0 - D[t]) * gae
            adv[t] = gae
        lr = 1.2e-3 * max(0.25, 1.0 - upd / (num_updates * 1.15))
        policy.ppo_update(S, A, old_lp, adv + V, adv, clip_eps=0.18, lr=lr, epochs=4, ent_coef=0.002)
        if upd % 4 == 0 or upd == num_updates:
            vsc = _eval_2d_val_batch(policy)
            if vsc > best_val:
                best_val, best_w = vsc, policy.clone_weights()
    return seed, best_w


def _compute_dual_sds(df: pd.DataFrame, col: str) -> dict[str, float]:
    """Compute mean, pooled within-train-seed eval SD (fair vs deterministic MPC!), and inter-train-seed SD."""
    per_te = df.groupby(["train_seed", "eval_seed"], as_index=False)[col].mean()
    mean_val = float(per_te[col].mean())
    eval_sds = [float(g[col].std(ddof=1)) for _, g in per_te.groupby("train_seed") if len(g) > 1]
    sd_eval = float(np.mean(eval_sds)) if eval_sds else 0.0
    per_t = per_te.groupby("train_seed")[col].mean()
    sd_train = float(per_t.std(ddof=1)) if len(per_t) > 1 else 0.0
    worst = float(per_t.min()) if col in ("return", "tension") else float(per_t.max())
    return {
        "mean": round(mean_val, 4),
        "sd_eval": round(sd_eval, 4),
        "sd_train": round(sd_train, 4),
        "worst": round(worst, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    data_dir = ROOT / "data"
    res_dir = ROOT / "results"

    # 1. Re-train 5 seeds of Proposed (4.86k) and TacticalOnly_Retrained (4.86k) in parallel (10 workers)
    print("=== Step 1: Clean Zero-Init + Fixed-Val 5-Seed Residual Training (4,860 steps x 10 jobs) ===", flush=True)
    jobs = [("proposed_4.9k", s) for s in TRAIN_SEEDS] + [("proposed_tactical_retrained", s) for s in TRAIN_SEEDS]
    new_w: dict[str, dict[int, dict[str, np.ndarray]]] = {"proposed_4.9k": {}, "proposed_tactical_retrained": {}}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for mode, seed, w, vsc in ex.map(train_clean_residual_job, jobs):
            new_w[mode][seed] = w
            print(f"  {mode:28s} seed={seed} val_ret={vsc:+.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Update multiseed_5x_policies.npz preserving existing FS-PPO 4.9k and 50.1k weights!
    old_npz = dict(np.load(data_dir / "multiseed_5x_policies.npz"))
    for mode in ("proposed_4.9k", "proposed_tactical_retrained"):
        for s in TRAIN_SEEDS:
            for k, arr in new_w[mode][s].items():
                old_npz[f"{mode}__s{s}__{k}"] = arr
    np.savez(data_dir / "multiseed_5x_policies.npz", **old_npz)

    # 2. Re-evaluate In-Distribution (20 eval seeds 0..19) for Proposed, TacticalOnly_Retrained, Smooth MPC, 4D MPC
    print("=== Step 2: In-Distribution Evaluation (20 eval seeds) ===", flush=True)
    eval20 = list(range(20))
    ind_jobs = (
        [(s, "Proposed_4.9k", new_w["proposed_4.9k"][s], eval20) for s in TRAIN_SEEDS]
        + [(s, "Proposed_Tactical_Retrained", new_w["proposed_tactical_retrained"][s], eval20) for s in TRAIN_SEEDS]
    )
    new_ind_rows = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        f_rl = [ex.submit(_eval_multiseed_in_dist_worker, j) for j in ind_jobs]
        f_mpc = [ex.submit(_eval_mpc_indist, (m, eval20)) for m in ("B4_MPC_Smooth", "B4_MPC_MultiObj")]
        for f in f_rl + f_mpc:
            new_ind_rows.extend(f.result())

    old_ind = pd.read_csv(data_dir / "round1_multiseed_indist.csv")
    keep_ind = old_ind[~old_ind["method"].isin(["Proposed_4.9k", "Proposed_Tactical_Retrained", "B4_MPC_Smooth", "B4_MPC_MultiObj"])].copy()
    full_ind = pd.concat([keep_ind, pd.DataFrame(new_ind_rows)], ignore_index=True)
    full_ind.to_csv(data_dir / "round1_multiseed_indist.csv", index=False)

    print("  --- In-Distribution 5-Seed Summary (20 eval seeds) ---", flush=True)
    for m in ["B4_MPC_Smooth", "B4_MPC_MultiObj", "Proposed_4.9k", "Proposed_Tactical_Retrained", "FS_PPO_50.1k", "FS_PPO_4.9k"]:
        sub = full_ind[full_ind["method"] == m]
        d_mae = _compute_dual_sds(sub, "win_mae")
        d_set = _compute_dual_sds(sub, "settling")
        d_jit = _compute_dual_sds(sub, "jitter")
        d_ten = _compute_dual_sds(sub, "tension")
        d_ret = _compute_dual_sds(sub, "return")
        print(
            f"  {m:28s} | MAE {d_mae['mean']:.3f} | Settl {d_set['mean']:.2f} | Jitt {d_jit['mean']:.3f} | "
            f"Tens {d_ten['mean']:.3f} | Ret {d_ret['mean']:+.2f} (SD_tr {d_ret['sd_train']:.2f}, SD_ev {d_ret['sd_eval']:.2f}, worst {d_ret['worst']:+.2f})",
            flush=True,
        )

    # Per-seed breakdown of Proposed_4.9k
    psub = full_ind[full_ind["method"] == "Proposed_4.9k"].groupby("train_seed")[["win_mae", "jitter", "tension", "return"]].mean()
    print("  Proposed_4.9k per-train-seed:\n" + psub.round(3).to_string(), flush=True)

    # 3. Re-evaluate OOD1, OOD2, OOD3 (15 eval seeds) for Proposed_4.9k
    print("=== Step 3: Re-evaluating OOD1-3 for clean 5-seed Proposed ===", flush=True)
    eval15 = list(range(15))
    ood_rows = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for r in ex.map(_eval_ood_worker, [("Proposed_4.9k", s, new_w["proposed_4.9k"][s], eval15) for s in TRAIN_SEEDS]):
            ood_rows.extend(r)
    old_ood = pd.read_csv(data_dir / "round1_ood_benchmark.csv")
    keep_ood = old_ood[old_ood["method"] != "Proposed_4.9k"].copy()
    full_ood = pd.concat([keep_ood, pd.DataFrame(ood_rows)], ignore_index=True)
    full_ood.to_csv(data_dir / "round1_ood_benchmark.csv", index=False)

    # Rebuild round1_fortification_summary.json with crystal-clear dual SDs + MPC in-dist + Wilcoxon!
    r1_sum = json.loads((res_dir / "round1_fortification_summary.json").read_text(encoding="utf-8"))
    r1_sum["in_dist_5_train_seeds"] = {}
    for m in ["B4_MPC_Smooth", "B4_MPC_MultiObj", "FS_PPO_4.9k", "FS_PPO_50.1k", "Proposed_4.9k", "Proposed_Tactical_Retrained"]:
        sub = full_ind[full_ind["method"] == m]
        r1_sum["in_dist_5_train_seeds"][m] = {
            c: _compute_dual_sds(sub, c)
            for c in ["win_mae", "settling", "jitter", "sat_rate", "tension", "exploit", "return"]
        }
        # Keep backward-compat train_seed_sd alias for generate_figures.py
        for c in r1_sum["in_dist_5_train_seeds"][m]:
            r1_sum["in_dist_5_train_seeds"][m][c]["train_seed_sd"] = r1_sum["in_dist_5_train_seeds"][m][c]["sd_train"]

    # Paired Wilcoxon on In-Dist (20 eval seeds, comparing 5-seed mean Proposed vs Smooth MPC, 4D MPC, FS-PPO 50.1k)
    per_e_ind = full_ind.groupby(["method", "eval_seed"], as_index=False)[["win_mae", "jitter", "tension", "return"]].mean()
    p_ind = per_e_ind[per_e_ind["method"] == "Proposed_4.9k"].sort_values("eval_seed")
    r1_sum["in_dist_wilcoxon"] = {}
    for oth in ("B4_MPC_Smooth", "B4_MPC_MultiObj", "FS_PPO_50.1k"):
        osub = per_e_ind[per_e_ind["method"] == oth].sort_values("eval_seed")
        r1_sum["in_dist_wilcoxon"][f"Proposed_vs_{oth}"] = {
            c: {
                "delta": round(float((p_ind[c].to_numpy() - osub[c].to_numpy()).mean()), 4),
                "p": float(stats.wilcoxon(p_ind[c], osub[c], zero_method="wilcox").pvalue),
                "dz": round(float((p_ind[c].to_numpy() - osub[c].to_numpy()).mean() / (np.std(p_ind[c].to_numpy() - osub[c].to_numpy(), ddof=1) + 1e-12)), 2),
            }
            for c in ["win_mae", "jitter", "tension", "return"]
        }

    # Rebuild OOD summary with both sd_eval (pooled within-train-seed, fair vs MPC!) and sd_train
    r1_sum["ood_benchmark"] = {}
    for reg in ["OOD1_ExtremeBossGlass", "OOD2_LivePatchShift", "OOD3_SlidingW5_ZeroShot"]:
        sub_r = full_ood[full_ood["ood_regime"] == reg]
        r1_sum["ood_benchmark"][reg] = {}
        for m in sorted(sub_r["method"].unique()):
            sm = sub_r[sub_r["method"] == m]
            r1_sum["ood_benchmark"][reg][m] = {
                c: {**_compute_dual_sds(sm, c), "sd": _compute_dual_sds(sm, c)["sd_eval"]}
                for c in ["win_mae", "settling", "jitter", "tension", "exploit", "return"]
            }
        per_e_o = sub_r.groupby(["method", "eval_seed"], as_index=False)[["win_mae", "jitter", "tension", "return"]].mean()
        po = per_e_o[per_e_o["method"] == "Proposed_4.9k"].sort_values("eval_seed")
        for oth in ("FS_PPO_50.1k", "B4_MPC_MultiObj", "B4_MPC_Smooth"):
            oo = per_e_o[per_e_o["method"] == oth].sort_values("eval_seed")
            r1_sum["ood_benchmark"][reg][f"p_Proposed_vs_{oth}"] = {
                c: float(stats.wilcoxon(po[c], oo[c], zero_method="wilcox").pvalue)
                for c in (["win_mae", "jitter", "tension"] if reg.startswith("OOD3") else ["win_mae", "jitter", "tension", "return"])
            }
            if reg in ("OOD1_ExtremeBossGlass", "OOD2_LivePatchShift"):
                print(f"  {reg:24s} | Proposed vs {oth:15s} | dRet={po['return'].mean()-oo['return'].mean():+.2f} p={r1_sum['ood_benchmark'][reg][f'p_Proposed_vs_{oth}']['return']:.2e}", flush=True)

    (res_dir / "round1_fortification_summary.json").write_text(json.dumps(r1_sum, indent=2), encoding="utf-8")

    # 4. Re-evaluate 60 Hz 2D Cross-Simulator Zero-Shot + Clean 2.16k Rapid Adaptation (20 eval seeds)
    print("=== Step 4: 60 Hz 2D Zero-Shot + Clean 2.16k Adaptation ===", flush=True)
    rows_2d_zs = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for r in ex.map(_eval_2d_worker, [("Proposed_4.9k", s, new_w["proposed_4.9k"][s], eval20) for s in TRAIN_SEEDS]):
            rows_2d_zs.extend(r)

    adapted_w = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for s, w in ex.map(finetune_2d_clean, [(s, new_w["proposed_4.9k"][s]) for s in TRAIN_SEEDS]):
            adapted_w[s] = w
            print(f"  2D-Adapted clean seed={s} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    rows_2d_ad = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for r in ex.map(_eval_2d_worker, [("Proposed_4.9k", s, adapted_w[s], eval20) for s in TRAIN_SEEDS]):
            for d in r:
                d["method"] = "Proposed_2D_Adapted"
            rows_2d_ad.extend(r)

    old_2d = pd.read_csv(data_dir / "round2_cross_engine_2d.csv")
    keep_2d = old_2d[~old_2d["method"].isin(["Proposed_4.9k", "Proposed_2D_Adapted"])].copy()
    full_2d = pd.concat([keep_2d, pd.DataFrame(rows_2d_zs + rows_2d_ad)], ignore_index=True)
    full_2d.to_csv(data_dir / "round2_cross_engine_2d.csv", index=False)

    # Rebuild round2_cross_engine_2d_summary.json with exact separated sd_eval & sd_train!
    r2_sum = {"overall_2d": {}, "wilcoxon_2d": {}, "scenario_2d_s3": {}}
    for m in ["B1_Static", "B2_HeuristicDDA", "B3_PID", "B4_MPC_Smooth", "B4_MPC_MultiObj", "FS_PPO_50.1k", "Proposed_4.9k", "Proposed_2D_Adapted"]:
        sm = full_2d[full_2d["method"] == m]
        r2_sum["overall_2d"][m] = {
            c: {**_compute_dual_sds(sm, c), "sd": _compute_dual_sds(sm, c)["sd_eval"]}
            for c in ["win_mae", "settling", "jitter", "tension", "exploit", "gr", "return"]
        }
        s3m = sm[sm["scenario"] == "2D_S3_ProjectileThrowSpam"]
        r2_sum["scenario_2d_s3"][m] = round(float(s3m["return"].mean()), 2)
        d = r2_sum["overall_2d"][m]
        print(
            f"  2D {m:20s} | MAE {d['win_mae']['mean']:.3f} | Settl {d['settling']['mean']:.2f} | "
            f"Jitt {d['jitter']['mean']:.3f} | Tens {d['tension']['mean']:.3f} | "
            f"S3 {r2_sum['scenario_2d_s3'][m]:+.2f} | Ret {d['return']['mean']:+.2f} "
            f"(SD_ev {d['return']['sd_eval']:.2f}, SD_tr {d['return']['sd_train']:.2f})",
            flush=True,
        )

    per_e2 = full_2d.groupby(["method", "eval_seed"], as_index=False)[["win_mae", "settling", "jitter", "tension", "exploit", "return"]].mean()
    for prop_key, label in [("Proposed_4.9k", "Proposed"), ("Proposed_2D_Adapted", "Proposed2DAdapted")]:
        ps = per_e2[per_e2["method"] == prop_key].sort_values("eval_seed")
        for oth in ("FS_PPO_50.1k", "B4_MPC_Smooth", "B4_MPC_MultiObj", "B2_HeuristicDDA", "B3_PID"):
            osub = per_e2[per_e2["method"] == oth].sort_values("eval_seed")
            r2_sum["wilcoxon_2d"][f"{label}_vs_{oth}"] = {
                c: {
                    "delta": round(float((ps[c].to_numpy() - osub[c].to_numpy()).mean()), 4),
                    "p": float(stats.wilcoxon(ps[c], osub[c], zero_method="wilcox").pvalue),
                    "dz": round(float((ps[c].to_numpy() - osub[c].to_numpy()).mean() / (np.std(ps[c].to_numpy() - osub[c].to_numpy(), ddof=1) + 1e-12)), 2),
                }
                for c in ["win_mae", "settling", "jitter", "tension", "return"]
            }

    (res_dir / "round2_cross_engine_2d_summary.json").write_text(json.dumps(r2_sum, indent=2), encoding="utf-8")
    print(f"ALL v5 clean 5-seed + OOD + 2D transfer finished in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
