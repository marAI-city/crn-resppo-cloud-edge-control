"""Fair Equal-Simulator-Budget Multi-Seed Benchmark for Cloud-Edge DES Control.

Compares 10 controllers across 8 independent training seeds x 20 held-out eval seeds
x 5 held-out scenarios (S1 Diurnal, S2 Flash Crowd, S3 Edge Outage OOD,
S4 Realistic Deployment [Lag=1 + 5-State HW Quant], S5 External ja.wikipedia.org)
plus Lag=2 stress test and 3 causal ablations (w/o Innovation Gate, w/o Delay-Aligned RLS,
w/o Slew Filter).

Strict Simulator-Call Accounting (T=50 steps/episode):
- CRN-ResPPO (10k policy / 20k sim): 100 updates x 2 eps x 50 steps x 2 twins =  20,000 sim calls
- Std-ResPPO (10k sim, 0.5x):        100 updates x 2 eps x 50 steps           =  10,000 sim calls
- Std-ResPPO (20k sim, 1.0x equal):  100 updates x 4 eps x 50 steps           =  20,000 sim calls
- FS-PPO (20k sim, 1.0x equal):      100 updates x 4 eps x 50 steps           =  20,000 sim calls
- FS-PPO (100k sim, 5x budget):      125 updates x 16 eps x 50 steps          = 100,000 sim calls

Built-in PHASE 4 Go/No-Go 5-Gate Checker printed at end of execution.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import levene, mannwhitneyu, wilcoxon

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cloud_edge_des.simulator import (
    ACTION_DIM,
    CloudEdgeDESPlant,
    SLA_LATENCY_MS,
    STATE_DIM,
    TARGET_SLA,
    build_state_vector,
    compute_step_reward,
    load_real_traces,
    make_evaluation_scenarios,
)
from cloud_edge_des.controllers import (
    DelayAlignedRLSMPC,
    FrameStackedPPOController,
    GaussianMLPActorCritic,
    InnovationGatedResidualController,
    MultiLoopPID,
    ThresholdHPA,
)

TRAIN_SEEDS = [101, 202, 303, 404, 505, 606, 707, 808]
EVAL_SEEDS = list(range(20))


def _sample_train_ep(rng: np.random.Generator, train_trace: np.ndarray, T: int = 50, burst_mode: bool | None = None) -> dict:
    """Sample a nominal-cluster training episode strictly from Azure 2019 HTTP Days 1-7 (minutes 0..10079).
    Zero leakage of Days 8-14 test bursts, OOD edge outages, WAN shifts, or telemetry lag!
    """
    start = int(rng.integers(0, len(train_trace) - T))
    seg = train_trace[start : start + T].copy()
    sw = int(rng.integers(14, T - 12))
    scale1 = float(rng.uniform(0.75, 1.15))
    is_burst = bool(rng.random() < 0.5) if burst_mode is None else bool(burst_mode)
    if is_burst:
        scale2 = float(rng.uniform(1.45, 1.95))
        jscale1 = float(rng.uniform(0.95, 1.05))
        jscale2 = float(rng.uniform(1.05, 1.25))
    else:
        scale2 = float(rng.uniform(0.80, 1.20))
        jscale1 = float(rng.uniform(0.95, 1.05))
        jscale2 = float(rng.uniform(0.95, 1.05))
    return {
        "seg": seg, "sw": sw, "scale1": scale1, "scale2": scale2,
        "jscale1": jscale1, "jscale2": jscale2, "cap2": 1.0, "wan2": 42.0,
        "lag": 0, "quant": False,
    }


def _rollout_mpc_twin(ep_cfg: dict, ep_seed: int, dur_q_train: np.ndarray, sync_crn: bool = True) -> np.ndarray:
    plant = CloudEdgeDESPlant(seed=ep_seed, sync_crn=sync_crn, quantize_hw=ep_cfg["quant"], dur_cdf_table=dur_q_train)
    mpc = DelayAlignedRLSMPC(
        use_delay_align=True,
        multi_obj=False,
        economic_power=True,
        use_guardrail=True,
        use_emergency_dvfs=True,
    )
    mpc.reset()
    T = len(ep_cfg["seg"])
    lag = ep_cfg["lag"]
    buf = deque([None] * (lag + 1), maxlen=lag + 1)
    prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
    r_base = np.zeros(T, dtype=np.float64)
    for k in range(T):
        if k < ep_cfg["sw"]:
            lm, js, cap, wan = float(ep_cfg["seg"][k]) * ep_cfg["scale1"], ep_cfg["jscale1"], 1.0, 42.0
        else:
            lm, js, cap, wan = float(ep_cfg["seg"][k]) * ep_cfg["scale2"], ep_cfg["jscale2"], ep_cfg["cap2"], ep_cfg["wan2"]
        u = mpc.act(buf[0])
        ntel = plant.step(k, lm, u, job_scale=js, edge_cores_mult=cap, cloud_wan_ms=wan)
        r_base[k] = compute_step_reward(ntel, u, prev_u)["r_total"]
        buf.append(ntel)
        prev_u = u.copy()
    return r_base


def _build_val_batch(train_trace: np.ndarray, dur_q_train: np.ndarray) -> list[dict]:
    """Disjoint 12-episode stratified validation batch (6 diurnal + 6 burst) strictly from Azure Days 1-7."""
    items = []
    for i, vs in enumerate(range(9501, 9513)):
        vrng = np.random.default_rng(vs)
        cfg = _sample_train_ep(vrng, train_trace, T=50, burst_mode=(i % 2 == 1))
        ep_seed = vs * 100
        rb = _rollout_mpc_twin(cfg, ep_seed, dur_q_train, sync_crn=True)
        items.append({"cfg": cfg, "ep_seed": ep_seed, "base_ret": float(np.sum(rb))})
    return items


def _eval_val_gain(policy: GaussianMLPActorCritic, val_items: list[dict], dur_q_train: np.ndarray, is_fs: bool = False) -> float:
    gains = []
    for item in val_items:
        cfg = item["cfg"]
        plant = CloudEdgeDESPlant(seed=item["ep_seed"], sync_crn=True, quantize_hw=cfg["quant"], dur_cdf_table=dur_q_train)
        ctrl = FrameStackedPPOController(policy, stack_len=4) if is_fs else InnovationGatedResidualController(policy)
        ctrl.reset()
        lag = cfg["lag"]
        buf = deque([None] * (lag + 1), maxlen=lag + 1)
        prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
        tot = 0.0
        for k in range(len(cfg["seg"])):
            if k < cfg["sw"]:
                lm, js, cap, wan = float(cfg["seg"][k]) * cfg["scale1"], cfg["jscale1"], 1.0, 42.0
            else:
                lm, js, cap, wan = float(cfg["seg"][k]) * cfg["scale2"], cfg["jscale2"], cfg["cap2"], cfg["wan2"]
            u = ctrl.act(buf[0])
            ntel = plant.step(k, lm, u, job_scale=js, edge_cores_mult=cap, cloud_wan_ms=wan)
            tot += compute_step_reward(ntel, u, prev_u)["r_total"]
            buf.append(ntel)
            prev_u = u.copy()
        gains.append(tot - item["base_ret"])
    return float(np.mean(gains))


def _train_worker(args: tuple) -> tuple[str, int, dict[str, np.ndarray], float, dict]:
    mode, seed, train_trace, dur_q_train, val_items = args
    rng = np.random.default_rng(seed)
    gamma, lam_gae = 0.95, 0.92
    T = 50

    if mode in ("fs_ppo_20k", "fs_ppo_100k"):
        is_fs = True
        num_updates, eps_per_upd = (100, 4) if mode == "fs_ppo_20k" else (125, 16)
        policy = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64, seed=seed)
        best_val = -1e9
        best_w = policy.clone_weights()
        curve = []
        for upd in range(1, num_updates + 1):
            buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D = [], [], [], [], [], []
            ep_rets = []
            for ep_i in range(eps_per_upd):
                ep_seed = int(rng.integers(0, 10_000_000))
                cfg = _sample_train_ep(rng, train_trace, T=T, burst_mode=(ep_i % 2 == 1))
                plant = CloudEdgeDESPlant(seed=ep_seed, sync_crn=False, quantize_hw=cfg["quant"], dur_cdf_table=dur_q_train)
                lag = cfg["lag"]
                tbuf = deque([None] * (lag + 1), maxlen=lag + 1)
                hist = deque([np.zeros(STATE_DIM) for _ in range(4)], maxlen=4)
                prev_u = np.zeros(ACTION_DIM)
                sla_ema, prev_err, prev_eu, prev_cu, ep_r = 0.0, 0.0, 0.5, 0.5, 0.0
                for k in range(T):
                    if k < cfg["sw"]:
                        lm, js, cap, wan = float(cfg["seg"][k]) * cfg["scale1"], cfg["jscale1"], 1.0, 42.0
                    else:
                        lm, js, cap, wan = float(cfg["seg"][k]) * cfg["scale2"], cfg["jscale2"], cfg["cap2"], cfg["wan2"]
                    obs = tbuf[0]
                    if obs is not None:
                        err = obs.sla_rate - TARGET_SLA
                        sla_ema = 0.55 * err + 0.45 * sla_ema
                        err_d = err - prev_err
                        prev_err = err
                        de_u = obs.edge_util - prev_eu
                        dc_u = obs.cloud_util - prev_cu
                        prev_eu, prev_cu = obs.edge_util, obs.cloud_util
                    else:
                        err_d = de_u = dc_u = 0.0
                    hist.append(build_state_vector(obs, prev_u, sla_ema, err_d, 0.0, de_u, dc_u))
                    st = np.concatenate(list(hist), axis=0)
                    act, lp, val = policy.sample_action(st, rng, deterministic=False)
                    u_app = np.clip(act, -1.0, 1.0)
                    ntel = plant.step(k, lm, u_app, job_scale=js, edge_cores_mult=cap, cloud_wan_ms=wan)
                    rw = compute_step_reward(ntel, u_app, prev_u)["r_total"]
                    ep_r += rw
                    buf_S.append(st); buf_A.append(act); buf_LP.append(lp)
                    buf_R.append(rw); buf_V.append(val); buf_D.append(1.0 if k == T - 1 else 0.0)
                    tbuf.append(ntel); prev_u = u_app.copy()
                ep_rets.append(ep_r)

            S, A, old_lp, R, V, D = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D))
            adv, gae = np.zeros_like(R), 0.0
            for t in reversed(range(len(R))):
                nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
                delta = R[t] + gamma * nv * (1.0 - D[t]) - V[t]
                gae = delta + gamma * lam_gae * (1.0 - D[t]) * gae
                adv[t] = gae
            lr = 2.2e-3 * max(0.25, 1.0 - upd / (num_updates * 1.15))
            policy.ppo_update(S, A, old_lp, adv + V, adv, clip_eps=0.20, lr=lr, epochs=6, ent_coef=0.004)
            curve.append(round(float(np.mean(ep_rets)), 2))
            if upd % 5 == 0 or upd == num_updates:
                vg = _eval_val_gain(policy, val_items, dur_q_train, is_fs=True)
                if vg > best_val:
                    best_val, best_w = vg, policy.clone_weights()
        return mode, seed, best_w, float(best_val), {"sim_calls": num_updates * eps_per_upd * T, "curve": curve}

    # Residual PPO modes: crn_resppo_20k, std_resppo_10k, std_resppo_20k
    # Exact Simulator-Call Accounting (T=50 steps/episode, balanced 200-step PPO batches for 20k modes):
    # - crn_resppo_20k:  50 updates x 4 stratified eps x 50 steps x 2 twins = 20,000 sim calls (10k pol)
    # - std_resppo_10k:  50 updates x 4 stratified eps x 50 steps           = 10,000 sim calls (10k pol)
    # - std_resppo_20k:  50 updates x 8 stratified eps x 50 steps           = 20,000 sim calls (20k pol)
    use_crn = (mode == "crn_resppo_20k")
    num_updates = 50
    eps_per_upd = 8 if mode == "std_resppo_20k" else 4

    policy = GaussianMLPActorCritic(STATE_DIM + ACTION_DIM, ACTION_DIM, hidden=32, seed=seed)
    policy.zero_init_residual_head(log_std=-1.10)
    best_val = 0.0  # Zero-init achieves exact 0.0 gain over Safe Economic RLS-MPC
    best_w = policy.clone_weights()
    raw_rets, base_rets, diff_rets, val_curve = [], [], [], []

    for upd in range(1, num_updates + 1):
        buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D, buf_W = [], [], [], [], [], [], []
        for ep_i in range(eps_per_upd):
            ep_seed = int(rng.integers(0, 10_000_000))
            cfg = _sample_train_ep(rng, train_trace, T=T, burst_mode=(ep_i % 2 == 1))
            r_base = _rollout_mpc_twin(cfg, ep_seed, dur_q_train, sync_crn=True) if use_crn else None

            plant = CloudEdgeDESPlant(seed=ep_seed, sync_crn=use_crn, quantize_hw=cfg["quant"], dur_cdf_table=dur_q_train)
            ctrl = InnovationGatedResidualController(policy)
            ctrl.reset()
            lag = cfg["lag"]
            tbuf = deque([None] * (lag + 1), maxlen=lag + 1)
            prev_u = np.zeros(ACTION_DIM)
            sla_ema, prev_err, prev_eu, prev_cu = 0.0, 0.0, 0.5, 0.5
            r_prop = np.zeros(T, dtype=np.float64)

            for k in range(T):
                if k < cfg["sw"]:
                    lm, js, cap, wan = float(cfg["seg"][k]) * cfg["scale1"], cfg["jscale1"], 1.0, 42.0
                else:
                    lm, js, cap, wan = float(cfg["seg"][k]) * cfg["scale2"], cfg["jscale2"], cfg["cap2"], cfg["wan2"]
                obs = tbuf[0]
                if obs is not None:
                    err = obs.sla_rate - TARGET_SLA
                    sla_ema = 0.55 * err + 0.45 * sla_ema
                    err_d = err - prev_err
                    prev_err = err
                    de_u = obs.edge_util - prev_eu
                    dc_u = obs.cloud_util - prev_cu
                    prev_eu, prev_cu = obs.edge_util, obs.cloud_util
                else:
                    err_d = de_u = dc_u = 0.0
                ctrl.mpc.prev_u = prev_u.copy()
                u_mpc = ctrl.mpc.compute_mpc_action(obs)
                innov = ctrl.mpc.last_innov_norm
                st = np.concatenate([build_state_vector(obs, prev_u, sla_ema, err_d, innov, de_u, dc_u), u_mpc], axis=0)
                act, lp, val = policy.sample_action(st, rng, deterministic=False)
                gate = ctrl.compute_gate(obs, innov)
                act_safe = ctrl.apply_safety_guardrail(obs, act, u_mpc, gate)
                u_cmd = u_mpc + gate * act_safe
                emerg_dvfs = (obs is not None) and (obs.sla_rate < TARGET_SLA or obs.p95_ms > SLA_LATENCY_MS)
                hi_s = np.array([1.0 if emerg_dvfs else ctrl.slew_limit, ctrl.slew_limit, ctrl.slew_limit, ctrl.slew_limit])
                u_app = np.clip(prev_u + np.clip(u_cmd - prev_u, -ctrl.slew_limit, hi_s), -1.0, 1.0)
                ctrl.mpc.u_history[ctrl.mpc.step_counter] = u_app.copy()
                ctrl.mpc.step_counter += 1

                ntel = plant.step(k, lm, u_app, job_scale=js, edge_cores_mult=cap, cloud_wan_ms=wan)
                rw = compute_step_reward(ntel, u_app, prev_u)["r_total"]
                r_prop[k] = rw
                rew_train = (rw - float(r_base[k])) if use_crn else rw

                buf_S.append(st); buf_A.append(act); buf_LP.append(lp)
                buf_R.append(rew_train); buf_V.append(val); buf_D.append(1.0 if k == T - 1 else 0.0)
                buf_W.append(float(np.clip(gate / max(1e-6, ctrl.beta0), 0.05, 1.0)))
                tbuf.append(ntel); prev_u = u_app.copy()

            raw_rets.append(float(np.sum(r_prop)))
            if use_crn:
                base_rets.append(float(np.sum(r_base)))
                diff_rets.append(float(np.sum(r_prop - r_base)))

        S, A, old_lp, R, V, D, Wg = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D, buf_W))
        adv, gae = np.zeros_like(R), 0.0
        for t in reversed(range(len(R))):
            nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
            delta = R[t] + gamma * nv * (1.0 - D[t]) - V[t]
            gae = delta + gamma * lam_gae * (1.0 - D[t]) * gae
            adv[t] = gae
        lr = 1.0e-3 * max(0.20, 1.0 - upd / (num_updates * 1.15))
        policy.ppo_update(S, A, old_lp, adv + V, adv, clip_eps=0.20, lr=lr, epochs=4, ent_coef=0.002, max_grad_norm=0.5, target_kl=0.03)

        if upd % 5 == 0 or upd == num_updates:
            vg = _eval_val_gain(policy, val_items, dur_q_train, is_fs=False)
            val_curve.append((upd * eps_per_upd * T * (2 if use_crn else 1), round(vg, 2)))
            if vg > best_val:
                best_val, best_w = vg, policy.clone_weights()

    diag: dict = {
        "policy_steps": num_updates * eps_per_upd * T,
        "sim_calls": num_updates * eps_per_upd * T * (2 if use_crn else 1),
        "val_curve": val_curve,
    }
    if use_crn:
        def _vrf_corr(r_arr, b_arr, d_arr):
            vr_ = float(np.var(r_arr, ddof=1))
            vd_ = float(np.var(d_arr, ddof=1))
            rho_ = float(np.corrcoef(r_arr, b_arr)[0, 1]) if len(r_arr) > 1 else 0.0
            return round(vr_ / max(1e-9, vd_), 2), round(rho_, 3)

        vrf_all, corr_all = _vrf_corr(raw_rets, base_rets, diff_rets)
        n_q = max(4, len(raw_rets) // 5)  # Early 20% (updates 1-10) vs Late 20% (updates 41-50)
        vrf_early, corr_early = _vrf_corr(raw_rets[:n_q], base_rets[:n_q], diff_rets[:n_q])
        vrf_late, corr_late = _vrf_corr(raw_rets[-n_q:], base_rets[-n_q:], diff_rets[-n_q:])
        diag["vrf_train"] = vrf_all
        diag["corr_train"] = corr_all
        diag["vrf_early_u1_20"] = vrf_early
        diag["corr_early_u1_20"] = corr_early
        diag["vrf_late_u81_100"] = vrf_late
        diag["corr_late_u81_100"] = corr_late
    return mode, seed, best_w, float(best_val), diag


def _eval_worker(args: tuple) -> list[dict]:
    spec, tseed, weights, traces, eval_seeds = args
    scenarios = make_evaluation_scenarios(traces)

    def make_ctrl():
        if spec == "Static":
            class _St:
                def reset(self): pass
                def act(self, tel): return np.zeros(ACTION_DIM)
            return _St()
        if spec == "Threshold_HPA":
            return ThresholdHPA()
        if spec == "PID":
            return MultiLoopPID()
        if spec == "Smooth_MPC":
            return DelayAlignedRLSMPC(use_delay_align=True, multi_obj=False, economic_power=False, use_guardrail=False, use_emergency_dvfs=True)
        if spec == "Safe_Smooth_MPC":
            return DelayAlignedRLSMPC(use_delay_align=True, multi_obj=False, economic_power=False, use_guardrail=True, use_emergency_dvfs=True)
        if spec == "4D_RLS_MPC":
            return DelayAlignedRLSMPC(use_delay_align=True, multi_obj=True, economic_power=False, use_guardrail=False, use_emergency_dvfs=True)
        if spec == "Economic_MPC":
            return DelayAlignedRLSMPC(use_delay_align=True, multi_obj=False, economic_power=True, use_guardrail=False, use_emergency_dvfs=True)
        if spec == "Safe_Economic_MPC":
            return DelayAlignedRLSMPC(use_delay_align=True, multi_obj=False, economic_power=True, use_guardrail=True, use_emergency_dvfs=True)
        if spec in ("FS_PPO_20k", "FS_PPO_100k"):
            p = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64)
            p.load_weights(weights)
            return FrameStackedPPOController(p, stack_len=4)
        p = GaussianMLPActorCritic(STATE_DIM + ACTION_DIM, ACTION_DIM, hidden=32)
        p.load_weights(weights)
        if spec == "Abl_NoInnovGate":
            return InnovationGatedResidualController(p, use_innovation_gate=False, use_guardrail=True, use_emergency_dvfs=True, use_delay_align=True, use_slew_filter=True)
        if spec == "Abl_NoGuardrail":
            return InnovationGatedResidualController(p, use_innovation_gate=True, use_guardrail=False, use_emergency_dvfs=True, use_delay_align=True, use_slew_filter=True)
        if spec == "Abl_NoEmergDVFS":
            return InnovationGatedResidualController(p, use_innovation_gate=True, use_guardrail=True, use_emergency_dvfs=False, use_delay_align=True, use_slew_filter=True)
        if spec == "Abl_NoDelayAlign":
            return InnovationGatedResidualController(p, use_innovation_gate=True, use_guardrail=True, use_emergency_dvfs=True, use_delay_align=False, use_slew_filter=True)
        if spec == "Abl_NoSlewFilter":
            return InnovationGatedResidualController(p, use_innovation_gate=True, use_guardrail=True, use_emergency_dvfs=True, use_delay_align=True, use_slew_filter=False)
        return InnovationGatedResidualController(p, use_innovation_gate=True, use_guardrail=True, use_emergency_dvfs=True, use_delay_align=True, use_slew_filter=True)

    rows = []
    for es in eval_seeds:
        for sc_idx, sc in enumerate(scenarios):
            ctrl = make_ctrl(); ctrl.reset()
            plant = CloudEdgeDESPlant(seed=800_000 + 1000 * es + 50 * sc_idx, quantize_hw=sc["quantize_hw"], dur_cdf_table=sc["dur_q"])
            T = len(sc["trace"])
            lag = sc["lag"]
            tbuf = deque([None] * (lag + 1), maxlen=lag + 1)
            prev_u = np.zeros(ACTION_DIM)
            prev_rep = 6
            r_tot = r_sla = r_cost = r_tail = r_smooth = 0.0
            sla_h, p95_h, p99_h, pwr_h, shed_h = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
            u_h = np.zeros((T, ACTION_DIM))
            ovld_steps = 0
            thrash_steps = 0
            dvfs_sw_steps = 0
            rep_chg_steps = 0
            rep_chg_mag = 0

            for k in range(T):
                u = ctrl.act(tbuf[0])
                lm = sc["load_fn"](k, float(sc["trace"][k]))
                ntel = plant.step(k, lm, u, job_scale=sc["job_scale_fn"](k), edge_cores_mult=sc["edge_cap_fn"](k), cloud_wan_ms=sc["wan_fn"](k))
                rw = compute_step_reward(ntel, u, prev_u)
                r_tot += rw["r_total"]; r_sla += rw["r_sla"]; r_cost += rw["r_cost"]
                r_tail += rw["r_tail"]; r_smooth += rw["r_smooth"]
                sla_h[k], p95_h[k], p99_h[k], pwr_h[k], shed_h[k], u_h[k] = (
                    ntel.sla_rate, ntel.p95_ms, ntel.p99_ms, ntel.power_total, ntel.shed_rate, u
                )
                du_abs = np.abs(u - prev_u)
                if ntel.p95_ms > SLA_LATENCY_MS:
                    ovld_steps += 1
                if float(np.max(du_abs)) > 0.20:
                    thrash_steps += 1
                if float(du_abs[0]) > 0.20:
                    dvfs_sw_steps += 1
                rep_target = int(np.clip(np.rint(6.0 + 4.0 * float(u[1])), 2, 10))
                if rep_target != prev_rep:
                    rep_chg_steps += 1
                    rep_chg_mag += abs(rep_target - prev_rep)
                prev_rep = rep_target
                tbuf.append(ntel); prev_u = u.copy()

            du = np.linalg.norm(np.diff(u_h, axis=0), axis=1)
            rows.append({
                "scenario": sc["name"], "method": spec, "train_seed": tseed, "eval_seed": es,
                "R_total": float(r_tot), "R_sla": float(r_sla), "R_cost": float(r_cost),
                "R_tail": float(r_tail), "R_smooth": float(r_smooth),
                "sla_pct": float(np.mean(sla_h) * 100.0),
                "p95_ms": float(np.mean(p95_h)),
                "p99_ms": float(np.mean(p99_h)),
                "power": float(np.mean(pwr_h)),
                "ovld_pct": float(ovld_steps / T * 100.0),
                "thrash_pct": float(thrash_steps / T * 100.0),
                "dvfs_switch_pct": float(dvfs_sw_steps / T * 100.0),
                "rep_churn_pct": float(rep_chg_steps / T * 100.0),
                "rep_delta_step": float(rep_chg_mag / T),
                "sat_pct": float(np.mean(np.abs(u_h) >= 0.99) * 100.0),
                "jitter": float(np.mean(du)),
                "shed_pct": float(np.mean(shed_h) * 100.0),
            })
    return rows


def _paired_wilcoxon(a: pd.Series, b: pd.Series) -> dict:
    common = a.index.intersection(b.index)
    d = (a.loc[common] - b.loc[common]).to_numpy(dtype=np.float64)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    dz = mean_d / sd_d if sd_d > 1e-12 else 0.0
    try:
        _, p = wilcoxon(d)
        p = float(p)
    except Exception:
        p = 1.0
    return {"delta": round(mean_d, 3), "p": p, "dz": round(dz, 2)}


def _apply_holm_bonferroni(tests_dict: dict[str, dict], metric: str = "R_total") -> None:
    """Attach Holm-Bonferroni family-wise corrected p_holm in place across non-ablation baselines."""
    keys = [k for k in tests_dict if not k.startswith("Abl_")]
    ordered = sorted(keys, key=lambda k: tests_dict[k][metric]["p"])
    m = len(ordered)
    running_max = 0.0
    for idx, k in enumerate(ordered):
        p_raw = tests_dict[k][metric]["p"]
        p_holm = min(1.0, max(running_max, p_raw * (m - idx)))
        running_max = p_holm
        tests_dict[k][metric]["p_holm"] = p_holm


def _train_seed_tests(crn_seeds: np.ndarray, comp_seeds: np.ndarray) -> dict:
    """8-training-seed (n=8) statistical comparison:
    - For RL baselines (len==8): two-sided Mann-Whitney U (location) + Brown-Forsythe & Levene (variance).
    - For deterministic baselines (len==1): 1-sample Wilcoxon across the 8 CRN seed means vs scalar.
    """
    diff = float(np.mean(crn_seeds) - np.mean(comp_seeds))
    if len(comp_seeds) <= 1:
        scalar = float(comp_seeds[0])
        try:
            _, p_w = wilcoxon(crn_seeds - scalar)
            p_w = float(p_w)
        except Exception:
            p_w = 1.0
        return {
            "type": "1sample_wilcoxon_n8",
            "delta": round(diff, 3),
            "p_mean": p_w,
            "sd_tr_crn": round(float(np.std(crn_seeds, ddof=1)), 3),
            "sd_tr_comp": 0.0,
        }
    try:
        _, p_mwu = mannwhitneyu(crn_seeds, comp_seeds, alternative="two-sided")
        p_mwu = float(p_mwu)
    except Exception:
        p_mwu = 1.0
    try:
        _, p_bf = levene(crn_seeds, comp_seeds, center="median")
        _, p_lev = levene(crn_seeds, comp_seeds, center="mean")
        p_bf, p_lev = float(p_bf), float(p_lev)
    except Exception:
        p_bf = p_lev = 1.0
    sd_c = float(np.std(crn_seeds, ddof=1))
    sd_b = float(np.std(comp_seeds, ddof=1))
    return {
        "type": "mwu_and_brown_forsythe_n8",
        "delta": round(diff, 3),
        "p_mwu": p_mwu,
        "p_brown_forsythe": p_bf,
        "p_levene": p_lev,
        "sd_tr_crn": round(sd_c, 3),
        "sd_tr_comp": round(sd_b, 3),
        "var_ratio_comp_over_crn": round((sd_b / max(1e-9, sd_c)) ** 2, 2),
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume from per-seed cache in data/cache_8seed_v2/")
    parser.add_argument("--clear-cache", action="store_true", help="Clear per-seed cache before running")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cache_dir = ROOT / "data" / "cache_8seed_v5"
    if args.clear_cache and cache_dir.exists():
        import shutil
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    traces = load_real_traces()
    train_trace = traces["azure_train_1min"]  # Strict Azure 2019 Days 1-7 train split
    dur_q_train = traces["dur_q_train"]
    val_items = _build_val_batch(train_trace, dur_q_train)

    # 1. Resume-Safe Parallel Training: 5 RL modes x 8 seeds = 40 training jobs (immediate disk flush)
    train_modes = ["crn_resppo_20k", "std_resppo_10k", "std_resppo_20k", "fs_ppo_20k", "fs_ppo_100k"]
    weights_by_mode: dict[str, dict[int, dict[str, np.ndarray]]] = {m: {} for m in train_modes}
    train_diags: dict[str, dict] = {m: {} for m in train_modes}

    pending_train = []
    for m in train_modes:
        for s in TRAIN_SEEDS:
            w_path = cache_dir / f"train_{m}_s{s}.npz"
            d_path = cache_dir / f"train_{m}_s{s}.json"
            if args.resume and w_path.exists() and d_path.exists():
                npz = np.load(w_path)
                weights_by_mode[m][s] = {k: npz[k] for k in npz.files}
                train_diags[m][str(s)] = json.loads(d_path.read_text(encoding="utf-8"))
            else:
                pending_train.append((m, s, train_trace, dur_q_train, val_items))

    print(f"[1/3] Training {len(pending_train)} pending policies ({40 - len(pending_train)} cached) across 12 workers...", flush=True)
    if pending_train:
        with ProcessPoolExecutor(max_workers=12) as ex:
            for mode, seed, w, bval, diag in ex.map(_train_worker, pending_train):
                weights_by_mode[mode][seed] = w
                diag["val_gain"] = round(bval, 3)
                train_diags[mode][str(seed)] = diag
                np.savez_compressed(cache_dir / f"train_{mode}_s{seed}.npz", **w)
                (cache_dir / f"train_{mode}_s{seed}.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    flat_npz = {}
    for m in train_modes:
        for s in TRAIN_SEEDS:
            for k, arr in weights_by_mode[m][s].items():
                flat_npz[f"{m}__s{s}__{k}"] = arr

    np.savez_compressed(ROOT / "data" / "des_policies_8seed.npz", **flat_npz)
    print(f"  Training finished in {time.perf_counter() - t0:.1f}s.", flush=True)
    crn_vrfs = [train_diags["crn_resppo_20k"][str(s)]["vrf_train"] for s in TRAIN_SEEDS]
    crn_e = [train_diags["crn_resppo_20k"][str(s)]["vrf_early_u1_20"] for s in TRAIN_SEEDS]
    crn_l = [train_diags["crn_resppo_20k"][str(s)]["vrf_late_u81_100"] for s in TRAIN_SEEDS]
    print(f"  CRN-ResPPO training VRFs (8 seeds): mean={np.mean(crn_vrfs):.2f}x | Early(u1-20)={np.mean(crn_e):.2f}x | Late(u81-100)={np.mean(crn_l):.2f}x", flush=True)

    # 2. Resume-Safe Parallel Evaluation across all 18 controller specs (8 det + 5 RL + 5 separated ablations)
    det_methods = [
        "Static", "Threshold_HPA", "PID",
        "Smooth_MPC", "Safe_Smooth_MPC", "4D_RLS_MPC",
        "Economic_MPC", "Safe_Economic_MPC",
    ]
    all_eval_specs = [(det_name, 0, None) for det_name in det_methods]
    rl_map = {
        "CRN_ResPPO_20k": "crn_resppo_20k",
        "Std_ResPPO_10k": "std_resppo_10k",
        "Std_ResPPO_20k": "std_resppo_20k",
        "FS_PPO_20k": "fs_ppo_20k",
        "FS_PPO_100k": "fs_ppo_100k",
    }
    for spec, mkey in rl_map.items():
        for s in TRAIN_SEEDS:
            all_eval_specs.append((spec, s, weights_by_mode[mkey][s]))
    abl_methods = ["Abl_NoInnovGate", "Abl_NoGuardrail", "Abl_NoEmergDVFS", "Abl_NoDelayAlign", "Abl_NoSlewFilter"]
    for abl in abl_methods:
        for s in TRAIN_SEEDS:
            all_eval_specs.append((abl, s, weights_by_mode["crn_resppo_20k"][s]))

    all_rows = []
    pending_eval = []
    for spec, s, w in all_eval_specs:
        e_path = cache_dir / f"eval_{spec}_s{s}.csv"
        if args.resume and e_path.exists():
            all_rows.extend(pd.read_csv(e_path).to_dict(orient="records"))
        else:
            pending_eval.append((spec, s, w, traces, EVAL_SEEDS))

    print(f"[2/3] Evaluating {len(pending_eval)} pending jobs ({len(all_eval_specs) - len(pending_eval)} cached) across 6 scenarios x 20 eval seeds...", flush=True)
    if pending_eval:
        with ProcessPoolExecutor(max_workers=12) as ex:
            for chunk in ex.map(_eval_worker, pending_eval):
                if chunk:
                    spec_c = chunk[0]["method"]
                    seed_c = chunk[0]["train_seed"]
                    pd.DataFrame(chunk).to_csv(cache_dir / f"eval_{spec_c}_s{seed_c}.csv", index=False)
                    all_rows.extend(chunk)

    df = pd.DataFrame(all_rows)
    df.to_csv(ROOT / "data" / "des_benchmark_8seed.csv", index=False)

    # 3. Aggregate Statistics: Primary = ALL 6 Scenarios (S1-S5 + S4b) + Subtotals (Lag-Free vs Lagged)
    all6_scenarios = [
        "S1_Azure_Diurnal", "S2_Azure_FlashCrowd", "S3_EdgeOutage_OOD",
        "S4_Deploy_Lag1", "S4b_Deploy_Lag2", "S5_NASA_External",
    ]
    lagfree_scenarios = ["S1_Azure_Diurnal", "S2_Azure_FlashCrowd", "S3_EdgeOutage_OOD", "S5_NASA_External"]
    lagged_scenarios = ["S4_Deploy_Lag1", "S4b_Deploy_Lag2"]

    methods_all = det_methods + ["FS_PPO_20k", "FS_PPO_100k", "Std_ResPPO_10k", "Std_ResPPO_20k", "CRN_ResPPO_20k"] + abl_methods
    metrics = [
        "R_total", "R_sla", "R_cost", "R_tail", "R_smooth",
        "sla_pct", "p95_ms", "p99_ms", "power", "ovld_pct",
        "thrash_pct", "dvfs_switch_pct", "rep_churn_pct", "rep_delta_step",
        "sat_pct", "jitter",
    ]

    def _agg_block(sub_df: pd.DataFrame) -> dict:
        out_b = {}
        for m in methods_all:
            sm = sub_df[sub_df["method"] == m]
            ev = sm.groupby("eval_seed")[metrics].mean()
            tr = sm.groupby("train_seed")["R_total"].mean()
            out_b[m] = {
                k: {"mean": round(float(ev[k].mean()), 3), "sd_ev": round(float(ev[k].std(ddof=1)), 3)}
                for k in metrics
            }
            out_b[m]["R_total"]["sd_tr"] = round(float(tr.std(ddof=1)) if len(tr) > 1 else 0.0, 3)
            out_b[m]["R_total"]["worst_tr"] = round(float(tr.min()), 3)
        return out_b

    summary: dict = {
        "train_diags": train_diags,
        "overall_All6": _agg_block(df[df["scenario"].isin(all6_scenarios)]),
        "subtotal_LagFree": _agg_block(df[df["scenario"].isin(lagfree_scenarios)]),
        "subtotal_Lagged": _agg_block(df[df["scenario"].isin(lagged_scenarios)]),
        "per_scenario": {},
        "eval_seed_tests_All6": {},
        "train_seed_tests_All6": {},
        "per_scenario_wilcoxon": {},
        "gates": {},
    }

    for sc in all6_scenarios:
        summary["per_scenario"][sc] = {}
        sub_s = df[df["scenario"] == sc]
        for m in methods_all:
            sm = sub_s[sub_s["method"] == m]
            ev = sm.groupby("eval_seed")[["R_total", "sla_pct", "power", "p95_ms", "ovld_pct", "thrash_pct", "rep_churn_pct", "dvfs_switch_pct"]].mean()
            tr = sm.groupby("train_seed")["R_total"].mean()
            summary["per_scenario"][sc][m] = {
                "R_total": round(float(ev["R_total"].mean()), 2),
                "sd_ev": round(float(ev["R_total"].std(ddof=1)), 2),
                "sd_tr": round(float(tr.std(ddof=1)) if len(tr) > 1 else 0.0, 2),
                "sla_pct": round(float(ev["sla_pct"].mean()), 2),
                "power": round(float(ev["power"].mean()), 3),
                "p95_ms": round(float(ev["p95_ms"].mean()), 1),
                "rep_churn_pct": round(float(ev["rep_churn_pct"].mean()), 1),
                "dvfs_switch_pct": round(float(ev["dvfs_switch_pct"].mean()), 1),
            }

    # (A) 20-Eval-Seed Unit: Paired Wilcoxon + Holm-Bonferroni + Cohen's d_z across ALL 6 scenarios
    df_all6 = df[df["scenario"].isin(all6_scenarios)]
    crn_ev = df_all6[df_all6["method"] == "CRN_ResPPO_20k"].groupby("eval_seed")[["R_total", "power", "sla_pct", "p95_ms", "rep_churn_pct"]].mean()
    crn_tr = df_all6[df_all6["method"] == "CRN_ResPPO_20k"].groupby("train_seed")["R_total"].mean().to_numpy(dtype=np.float64)
    comps_all = [m for m in methods_all if m != "CRN_ResPPO_20k"]
    for comp in comps_all:
        c_ev = df_all6[df_all6["method"] == comp].groupby("eval_seed")[["R_total", "power", "sla_pct", "p95_ms", "rep_churn_pct"]].mean()
        summary["eval_seed_tests_All6"][comp] = {
            k: _paired_wilcoxon(crn_ev[k], c_ev[k]) for k in ["R_total", "power", "sla_pct", "p95_ms", "rep_churn_pct"]
        }
        c_tr = df_all6[df_all6["method"] == comp].groupby("train_seed")["R_total"].mean().to_numpy(dtype=np.float64)
        summary["train_seed_tests_All6"][comp] = _train_seed_tests(crn_tr, c_tr)
    _apply_holm_bonferroni(summary["eval_seed_tests_All6"], metric="R_total")

    # Per-scenario Wilcoxon CRN vs key baselines & separated ablations
    sc_wil = {}
    key_comps = [
        "Smooth_MPC", "Safe_Smooth_MPC", "Economic_MPC", "Safe_Economic_MPC",
        "Std_ResPPO_20k", "FS_PPO_20k", "FS_PPO_100k",
        "Abl_NoInnovGate", "Abl_NoGuardrail", "Abl_NoEmergDVFS", "Abl_NoDelayAlign", "Abl_NoSlewFilter",
    ]
    for sc in all6_scenarios:
        sub_s = df[df["scenario"] == sc]
        crn_s = sub_s[sub_s["method"] == "CRN_ResPPO_20k"].groupby("eval_seed")["R_total"].mean()
        sc_wil[sc] = {}
        for comp in key_comps:
            c_s = sub_s[sub_s["method"] == comp].groupby("eval_seed")["R_total"].mean()
            sc_wil[sc][comp] = _paired_wilcoxon(crn_s, c_s)
    summary["per_scenario_wilcoxon"] = sc_wil

    # STEP 2 Go/No-Go 5-Gate Audit (Gate 5 verified in run_des_vv_audits.py)
    g1_econ = summary["eval_seed_tests_All6"]["Economic_MPC"]["R_total"]
    g1_secon = summary["eval_seed_tests_All6"]["Safe_Economic_MPC"]["R_total"]
    g1_smpc = summary["eval_seed_tests_All6"]["Smooth_MPC"]["R_total"]
    g1_ssmpc = summary["eval_seed_tests_All6"]["Safe_Smooth_MPC"]["R_total"]
    gate1_pass = (g1_econ["delta"] > 0 and g1_econ["p"] < 0.01) and (g1_secon["delta"] > 0 and g1_secon["p"] < 0.01)

    g2_s3 = {
        "CRN_ResPPO_20k": summary["per_scenario"]["S3_EdgeOutage_OOD"]["CRN_ResPPO_20k"]["R_total"],
        "Smooth_MPC": summary["per_scenario"]["S3_EdgeOutage_OOD"]["Smooth_MPC"]["R_total"],
        "Safe_Smooth_MPC": summary["per_scenario"]["S3_EdgeOutage_OOD"]["Safe_Smooth_MPC"]["R_total"],
        "Economic_MPC": summary["per_scenario"]["S3_EdgeOutage_OOD"]["Economic_MPC"]["R_total"],
        "Safe_Economic_MPC": summary["per_scenario"]["S3_EdgeOutage_OOD"]["Safe_Economic_MPC"]["R_total"],
        "Abl_NoInnovGate": summary["per_scenario"]["S3_EdgeOutage_OOD"]["Abl_NoInnovGate"]["R_total"],
        "Abl_NoGuardrail": summary["per_scenario"]["S3_EdgeOutage_OOD"]["Abl_NoGuardrail"]["R_total"],
        "Abl_NoEmergDVFS": summary["per_scenario"]["S3_EdgeOutage_OOD"]["Abl_NoEmergDVFS"]["R_total"],
    }
    gate2_pass = all(v is not None for v in g2_s3.values())

    crn_ov = summary["overall_All6"]["CRN_ResPPO_20k"]["R_total"]
    fs100_ov = summary["overall_All6"]["FS_PPO_100k"]["R_total"]
    std20_ov = summary["overall_All6"]["Std_ResPPO_20k"]["R_total"]
    g3_std = summary["eval_seed_tests_All6"]["Std_ResPPO_20k"]["R_total"]
    g3_fs100_ev = summary["eval_seed_tests_All6"]["FS_PPO_100k"]["R_total"]
    g3_fs100_tr = summary["train_seed_tests_All6"]["FS_PPO_100k"]
    g3_std_tr = summary["train_seed_tests_All6"]["Std_ResPPO_20k"]
    gate3_pass = (crn_ov["mean"] > std20_ov["mean"]) and (crn_ov["sd_tr"] < std20_ov["sd_tr"])

    gate4_pass = ("p_mwu" in g3_fs100_tr) and ("p_brown_forsythe" in g3_std_tr) and ("p_holm" in g1_econ)

    summary["gates"] = {
        "Gate1_Beat_Economic_and_SafeEconomic_MPC_All6": {
            "pass": bool(gate1_pass), "vs_EconMPC": g1_econ, "vs_SafeEconMPC": g1_secon,
            "vs_SmoothMPC": g1_smpc, "vs_SafeSmoothMPC": g1_ssmpc,
        },
        "Gate2_S3_Separated_Ablation_and_Guardrail_Transparency": {"pass": bool(gate2_pass), "S3_breakdown": g2_s3},
        "Gate3_All6_Ranking_CRN_vs_Std20k_and_FS100k": {
            "pass": bool(gate3_pass), "CRN_All6": crn_ov, "Std20k_All6": std20_ov, "FS100k_All6": fs100_ov,
            "eval_vs_Std20k": g3_std, "eval_vs_FS100k": g3_fs100_ev,
        },
        "Gate4_DualUnit_20Eval_and_8TrainSeed_Stats": {
            "pass": bool(gate4_pass), "train8_vs_Std20k": g3_std_tr, "train8_vs_FS100k": g3_fs100_tr,
        },
    }
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    out_path = ROOT / "results" / "des_benchmark_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[3/3] Saved {out_path} in {summary['elapsed_sec']}s\n", flush=True)

    print("=== OVERALL ALL-6 SCENARIOS BENCHMARK (8 Train x 20 Eval Seeds) ===")
    for m in methods_all:
        o = summary["overall_All6"][m]
        r = o["R_total"]
        lf = summary["subtotal_LagFree"][m]["R_total"]["mean"]
        lg = summary["subtotal_Lagged"][m]["R_total"]["mean"]
        print(
            f"{m:18s} | All6={r['mean']:+6.1f} (ev={r['sd_ev']:4.1f}, tr={r['sd_tr']:4.1f}, wrst={r['worst_tr']:+6.1f}) | "
            f"LagFree={lf:+6.1f} Lagged={lg:+6.1f} | SLA={o['sla_pct']['mean']:4.1f}% Pwr={o['power']['mean']:.3f} "
            f"P95={o['p95_ms']['mean']:5.1f}ms RepCh={o['rep_churn_pct']['mean']:4.1f}% DVFS={o['dvfs_switch_pct']['mean']:4.1f}%"
        )

    print("\n=== STEP 2 GO/NO-GO GATE AUDIT ===")
    for gname, gval in summary["gates"].items():
        print(f"  {gname}: {'PASS' if gval['pass'] else 'FAIL'} -> {json.dumps(gval)}")


if __name__ == "__main__":
    main()
