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
from scipy.stats import wilcoxon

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
    load_trace,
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
    """Sample a nominal-cluster training episode strictly from enwiki Days 1-14 (hours 0..335).
    Zero leakage of OOD edge outages (cap=0.50), WAN blackouts (135ms), or unseen telemetry lag!
    When burst_mode is specified, stratifies between calm diurnal and in-distribution flash-crowd bursts.
    """
    start = int(rng.integers(0, len(train_trace) - T))
    seg = train_trace[start : start + T].copy()
    sw = int(rng.integers(14, T - 12))
    scale1 = float(rng.uniform(0.75, 1.20))
    is_burst = bool(rng.random() < 0.5) if burst_mode is None else bool(burst_mode)
    if is_burst:
        scale2 = float(rng.uniform(1.45, 1.85))
        alpha1 = float(rng.uniform(2.35, 2.75))
        alpha2 = float(rng.uniform(1.75, 2.15))
    else:
        scale2 = float(rng.uniform(0.80, 1.25))
        alpha1 = float(rng.uniform(2.35, 2.80))
        alpha2 = float(rng.uniform(2.25, 2.75))
    return {
        "seg": seg, "sw": sw, "scale1": scale1, "scale2": scale2,
        "alpha1": alpha1, "alpha2": alpha2, "cap2": 1.0, "wan2": 42.0,
        "lag": 0, "quant": False,
    }


def _rollout_mpc_twin(ep_cfg: dict, ep_seed: int, sync_crn: bool = True) -> np.ndarray:
    plant = CloudEdgeDESPlant(seed=ep_seed, sync_crn=sync_crn, quantize_hw=ep_cfg["quant"])
    mpc = DelayAlignedRLSMPC(use_delay_align=True, multi_obj=False)
    mpc.reset()
    T = len(ep_cfg["seg"])
    lag = ep_cfg["lag"]
    buf = deque([None] * (lag + 1), maxlen=lag + 1)
    prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
    r_base = np.zeros(T, dtype=np.float64)
    for k in range(T):
        if k < ep_cfg["sw"]:
            lm, al, cap, wan = float(ep_cfg["seg"][k]) * ep_cfg["scale1"], ep_cfg["alpha1"], 1.0, 42.0
        else:
            lm, al, cap, wan = float(ep_cfg["seg"][k]) * ep_cfg["scale2"], ep_cfg["alpha2"], ep_cfg["cap2"], ep_cfg["wan2"]
        u = mpc.act(buf[0])
        ntel = plant.step(k, lm, u, al, cap, wan)
        r_base[k] = compute_step_reward(ntel, u, prev_u)["r_total"]
        buf.append(ntel)
        prev_u = u.copy()
    return r_base


def _build_val_batch(train_trace: np.ndarray) -> list[dict]:
    """Disjoint 12-episode stratified validation batch (6 diurnal + 6 burst) strictly from enwiki Days 1-14."""
    items = []
    for i, vs in enumerate(range(9501, 9513)):
        vrng = np.random.default_rng(vs)
        cfg = _sample_train_ep(vrng, train_trace, T=50, burst_mode=(i % 2 == 1))
        ep_seed = vs * 100
        rb = _rollout_mpc_twin(cfg, ep_seed, sync_crn=True)
        items.append({"cfg": cfg, "ep_seed": ep_seed, "base_ret": float(np.sum(rb))})
    return items


def _eval_val_gain(policy: GaussianMLPActorCritic, val_items: list[dict], is_fs: bool = False) -> float:
    gains = []
    for item in val_items:
        cfg = item["cfg"]
        plant = CloudEdgeDESPlant(seed=item["ep_seed"], sync_crn=True, quantize_hw=cfg["quant"])
        ctrl = FrameStackedPPOController(policy, stack_len=4) if is_fs else InnovationGatedResidualController(policy)
        ctrl.reset()
        lag = cfg["lag"]
        buf = deque([None] * (lag + 1), maxlen=lag + 1)
        prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
        tot = 0.0
        for k in range(len(cfg["seg"])):
            if k < cfg["sw"]:
                lm, al, cap, wan = float(cfg["seg"][k]) * cfg["scale1"], cfg["alpha1"], 1.0, 42.0
            else:
                lm, al, cap, wan = float(cfg["seg"][k]) * cfg["scale2"], cfg["alpha2"], cfg["cap2"], cfg["wan2"]
            u = ctrl.act(buf[0])
            ntel = plant.step(k, lm, u, al, cap, wan)
            tot += compute_step_reward(ntel, u, prev_u)["r_total"]
            buf.append(ntel)
            prev_u = u.copy()
        gains.append(tot - item["base_ret"])
    return float(np.mean(gains))


def _train_worker(args: tuple) -> tuple[str, int, dict[str, np.ndarray], float, dict]:
    mode, seed, train_trace, val_items = args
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
                plant = CloudEdgeDESPlant(seed=ep_seed, sync_crn=False, quantize_hw=cfg["quant"])
                lag = cfg["lag"]
                tbuf = deque([None] * (lag + 1), maxlen=lag + 1)
                hist = deque([np.zeros(STATE_DIM) for _ in range(4)], maxlen=4)
                prev_u = np.zeros(ACTION_DIM)
                sla_ema, prev_err, prev_eu, prev_cu, ep_r = 0.0, 0.0, 0.5, 0.5, 0.0
                for k in range(T):
                    if k < cfg["sw"]:
                        lm, al, cap, wan = float(cfg["seg"][k]) * cfg["scale1"], cfg["alpha1"], 1.0, 42.0
                    else:
                        lm, al, cap, wan = float(cfg["seg"][k]) * cfg["scale2"], cfg["alpha2"], cfg["cap2"], cfg["wan2"]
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
                    ntel = plant.step(k, lm, u_app, al, cap, wan)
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
                vg = _eval_val_gain(policy, val_items, is_fs=True)
                if vg > best_val:
                    best_val, best_w = vg, policy.clone_weights()
        return mode, seed, best_w, float(best_val), {"sim_calls": num_updates * eps_per_upd * T, "curve": curve}

    # Residual PPO modes: crn_resppo_20k, std_resppo_10k, std_resppo_20k
    # Exact Simulator-Call & Update Accounting (T=50 steps/episode, ALL 20k modes get 100 updates!):
    # - crn_resppo_20k:  100 updates x 2 stratified eps x 50 steps x 2 twins = 20,000 sim calls (10k pol)
    # - std_resppo_10k:  100 updates x 2 stratified eps x 50 steps           = 10,000 sim calls (10k pol)
    # - std_resppo_20k:  100 updates x 4 stratified eps x 50 steps           = 20,000 sim calls (20k pol)
    use_crn = (mode == "crn_resppo_20k")
    num_updates = 100
    eps_per_upd = 4 if mode == "std_resppo_20k" else 2

    policy = GaussianMLPActorCritic(STATE_DIM + ACTION_DIM, ACTION_DIM, hidden=32, seed=seed)
    policy.zero_init_residual_head(log_std=-1.00)
    best_val = 0.0  # Zero-init achieves exact 0.0 gain over Smooth MPC
    best_w = policy.clone_weights()
    raw_rets, base_rets, diff_rets, val_curve = [], [], [], []

    for upd in range(1, num_updates + 1):
        buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D, buf_W = [], [], [], [], [], [], []
        for ep_i in range(eps_per_upd):
            ep_seed = int(rng.integers(0, 10_000_000))
            cfg = _sample_train_ep(rng, train_trace, T=T, burst_mode=(ep_i % 2 == 1))
            r_base = _rollout_mpc_twin(cfg, ep_seed, sync_crn=True) if use_crn else None

            plant = CloudEdgeDESPlant(seed=ep_seed, sync_crn=use_crn, quantize_hw=cfg["quant"])
            ctrl = InnovationGatedResidualController(policy)
            ctrl.reset()
            lag = cfg["lag"]
            tbuf = deque([None] * (lag + 1), maxlen=lag + 1)
            prev_u = np.zeros(ACTION_DIM)
            sla_ema, prev_err, prev_eu, prev_cu = 0.0, 0.0, 0.5, 0.5
            r_prop = np.zeros(T, dtype=np.float64)

            for k in range(T):
                if k < cfg["sw"]:
                    lm, al, cap, wan = float(cfg["seg"][k]) * cfg["scale1"], cfg["alpha1"], 1.0, 42.0
                else:
                    lm, al, cap, wan = float(cfg["seg"][k]) * cfg["scale2"], cfg["alpha2"], cfg["cap2"], cfg["wan2"]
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
                act_safe = ctrl.apply_safety_barrier(obs, act, u_mpc, gate)
                u_cmd = u_mpc + gate * act_safe
                emerg_dvfs = (obs is not None) and (obs.sla_rate < TARGET_SLA - 0.02 or obs.p95_ms > SLA_LATENCY_MS + 20.0)
                hi_s = np.array([1.0 if emerg_dvfs else ctrl.slew_limit, ctrl.slew_limit, ctrl.slew_limit, ctrl.slew_limit])
                u_app = np.clip(prev_u + np.clip(u_cmd - prev_u, -ctrl.slew_limit, hi_s), -1.0, 1.0)
                ctrl.mpc.u_history[ctrl.mpc.step_counter] = u_app.copy()
                ctrl.mpc.step_counter += 1

                ntel = plant.step(k, lm, u_app, al, cap, wan)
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
        lr = 1.8e-3 * max(0.20, 1.0 - upd / (num_updates * 1.15))
        policy.ppo_update(S, A, old_lp, adv + V, adv, clip_eps=0.20, lr=lr, epochs=4, ent_coef=0.002, max_grad_norm=0.8)

        if upd % 10 == 0 or upd == num_updates:
            vg = _eval_val_gain(policy, val_items, is_fs=False)
            val_curve.append((upd * eps_per_upd * T * (2 if use_crn else 1), round(vg, 2)))
            if vg > best_val:
                best_val, best_w = vg, policy.clone_weights()

    diag: dict = {
        "policy_steps": num_updates * eps_per_upd * T,
        "sim_calls": num_updates * eps_per_upd * T * (2 if use_crn else 1),
        "val_curve": val_curve,
    }
    if use_crn:
        vr, vd = float(np.var(raw_rets, ddof=1)), float(np.var(diff_rets, ddof=1))
        diag["vrf_train"] = round(vr / max(1e-9, vd), 2)
        diag["corr_train"] = round(float(np.corrcoef(raw_rets, base_rets)[0, 1]), 3)
    return mode, seed, best_w, float(best_val), diag


def _eval_worker(args: tuple) -> list[dict]:
    spec, tseed, weights, en_trace, ja_trace, eval_seeds = args
    scenarios = make_evaluation_scenarios(en_trace, ja_trace)
    # Add S4b_Lag2 (2-step telemetry lag + discrete HW quantization) for thorough lag verification
    s4 = scenarios[3]
    scenarios.append({
        "name": "S4b_Lag2_Deploy",
        "trace": s4["trace"],
        "lag": 2,
        "quantize_hw": True,
        "load_fn": s4["load_fn"],
        "alpha_fn": s4["alpha_fn"],
        "edge_cap_fn": s4["edge_cap_fn"],
        "wan_fn": s4["wan_fn"],
    })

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
            return DelayAlignedRLSMPC(use_delay_align=True, multi_obj=False)
        if spec == "4D_RLS_MPC":
            return DelayAlignedRLSMPC(use_delay_align=True, multi_obj=True)
        if spec in ("FS_PPO_20k", "FS_PPO_100k"):
            p = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64)
            p.load_weights(weights)
            return FrameStackedPPOController(p, stack_len=4)
        p = GaussianMLPActorCritic(STATE_DIM + ACTION_DIM, ACTION_DIM, hidden=32)
        p.load_weights(weights)
        if spec == "Abl_NoInnovGate":
            return InnovationGatedResidualController(p, use_innovation_gate=False, use_delay_align=True, use_slew_filter=True)
        if spec == "Abl_NoDelayAlign":
            return InnovationGatedResidualController(p, use_innovation_gate=True, use_delay_align=False, use_slew_filter=True)
        if spec == "Abl_NoSlewFilter":
            return InnovationGatedResidualController(p, use_innovation_gate=True, use_delay_align=True, use_slew_filter=False)
        return InnovationGatedResidualController(p, use_innovation_gate=True, use_delay_align=True, use_slew_filter=True)

    rows = []
    for es in eval_seeds:
        for sc_idx, sc in enumerate(scenarios):
            ctrl = make_ctrl(); ctrl.reset()
            plant = CloudEdgeDESPlant(seed=800_000 + 1000 * es + 50 * sc_idx, quantize_hw=sc["quantize_hw"])
            T = len(sc["trace"])
            lag = sc["lag"]
            tbuf = deque([None] * (lag + 1), maxlen=lag + 1)
            prev_u = np.zeros(ACTION_DIM)
            r_tot = r_sla = r_cost = r_tail = r_smooth = 0.0
            sla_h, p95_h, p99_h, pwr_h, shed_h = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
            u_h = np.zeros((T, ACTION_DIM))
            ovld_steps = 0
            thrash_steps = 0

            for k in range(T):
                u = ctrl.act(tbuf[0])
                lm = sc["load_fn"](k, float(sc["trace"][k]))
                ntel = plant.step(k, lm, u, sc["alpha_fn"](k), sc["edge_cap_fn"](k), sc["wan_fn"](k))
                rw = compute_step_reward(ntel, u, prev_u)
                r_tot += rw["r_total"]; r_sla += rw["r_sla"]; r_cost += rw["r_cost"]
                r_tail += rw["r_tail"]; r_smooth += rw["r_smooth"]
                sla_h[k], p95_h[k], p99_h[k], pwr_h[k], shed_h[k], u_h[k] = (
                    ntel.sla_rate, ntel.p95_ms, ntel.p99_ms, ntel.power_total, ntel.shed_rate, u
                )
                if ntel.p95_ms > SLA_LATENCY_MS:
                    ovld_steps += 1
                if float(np.max(np.abs(u - prev_u))) > 0.20:
                    thrash_steps += 1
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


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume from per-seed cache in data/cache_8seed/")
    parser.add_argument("--clear-cache", action="store_true", help="Clear per-seed cache before running")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cache_dir = ROOT / "data" / "cache_8seed"
    if args.clear_cache and cache_dir.exists():
        import shutil
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    en_trace = load_trace("enwiki")
    ja_trace = load_trace("jawiki")
    train_trace = en_trace[:336]  # Strict Days 1-14 train split
    val_items = _build_val_batch(train_trace)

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
                pending_train.append((m, s, train_trace, val_items))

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
    print(f"  CRN-ResPPO training VRFs (8 seeds): {crn_vrfs} (mean={np.mean(crn_vrfs):.2f}x)", flush=True)

    # 2. Resume-Safe Parallel Evaluation across all 13 controller specs (immediate CSV flush per job)
    all_eval_specs = []
    for det_name in ["Static", "Threshold_HPA", "PID", "Smooth_MPC", "4D_RLS_MPC"]:
        all_eval_specs.append((det_name, 0, None))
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
    for abl in ["Abl_NoInnovGate", "Abl_NoDelayAlign", "Abl_NoSlewFilter"]:
        for s in TRAIN_SEEDS:
            all_eval_specs.append((abl, s, weights_by_mode["crn_resppo_20k"][s]))

    all_rows = []
    pending_eval = []
    for spec, s, w in all_eval_specs:
        e_path = cache_dir / f"eval_{spec}_s{s}.csv"
        if args.resume and e_path.exists():
            all_rows.extend(pd.read_csv(e_path).to_dict(orient="records"))
        else:
            pending_eval.append((spec, s, w, en_trace, ja_trace, EVAL_SEEDS))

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

    # 3. Aggregate Statistics & PHASE 4 Go/No-Go 5-Gate Audit
    main_scenarios = ["S1_Diurnal", "S2_FlashCrowd", "S3_EdgeOutage_OOD", "S4_Realistic_Deploy", "S5_JaWiki_External"]
    df_main = df[df["scenario"].isin(main_scenarios)]

    summary: dict = {"train_diags": train_diags, "overall_S1_S5": {}, "per_scenario": {}, "wilcoxon_vs_crn": {}, "gates": {}}
    methods_all = [
        "Static", "Threshold_HPA", "PID", "Smooth_MPC", "4D_RLS_MPC",
        "FS_PPO_20k", "FS_PPO_100k", "Std_ResPPO_10k", "Std_ResPPO_20k", "CRN_ResPPO_20k",
        "Abl_NoInnovGate", "Abl_NoDelayAlign", "Abl_NoSlewFilter",
    ]
    metrics = ["R_total", "R_sla", "R_cost", "R_tail", "R_smooth", "sla_pct", "p95_ms", "p99_ms", "power", "ovld_pct", "thrash_pct", "sat_pct", "jitter"]

    for m in methods_all:
        sub = df_main[df_main["method"] == m]
        ev = sub.groupby("eval_seed")[metrics].mean()
        tr = sub.groupby("train_seed")["R_total"].mean()
        summary["overall_S1_S5"][m] = {
            k: {"mean": round(float(ev[k].mean()), 3), "sd_ev": round(float(ev[k].std(ddof=1)), 3)}
            for k in metrics
        }
        summary["overall_S1_S5"][m]["R_total"]["sd_tr"] = round(float(tr.std(ddof=1)) if len(tr) > 1 else 0.0, 3)
        summary["overall_S1_S5"][m]["R_total"]["worst_tr"] = round(float(tr.min()), 3)

    for sc in main_scenarios + ["S4b_Lag2_Deploy"]:
        summary["per_scenario"][sc] = {}
        sub_s = df[df["scenario"] == sc]
        for m in methods_all:
            sm = sub_s[sub_s["method"] == m]
            ev = sm.groupby("eval_seed")[["R_total", "sla_pct", "power", "p95_ms", "ovld_pct", "thrash_pct"]].mean()
            tr = sm.groupby("train_seed")["R_total"].mean()
            summary["per_scenario"][sc][m] = {
                "R_total": round(float(ev["R_total"].mean()), 2),
                "sd_ev": round(float(ev["R_total"].std(ddof=1)), 2),
                "sd_tr": round(float(tr.std(ddof=1)) if len(tr) > 1 else 0.0, 2),
                "sla_pct": round(float(ev["sla_pct"].mean()), 2),
                "power": round(float(ev["power"].mean()), 3),
                "p95_ms": round(float(ev["p95_ms"].mean()), 1),
            }

    # Paired Wilcoxon tests vs CRN_ResPPO_20k
    crn_ov = df_main[df_main["method"] == "CRN_ResPPO_20k"].groupby("eval_seed")[["R_total", "power", "sla_pct", "p95_ms"]].mean()
    for comp in ["Smooth_MPC", "4D_RLS_MPC", "Std_ResPPO_10k", "Std_ResPPO_20k", "FS_PPO_20k", "FS_PPO_100k", "PID", "Threshold_HPA", "Abl_NoInnovGate", "Abl_NoDelayAlign"]:
        c_ov = df_main[df_main["method"] == comp].groupby("eval_seed")[["R_total", "power", "sla_pct", "p95_ms"]].mean()
        summary["wilcoxon_vs_crn"][comp] = {
            k: _paired_wilcoxon(crn_ov[k], c_ov[k]) for k in ["R_total", "power", "sla_pct", "p95_ms"]
        }

    # Per-scenario Wilcoxon CRN vs Smooth_MPC, Std_ResPPO_20k, FS_PPO_100k
    sc_wil = {}
    for sc in main_scenarios + ["S4b_Lag2_Deploy"]:
        sub_s = df[df["scenario"] == sc]
        crn_s = sub_s[sub_s["method"] == "CRN_ResPPO_20k"].groupby("eval_seed")["R_total"].mean()
        sc_wil[sc] = {}
        for comp in ["Smooth_MPC", "Std_ResPPO_20k", "FS_PPO_20k", "FS_PPO_100k", "Abl_NoInnovGate", "Abl_NoDelayAlign"]:
            c_s = sub_s[sub_s["method"] == comp].groupby("eval_seed")["R_total"].mean()
            sc_wil[sc][comp] = _paired_wilcoxon(crn_s, c_s)
    summary["per_scenario_wilcoxon"] = sc_wil

    # PHASE 4 Go/No-Go Gates 1-4 (Gate 5 verified in Sobol script)
    g1_s1 = sc_wil["S1_Diurnal"]["Smooth_MPC"]
    g1_s2 = sc_wil["S2_FlashCrowd"]["Smooth_MPC"]
    g1_ov = summary["wilcoxon_vs_crn"]["Smooth_MPC"]["R_total"]
    gate1_pass = (g1_s1["delta"] > 0 and g1_s1["p"] < 0.01) and (g1_s2["delta"] > 0 and g1_s2["p"] < 0.01) and (g1_ov["delta"] > 0 and g1_ov["p"] < 0.01)

    g2_mpc = sc_wil["S3_EdgeOutage_OOD"]["Smooth_MPC"]
    g2_fs = sc_wil["S3_EdgeOutage_OOD"]["FS_PPO_100k"]
    gate2_pass = (g2_mpc["delta"] >= -2.0 or g2_mpc["p"] >= 0.05) and (g2_fs["delta"] > 5.0 and g2_fs["p"] < 0.01)

    crn_ov_r = summary["overall_S1_S5"]["CRN_ResPPO_20k"]["R_total"]
    std20_ov_r = summary["overall_S1_S5"]["Std_ResPPO_20k"]["R_total"]
    g3_wil = summary["wilcoxon_vs_crn"]["Std_ResPPO_20k"]["R_total"]
    gate3_pass = (crn_ov_r["mean"] > std20_ov_r["mean"]) and (crn_ov_r["sd_tr"] < std20_ov_r["sd_tr"])

    g4_lag1 = sc_wil["S4_Realistic_Deploy"]["FS_PPO_100k"]
    g4_lag2 = sc_wil["S4b_Lag2_Deploy"]["FS_PPO_100k"]
    g4_ov_fs20 = summary["wilcoxon_vs_crn"]["FS_PPO_20k"]["R_total"]
    g4_ov_fs100 = summary["wilcoxon_vs_crn"]["FS_PPO_100k"]["R_total"]
    g4_pwr_fs100 = summary["wilcoxon_vs_crn"]["FS_PPO_100k"]["power"]
    # Gate 4: Beats BOTH equal-budget FS_PPO_20k AND 5x-budget FS_PPO_100k on Overall Return (p < 0.01)
    # with strictly lower cluster power and positive Delay-Aligned RLS gain on S4/S4b Lag!
    g4_da_l2 = sc_wil["S4b_Lag2_Deploy"]["Abl_NoDelayAlign"]
    gate4_pass = (
        (g4_ov_fs20["delta"] > 0 and g4_ov_fs20["p"] < 0.01)
        and (g4_ov_fs100["delta"] > 0 and g4_ov_fs100["p"] < 0.01)
        and (g4_pwr_fs100["delta"] < 0)
        and (g4_da_l2["delta"] > 0)
    )

    summary["gates"] = {
        "Gate1_Beat_SmoothMPC_TotalReturn_p001": {"pass": bool(gate1_pass), "S1": g1_s1, "S2": g1_s2, "Overall": g1_ov},
        "Gate2_S3_Outage_Safe_vs_MPC_and_FS100k": {"pass": bool(gate2_pass), "vs_MPC": g2_mpc, "vs_FS100k": g2_fs},
        "Gate3_EqualSimBudget_Beat_StdResPPO20k": {"pass": bool(gate3_pass), "CRN": crn_ov_r, "Std20k": std20_ov_r, "wilcoxon": g3_wil},
        "Gate4_Lag_and_FS_Dominance": {"pass": bool(gate4_pass), "Overall_vs_FS20k": g4_ov_fs20, "Overall_vs_FS100k": g4_ov_fs100, "S4_Lag1_vs_FS100k": g4_lag1, "S4b_Lag2_vs_FS100k": g4_lag2},
    }
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    out_path = ROOT / "results" / "des_benchmark_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[3/3] Saved {out_path} in {summary['elapsed_sec']}s\n", flush=True)

    print("=== OVERALL S1-S5 BENCHMARK (8 Train x 20 Eval Seeds) ===")
    for m in methods_all:
        o = summary["overall_S1_S5"][m]
        r = o["R_total"]
        sc_str = " ".join(f"{sc[:2]}:{summary['per_scenario'][sc][m]['R_total']:+6.1f}" for sc in main_scenarios)
        l2 = summary["per_scenario"]["S4b_Lag2_Deploy"][m]["R_total"]
        print(
            f"{m:16s} | Ov={r['mean']:+6.1f} (ev={r['sd_ev']:4.1f}, tr={r['sd_tr']:4.1f}) | "
            f"{sc_str} | L2:{l2:+6.1f} | SLA={o['sla_pct']['mean']:4.1f}% Pwr={o['power']['mean']:.3f} P95={o['p95_ms']['mean']:5.1f}ms"
        )

    print("\n=== PHASE 4 GO/NO-GO GATE AUDIT ===")
    for gname, gval in summary["gates"].items():
        print(f"  {gname}: {'PASS' if gval['pass'] else 'FAIL'} -> {json.dumps(gval)}")


if __name__ == "__main__":
    main()
