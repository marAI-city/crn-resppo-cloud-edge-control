"""STEP 1 Audit & Minimal Addition Script (Zero Retraining of Existing Checkpoints):
1. Evaluates deterministic Safe_4D_RLS_MPC (4D RLS-MPC + exact 3-rule Pi_guard) across:
   - Primary DES S1-S5 + S4b (20 eval seeds), updating data/des_benchmark_8seed.csv & results/des_benchmark_summary.json
     with Holm-Bonferroni correction across all 13 non-ablation baselines.
   - Independent SimPy 4.1.2 (C1 1:1 2s ClarkNet & C2 Outage, 15 eval seeds) + Cold-Start ratio sensitivity,
     updating results/simpy_cross_validation.json.
   - Isolated single-thread CPU latency (OMP/OPENBLAS/MKL=1), updating results/des_vv_audits.json.
2. Logs exact 10-update bin CRN VRF trajectory (updates 1-10, 11-20, 21-30, 31-40, 41-50) for the exact
   8-seed CRN-ResPPO training sequence (read-only verification; does not overwrite saved checkpoints).
3. Verifies all 38 DOIs in manuscript/references.bib live via CrossRef/DataCite REST APIs.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import os
import pathlib
import re
import sys
import time
import urllib.request
import numpy as np
import pandas as pd
from scipy.stats import levene, mannwhitneyu, wilcoxon

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cloud_edge_des.simulator import (
    ACTION_DIM,
    CloudEdgeDESPlant,
    DESTelemetry,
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
    GaussianMLPActorCritic,
    InnovationGatedResidualController,
)
from cloud_edge_des.simpy_cross_engine import SimPyCrossEnginePlant
import run_des_benchmark as rdb


def eval_safe_4d_primary(traces: dict) -> list[dict]:
    scenarios = make_evaluation_scenarios(traces)
    rows = []
    for es in rdb.EVAL_SEEDS:
        for sc_idx, sc in enumerate(scenarios):
            ctrl = DelayAlignedRLSMPC(
                use_delay_align=True,
                multi_obj=True,
                economic_power=False,
                use_guardrail=True,
                use_emergency_dvfs=True,
            )
            ctrl.reset()
            plant = CloudEdgeDESPlant(
                seed=800_000 + 1000 * es + 50 * sc_idx,
                quantize_hw=sc["quantize_hw"],
                dur_cdf_table=sc["dur_q"],
            )
            T = len(sc["trace"])
            lag = sc["lag"]
            tbuf = deque([None] * (lag + 1), maxlen=lag + 1)
            prev_u = np.zeros(ACTION_DIM)
            prev_rep = 6
            r_tot = r_sla = r_cost = r_tail = r_smooth = 0.0
            sla_h, p95_h, p99_h, pwr_h, shed_h = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
            u_h = np.zeros((T, ACTION_DIM))
            ovld_steps = thrash_steps = dvfs_sw_steps = rep_chg_steps = rep_chg_mag = 0

            for k in range(T):
                u = ctrl.act(tbuf[0])
                lm = sc["load_fn"](k, float(sc["trace"][k]))
                ntel = plant.step(
                    k, lm, u,
                    job_scale=sc["job_scale_fn"](k),
                    edge_cores_mult=sc["edge_cap_fn"](k),
                    cloud_wan_ms=sc["wan_fn"](k),
                )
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
                "scenario": sc["name"], "method": "Safe_4D_RLS_MPC", "train_seed": 0, "eval_seed": es,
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


def eval_safe_4d_simpy_and_coldstart(traces: dict) -> tuple[dict, dict]:
    c2 = traces["clark_2s"]
    roll2 = np.convolve(c2, np.ones(60) / 60.0, mode="valid")
    idx2 = int(np.argsort(roll2)[int(0.90 * len(roll2))])
    seg2 = np.maximum(0.35, c2[idx2 : idx2 + 60].copy() / max(1.0, float(np.median(c2[idx2 : idx2 + 60]))))

    c10 = traces["clark_10s"]
    seg10 = np.maximum(0.35, c10[23239 : 23239 + 60].copy() / max(1.0, float(np.median(c10[23239 : 23239 + 60]))))
    dur_q = traces["clark_dur_q"]

    c1_rets, c2_rets, c1_sla, c1_pwr, c2_sla, c2_pwr = [], [], [], [], [], []
    for es in range(15):
        # C1 1:1 2s
        ctrl = DelayAlignedRLSMPC(use_delay_align=True, multi_obj=True, economic_power=False, use_guardrail=True)
        ctrl.reset()
        pl = SimPyCrossEnginePlant(seed=910_000 + es, dur_cdf_table=dur_q)
        pu = np.zeros(ACTION_DIM); tel = None; rt = 0.0; sl, pw = [], []
        for k in range(len(seg2)):
            u = ctrl.act(tel)
            tel = pl.step(k, float(seg2[k]), u, job_scale=1.0, edge_cores_mult=1.0, cloud_wan_ms=42.0)
            rt += compute_step_reward(tel, u, pu)["r_total"]
            sl.append(tel.sla_rate * 100.0); pw.append(tel.power_total); pu = u.copy()
        c1_rets.append(rt); c1_sla.append(float(np.mean(sl))); c1_pwr.append(float(np.mean(pw)))

        # C2 Outage
        ctrl2 = DelayAlignedRLSMPC(use_delay_align=True, multi_obj=True, economic_power=False, use_guardrail=True)
        ctrl2.reset()
        pl2 = SimPyCrossEnginePlant(seed=920_000 + es, dur_cdf_table=dur_q)
        pu = np.zeros(ACTION_DIM); tel = None; rt2 = 0.0; sl2, pw2 = [], []
        for k in range(len(seg10)):
            u = ctrl2.act(tel)
            cap = 0.25 if k >= 20 else 1.0
            wan = 50.0 if k >= 45 else 42.0
            lm = float(seg10[k]) * (1.25 if k >= 20 else 1.0)
            tel = pl2.step(k, lm, u, job_scale=1.05 if k >= 20 else 1.0, edge_cores_mult=cap, cloud_wan_ms=wan)
            rt2 += compute_step_reward(tel, u, pu)["r_total"]
            sl2.append(tel.sla_rate * 100.0); pw2.append(tel.power_total); pu = u.copy()
        c2_rets.append(rt2); c2_sla.append(float(np.mean(sl2))); c2_pwr.append(float(np.mean(pw2)))

    simpy_entry = {
        "C1_ClarkNet_1x_Return": round(float(np.mean(c1_rets)), 2),
        "C1_SLA_pct": round(float(np.mean(c1_sla)), 2),
        "C1_Power": round(float(np.mean(c1_pwr)), 3),
        "C2_ClarkNet_Outage_Return": round(float(np.mean(c2_rets)), 2),
        "C2_SLA_pct": round(float(np.mean(c2_sla)), 2),
        "C2_Power": round(float(np.mean(c2_pwr)), 3),
        "Mean_SimPy_Return": round(float(0.5 * (np.mean(c1_rets) + np.mean(c2_rets))), 2),
        "SD_tr": 0.0,
        "c1_rets": c1_rets,
        "c2_rets": c2_rets,
    }

    # Cold-start sensitivity on Azure Day 9 burst
    az_burst = traces["azure_test_1min"][2475:2555].copy() * 0.42
    dur_te = traces["dur_q_test"]
    cs = {}
    for tb in (0.5, 1.0, 2.0):
        rets = []
        for es in range(10):
            ctrl = DelayAlignedRLSMPC(use_delay_align=True, multi_obj=True, economic_power=False, use_guardrail=True)
            ctrl.reset()
            pl = CloudEdgeDESPlant(seed=950_000 + es, cold_start_sec=tb, dur_cdf_table=dur_te)
            pu = np.zeros(ACTION_DIM); tel = None; rt = 0.0
            for k in range(len(az_burst)):
                u = ctrl.act(tel)
                tel = pl.step(k, float(az_burst[k]), u, job_scale=1.15 if k >= 25 else 1.0)
                rt += compute_step_reward(tel, u, pu)["r_total"]; pu = u.copy()
            rets.append(rt)
        cs[f"tboot_{tb:.1f}s"] = round(float(np.mean(rets)), 2)

    return simpy_entry, cs


def eval_safe_4d_cpu() -> dict:
    dummy_tel = DESTelemetry(
        step_idx=10, sla_rate=0.92, p95_ms=138.0, p99_ms=165.0, mean_ms=64.0,
        power_edge=0.98, power_cloud=0.84, power_total=1.82,
        edge_util=0.71, cloud_util=0.58, shed_rate=0.0,
        active_replicas=6, n_requests=320, edge_cores_ratio=1.0,
    )
    c = DelayAlignedRLSMPC(use_delay_align=True, multi_obj=True, economic_power=False, use_guardrail=True)
    c.reset()
    ts = np.zeros(500, dtype=np.float64)
    for i in range(500):
        t0 = time.perf_counter()
        c.act(dummy_tel)
        ts[i] = (time.perf_counter() - t0) * 1000.0
    st = ts[50:]
    return {"median_ms": round(float(np.median(st)), 4), "p95_ms": round(float(np.percentile(st, 95)), 4)}


def _replay_vrf_seed(args: tuple) -> dict:
    """Exact read-only replay of CRN-ResPPO training for one seed to log 10-update bin VRF trajectories."""
    seed, train_trace, dur_q_train = args
    rng = np.random.default_rng(seed)
    gamma, lam_gae, T = 0.95, 0.92, 50
    num_updates, eps_per_upd = 50, 4
    policy = GaussianMLPActorCritic(STATE_DIM + ACTION_DIM, ACTION_DIM, hidden=32, seed=seed)
    policy.zero_init_residual_head(log_std=-1.10)
    raw_rets, base_rets, diff_rets = [], [], []

    for upd in range(1, num_updates + 1):
        buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D = [], [], [], [], [], []
        for ep_i in range(eps_per_upd):
            ep_seed = int(rng.integers(0, 10_000_000))
            cfg = rdb._sample_train_ep(rng, train_trace, T=T, burst_mode=(ep_i % 2 == 1))
            r_base = rdb._rollout_mpc_twin(cfg, ep_seed, dur_q_train, sync_crn=True)
            plant = CloudEdgeDESPlant(seed=ep_seed, sync_crn=True, quantize_hw=cfg["quant"], dur_cdf_table=dur_q_train)
            ctrl = InnovationGatedResidualController(policy)
            ctrl.reset()
            tbuf = deque([None] * (cfg["lag"] + 1), maxlen=cfg["lag"] + 1)
            prev_u = np.zeros(ACTION_DIM)
            sla_ema = prev_err = 0.0; prev_eu = prev_cu = 0.5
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
                    err_d = err - prev_err; prev_err = err
                    de_u = obs.edge_util - prev_eu; dc_u = obs.cloud_util - prev_cu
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
                ctrl.mpc.u_history[ctrl.mpc.step_counter] = u_app.copy(); ctrl.mpc.step_counter += 1
                ntel = plant.step(k, lm, u_app, job_scale=js, edge_cores_mult=cap, cloud_wan_ms=wan)
                rw = compute_step_reward(ntel, u_app, prev_u)["r_total"]
                r_prop[k] = rw
                buf_S.append(st); buf_A.append(act); buf_LP.append(lp)
                buf_R.append(rw - float(r_base[k])); buf_V.append(val); buf_D.append(1.0 if k == T - 1 else 0.0)
                tbuf.append(ntel); prev_u = u_app.copy()
            raw_rets.append(float(np.sum(r_prop)))
            base_rets.append(float(np.sum(r_base)))
            diff_rets.append(float(np.sum(r_prop - r_base)))

        S, A, old_lp, R, V, D = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D))
        adv, gae = np.zeros_like(R), 0.0
        for t in reversed(range(len(R))):
            nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
            gae = (R[t] + gamma * nv * (1.0 - D[t]) - V[t]) + gamma * lam_gae * (1.0 - D[t]) * gae
            adv[t] = gae
        lr = 1.0e-3 * max(0.20, 1.0 - upd / (num_updates * 1.15))
        policy.ppo_update(S, A, old_lp, adv + V, adv, clip_eps=0.20, lr=lr, epochs=4, ent_coef=0.002, max_grad_norm=0.5, target_kl=0.03)

    return {"seed": seed, "raw": raw_rets, "base": base_rets, "diff": diff_rets}


def verify_all_38_dois() -> list[dict]:
    bib = (ROOT / "manuscript" / "references.bib").read_text(encoding="utf-8")
    out = []
    for m in re.finditer(r"@\w+\{([^,]+),.*?doi\s*=\s*\{([^}]+)\}", bib, re.S):
        key, doi = m.group(1).strip(), m.group(2).strip()
        ok = False
        status = ""
        url = f"https://api.crossref.org/works/{doi}" if not doi.startswith("10.48550/") else f"https://api.datacite.org/dois/{doi}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SIMPAT-Audit/1.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                ok = (r.status == 200)
                status = str(r.status)
        except Exception as e:
            status = str(e)
        out.append({"key": key, "doi": doi, "ok": ok, "status": status})
    return out


def main() -> None:
    t0 = time.perf_counter()
    traces = load_real_traces()

    print("[1/4] Evaluating Safe_4D_RLS_MPC on primary DES (6 scenarios x 20 eval seeds)...", flush=True)
    s4d_rows = eval_safe_4d_primary(traces)
    df = pd.read_csv(ROOT / "data" / "des_benchmark_8seed.csv")
    df = df[df["method"] != "Safe_4D_RLS_MPC"]
    df = pd.concat([df, pd.DataFrame(s4d_rows)], ignore_index=True)
    df.to_csv(ROOT / "data" / "des_benchmark_8seed.csv", index=False)

    # Recompute des_benchmark_summary.json with Safe_4D_RLS_MPC & 13 non-ablation baselines
    bm = json.loads((ROOT / "results" / "des_benchmark_summary.json").read_text(encoding="utf-8"))
    all6_scenarios = [
        "S1_Azure_Diurnal", "S2_Azure_FlashCrowd", "S3_EdgeOutage_OOD",
        "S4_Deploy_Lag1", "S4b_Deploy_Lag2", "S5_NASA_External",
    ]
    lagfree_scenarios = ["S1_Azure_Diurnal", "S2_Azure_FlashCrowd", "S3_EdgeOutage_OOD", "S5_NASA_External"]
    lagged_scenarios = ["S4_Deploy_Lag1", "S4b_Deploy_Lag2"]
    det_methods = [
        "Static", "Threshold_HPA", "PID",
        "Smooth_MPC", "Safe_Smooth_MPC", "4D_RLS_MPC", "Safe_4D_RLS_MPC",
        "Economic_MPC", "Safe_Economic_MPC",
    ]
    abl_methods = ["Abl_NoInnovGate", "Abl_NoGuardrail", "Abl_NoEmergDVFS", "Abl_NoDelayAlign", "Abl_NoSlewFilter"]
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
            out_b[m] = {k: {"mean": round(float(ev[k].mean()), 3), "sd_ev": round(float(ev[k].std(ddof=1)), 3)} for k in metrics}
            out_b[m]["R_total"]["sd_tr"] = round(float(tr.std(ddof=1)) if len(tr) > 1 else 0.0, 3)
            out_b[m]["R_total"]["worst_tr"] = round(float(tr.min()), 3)
        return out_b

    bm["overall_All6"] = _agg_block(df[df["scenario"].isin(all6_scenarios)])
    bm["subtotal_LagFree"] = _agg_block(df[df["scenario"].isin(lagfree_scenarios)])
    bm["subtotal_Lagged"] = _agg_block(df[df["scenario"].isin(lagged_scenarios)])
    bm["per_scenario"] = {}
    for sc in all6_scenarios:
        bm["per_scenario"][sc] = {}
        sub_s = df[df["scenario"] == sc]
        for m in methods_all:
            sm = sub_s[sub_s["method"] == m]
            ev = sm.groupby("eval_seed")[["R_total", "sla_pct", "power", "p95_ms", "ovld_pct", "thrash_pct", "rep_churn_pct", "dvfs_switch_pct"]].mean()
            tr = sm.groupby("train_seed")["R_total"].mean()
            bm["per_scenario"][sc][m] = {
                "R_total": round(float(ev["R_total"].mean()), 2),
                "sd_ev": round(float(ev["R_total"].std(ddof=1)), 2),
                "sd_tr": round(float(tr.std(ddof=1)) if len(tr) > 1 else 0.0, 2),
                "sla_pct": round(float(ev["sla_pct"].mean()), 2),
                "power": round(float(ev["power"].mean()), 3),
                "p95_ms": round(float(ev["p95_ms"].mean()), 1),
                "rep_churn_pct": round(float(ev["rep_churn_pct"].mean()), 1),
                "dvfs_switch_pct": round(float(ev["dvfs_switch_pct"].mean()), 1),
            }

    df_all6 = df[df["scenario"].isin(all6_scenarios)]
    crn_ev = df_all6[df_all6["method"] == "CRN_ResPPO_20k"].groupby("eval_seed")[["R_total", "power", "sla_pct", "p95_ms", "rep_churn_pct"]].mean()
    crn_tr = df_all6[df_all6["method"] == "CRN_ResPPO_20k"].groupby("train_seed")["R_total"].mean().to_numpy(dtype=np.float64)
    bm["eval_seed_tests_All6"] = {}
    bm["train_seed_tests_All6"] = {}
    for comp in [m for m in methods_all if m != "CRN_ResPPO_20k"]:
        c_ev = df_all6[df_all6["method"] == comp].groupby("eval_seed")[["R_total", "power", "sla_pct", "p95_ms", "rep_churn_pct"]].mean()
        bm["eval_seed_tests_All6"][comp] = {k: rdb._paired_wilcoxon(crn_ev[k], c_ev[k]) for k in ["R_total", "power", "sla_pct", "p95_ms", "rep_churn_pct"]}
        c_tr = df_all6[df_all6["method"] == comp].groupby("train_seed")["R_total"].mean().to_numpy(dtype=np.float64)
        bm["train_seed_tests_All6"][comp] = rdb._train_seed_tests(crn_tr, c_tr)
    rdb._apply_holm_bonferroni(bm["eval_seed_tests_All6"], metric="R_total")
    (ROOT / "results" / "des_benchmark_summary.json").write_text(json.dumps(bm, indent=2), encoding="utf-8")

    o4 = bm["overall_All6"]["Safe_4D_RLS_MPC"]
    ev4 = bm["eval_seed_tests_All6"]["Safe_4D_RLS_MPC"]["R_total"]
    tr4 = bm["train_seed_tests_All6"]["Safe_4D_RLS_MPC"]
    print(f"  Safe_4D_RLS_MPC All6={o4['R_total']['mean']:+.2f} (ev={o4['R_total']['sd_ev']:.1f}) | LagFree={bm['subtotal_LagFree']['Safe_4D_RLS_MPC']['R_total']['mean']:+.1f} Lagged={bm['subtotal_Lagged']['Safe_4D_RLS_MPC']['R_total']['mean']:+.1f}", flush=True)
    print(f"  SLA={o4['sla_pct']['mean']:.1f}% P95={o4['p95_ms']['mean']:.1f}ms Pwr={o4['power']['mean']:.3f} RepCh={o4['rep_churn_pct']['mean']:.1f}% DVFS={o4['dvfs_switch_pct']['mean']:.1f}% Thr={o4['thrash_pct']['mean']:.1f}%", flush=True)
    print(f"  CRN vs Safe_4D_RLS_MPC: dR={ev4['delta']:+.2f}, p_raw={ev4['p']:.3e}, p_Holm={ev4['p_holm']:.3e}, dz={ev4['dz']:+.2f}, p_tr={tr4['p_mean']:.3e}", flush=True)
    for sc in all6_scenarios:
        v = bm["per_scenario"][sc]["Safe_4D_RLS_MPC"]
        print(f"    {sc:20s}: R={v['R_total']:+7.2f} (SLA={v['sla_pct']:5.1f}%, Pwr={v['power']:.3f})", flush=True)

    print("\n[2/4] Evaluating Safe_4D_RLS_MPC on SimPy 4.1.2 + Cold-Start + CPU Latency...", flush=True)
    sp_entry, cs_entry = eval_safe_4d_simpy_and_coldstart(traces)
    cpu_entry = eval_safe_4d_cpu()

    # Recompute SimPy Wilcoxon CRN vs Safe_4D_RLS_MPC
    sp = json.loads((ROOT / "results" / "simpy_cross_validation.json").read_text(encoding="utf-8"))
    # Compute CRN per-eval-seed on SimPy to get exact paired Wilcoxon vs Safe_4D_RLS_MPC
    c2 = traces["clark_2s"]
    roll2 = np.convolve(c2, np.ones(60) / 60.0, mode="valid")
    idx2 = int(np.argsort(roll2)[int(0.90 * len(roll2))])
    seg2 = np.maximum(0.35, c2[idx2 : idx2 + 60].copy() / max(1.0, float(np.median(c2[idx2 : idx2 + 60]))))
    c10 = traces["clark_10s"]
    seg10 = np.maximum(0.35, c10[23239 : 23239 + 60].copy() / max(1.0, float(np.median(c10[23239 : 23239 + 60]))))
    dur_q = traces["clark_dur_q"]
    npz = np.load(ROOT / "data" / "des_policies_8seed.npz")
    crn_comb_mat = []
    for ts in rdb.TRAIN_SEEDS:
        pref = f"crn_resppo_20k__s{ts}__"
        w = {k[len(pref):]: npz[k] for k in npz.files if k.startswith(pref)}
        p = GaussianMLPActorCritic(STATE_DIM + ACTION_DIM, ACTION_DIM, hidden=32); p.load_weights(w)
        r_ev = []
        for es in range(15):
            c_a = InnovationGatedResidualController(p); c_a.reset()
            pl_a = SimPyCrossEnginePlant(seed=910_000 + es, dur_cdf_table=dur_q)
            pu = np.zeros(ACTION_DIM); tel = None; r1 = 0.0
            for k in range(len(seg2)):
                u = c_a.act(tel); tel = pl_a.step(k, float(seg2[k]), u, 1.0, 1.0, 42.0); r1 += compute_step_reward(tel, u, pu)["r_total"]; pu = u.copy()
            c_b = InnovationGatedResidualController(p); c_b.reset()
            pl_b = SimPyCrossEnginePlant(seed=920_000 + es, dur_cdf_table=dur_q)
            pu = np.zeros(ACTION_DIM); tel = None; r2 = 0.0
            for k in range(len(seg10)):
                u = c_b.act(tel)
                tel = pl_b.step(k, float(seg10[k]) * (1.25 if k >= 20 else 1.0), u, 1.05 if k >= 20 else 1.0, 0.25 if k >= 20 else 1.0, 50.0 if k >= 45 else 42.0)
                r2 += compute_step_reward(tel, u, pu)["r_total"]; pu = u.copy()
            r_ev.append(0.5 * (r1 + r2))
        crn_comb_mat.append(r_ev)
    crn_ev_simpy = np.mean(crn_comb_mat, axis=0)
    s4d_ev_simpy = 0.5 * (np.array(sp_entry["c1_rets"]) + np.array(sp_entry["c2_rets"]))
    diff_sp = crn_ev_simpy - s4d_ev_simpy
    _, p_sp = wilcoxon(diff_sp)

    sp["simpy_cross_engine"]["Safe_4D_RLS_MPC"] = {k: v for k, v in sp_entry.items() if k not in ("c1_rets", "c2_rets")}
    sp["simpy_wilcoxon_vs_crn"]["Safe_4D_RLS_MPC"] = {"delta": round(float(diff_sp.mean()), 2), "p": float(p_sp)}
    for tb_k, val in cs_entry.items():
        sp["coldstart_sensitivity"][tb_k]["Safe_4D_RLS_MPC"] = val
    (ROOT / "results" / "simpy_cross_validation.json").write_text(json.dumps(sp, indent=2), encoding="utf-8")

    vv = json.loads((ROOT / "results" / "des_vv_audits.json").read_text(encoding="utf-8"))
    vv["cpu_scalability"]["production_controllers"]["Safe_4D_RLS_MPC"] = cpu_entry
    (ROOT / "results" / "des_vv_audits.json").write_text(json.dumps(vv, indent=2), encoding="utf-8")
    print(f"  SimPy Safe_4D_RLS_MPC: C1={sp_entry['C1_ClarkNet_1x_Return']:+.2f} (SLA={sp_entry['C1_SLA_pct']:.1f}%, Pwr={sp_entry['C1_Power']:.3f}), C2={sp_entry['C2_ClarkNet_Outage_Return']:+.2f} (SLA={sp_entry['C2_SLA_pct']:.1f}%), Mean={sp_entry['Mean_SimPy_Return']:+.2f} | CRN vs Safe_4D: delta={diff_sp.mean():+.2f}, p={p_sp:.4f}", flush=True)
    print(f"  ColdStart Safe_4D_RLS_MPC: {cs_entry} | CPU: {cpu_entry}", flush=True)

    print("\n[3/4] Replaying exact 8-seed CRN training trajectory for 10-update bin VRFs (1-10..41-50)...", flush=True)
    jobs = [(s, traces["azure_train_1min"], traces["dur_q_train"]) for s in rdb.TRAIN_SEEDS]
    with ProcessPoolExecutor(max_workers=8) as ex:
        res_vrf = list(ex.map(_replay_vrf_seed, jobs))

    bins = [(0, 40, "u1-10"), (40, 80, "u11-20"), (80, 120, "u21-30"), (120, 160, "u31-40"), (160, 200, "u41-50"), (0, 200, "u1-50_all")]
    vrf_table = {}
    for lo, hi, lbl in bins:
        rhos, vbs, vds, vrfs = [], [], [], []
        for item in res_vrf:
            r = np.array(item["raw"][lo:hi])
            b = np.array(item["base"][lo:hi])
            d = np.array(item["diff"][lo:hi])
            vb = float(np.var(r, ddof=1))
            vd = float(np.var(d, ddof=1))
            rho = float(np.corrcoef(r, b)[0, 1])
            rhos.append(rho); vbs.append(vb); vds.append(vd); vrfs.append(vb / max(1e-9, vd))
        vrf_table[lbl] = {
            "mean_rho": round(float(np.mean(rhos)), 3),
            "mean_var_RB": round(float(np.mean(vbs)), 1),
            "mean_var_diff": round(float(np.mean(vds)), 1),
            "vrf_mean_of_ratios": round(float(np.mean(vrfs)), 2),
            "vrf_ratio_of_means": round(float(np.mean(vbs) / max(1e-9, np.mean(vds))), 2),
            "vrf_median": round(float(np.median(vrfs)), 2),
        }
        print(f"  {lbl:10s}: rho={vrf_table[lbl]['mean_rho']:.3f} | Var(RB)={vrf_table[lbl]['mean_var_RB']:7.1f} | Var(diff)={vrf_table[lbl]['mean_var_diff']:6.1f} | VRF(mean-of-ratios)={vrf_table[lbl]['vrf_mean_of_ratios']:5.2f}x | VRF(ratio-of-means)={vrf_table[lbl]['vrf_ratio_of_means']:5.2f}x | med={vrf_table[lbl]['vrf_median']:5.2f}x", flush=True)
    (ROOT / "results" / "vrf_10upd_bins.json").write_text(json.dumps(vrf_table, indent=2), encoding="utf-8")

    print("\n[4/4] Live CrossRef/DataCite verification of all 38 DOIs in manuscript/references.bib...", flush=True)
    doi_res = verify_all_38_dois()
    bad_dois = [d for d in doi_res if not d["ok"]]
    print(f"  Verified {len(doi_res) - len(bad_dois)}/{len(doi_res)} DOIs OK | Bad DOIs: {bad_dois}", flush=True)
    (ROOT / "results" / "doi_live_audit_38.json").write_text(json.dumps(doi_res, indent=2), encoding="utf-8")
    print(f"\nSTEP 1 additions completed in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
