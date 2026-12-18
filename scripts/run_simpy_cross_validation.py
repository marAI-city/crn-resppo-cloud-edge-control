"""Independent Zero-Shot Cross-Simulator Validation (SimPy 4.1.2) + Cold-Start/Time-Scale Sensitivity Audit.

Evaluates the exact 8-seed trained policies (ZERO retraining!) across:
1. SimPy 4.1.2 Cross-Framework Engine (SimPyCrossEnginePlant):
   - Processor Sharing (PS) scheduling (vs. FIFO in primary DES)
   - 2-stage serial microservice chain (Edge Gateway -> Compute/DB)
   - Stochastic Log-Normal container cold-start delay (mean=1.0s, sigma=0.35s)
   - External non-Azure ClarkNet 1995 HTTP trace at real-time 2s (1:1) and 10s resolution,
     both Nominal (C1_SimPy_ClarkNet_1x) and Outage+Burst (C2_SimPy_ClarkNet_Outage)!
2. Cold-Start Ratio Sensitivity Audit (t_boot in {0.5s, 1.0s, 2.0s} on primary DES):
   - Verifies controller ranking invariance across 4x variation in cold-start-to-epoch ratio!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import pathlib
import sys
import time
import numpy as np
from scipy.stats import wilcoxon

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cloud_edge_des.simulator import (
    ACTION_DIM,
    CloudEdgeDESPlant,
    STATE_DIM,
    compute_step_reward,
    load_real_traces,
)
from cloud_edge_des.simpy_cross_engine import SimPyCrossEnginePlant
from cloud_edge_des.controllers import (
    DelayAlignedRLSMPC,
    FrameStackedPPOController,
    GaussianMLPActorCritic,
    InnovationGatedResidualController,
    MultiLoopPID,
    ThresholdHPA,
)

TRAIN_SEEDS = [101, 202, 303, 404, 505, 606, 707, 808]
EVAL_SEEDS = list(range(15))


def _make_ctrl(spec: str, w: dict | None):
    if spec == "Threshold_HPA":
        return ThresholdHPA()
    if spec == "PID":
        return MultiLoopPID()
    if spec == "Smooth_MPC":
        return DelayAlignedRLSMPC(use_delay_align=True, economic_power=False, use_guardrail=False)
    if spec == "Economic_MPC":
        return DelayAlignedRLSMPC(use_delay_align=True, economic_power=True, use_guardrail=False)
    if spec == "Safe_Economic_MPC":
        return DelayAlignedRLSMPC(use_delay_align=True, economic_power=True, use_guardrail=True)
    if spec in ("FS_PPO_20k", "FS_PPO_100k"):
        p = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64)
        p.load_weights(w)
        return FrameStackedPPOController(p, stack_len=4)
    p = GaussianMLPActorCritic(STATE_DIM + ACTION_DIM, ACTION_DIM, hidden=32)
    p.load_weights(w)
    return InnovationGatedResidualController(p)


def _eval_simpy_job(args: tuple) -> dict:
    spec, tseed, w, clark_2s_seg, clark_10s_seg, clark_dur_q = args
    T = len(clark_2s_seg)
    res_c1, res_c2 = [], []
    sla_c1, pwr_c1, sla_c2, pwr_c2 = [], [], [], []

    for es in EVAL_SEEDS:
        # C1: 1:1 REAL-TIME 2-second ClarkNet HTTP trace (ZERO time compression!) on SimPy PS + 2-stage + LogNormal boot
        ctrl = _make_ctrl(spec, w); ctrl.reset()
        plant = SimPyCrossEnginePlant(seed=910_000 + es, dur_cdf_table=clark_dur_q)
        prev_u = np.zeros(ACTION_DIM)
        tel = None
        rt = 0.0
        s_l, p_l = [], []
        for k in range(T):
            u = ctrl.act(tel)
            tel = plant.step(k, float(clark_2s_seg[k]), u, job_scale=1.0, edge_cores_mult=1.0, cloud_wan_ms=42.0)
            rt += compute_step_reward(tel, u, prev_u)["r_total"]
            s_l.append(tel.sla_rate * 100.0); p_l.append(tel.power_total)
            prev_u = u.copy()
        res_c1.append(rt); sla_c1.append(float(np.mean(s_l))); pwr_c1.append(float(np.mean(p_l)))

        # C2: ClarkNet 10s trace + 75% Edge Outage on SimPy PS + 2-stage + LogNormal boot
        ctrl2 = _make_ctrl(spec, w); ctrl2.reset()
        plant2 = SimPyCrossEnginePlant(seed=920_000 + es, dur_cdf_table=clark_dur_q)
        prev_u = np.zeros(ACTION_DIM)
        tel = None
        rt2 = 0.0
        s2_l, p2_l = [], []
        for k in range(T):
            u = ctrl2.act(tel)
            cap = 0.25 if k >= 20 else 1.0
            wan = 50.0 if k >= 45 else 42.0
            lm = float(clark_10s_seg[k]) * (1.25 if k >= 20 else 1.0)
            tel = plant2.step(k, lm, u, job_scale=1.05 if k >= 20 else 1.0, edge_cores_mult=cap, cloud_wan_ms=wan)
            rt2 += compute_step_reward(tel, u, prev_u)["r_total"]
            s2_l.append(tel.sla_rate * 100.0); p2_l.append(tel.power_total)
            prev_u = u.copy()
        res_c2.append(rt2); sla_c2.append(float(np.mean(s2_l))); pwr_c2.append(float(np.mean(p2_l)))

    return {
        "spec": spec, "train_seed": tseed,
        "c1_rets": res_c1, "c2_rets": res_c2,
        "c1_sla": float(np.mean(sla_c1)), "c1_pwr": float(np.mean(pwr_c1)),
        "c2_sla": float(np.mean(sla_c2)), "c2_pwr": float(np.mean(pwr_c2)),
    }


def _run_coldstart_sensitivity(traces: dict, npz) -> dict:
    """Verify controller ranking stability across 4x variation in cold-start-to-epoch ratio (t_boot in {0.5, 1.0, 2.0}s)."""
    az_burst = traces["azure_test_1min"][2475:2555].copy() * 0.42
    dur_q = traces["dur_q_test"]
    out = {}
    for tb in (0.5, 1.0, 2.0):
        out[f"tboot_{tb:.1f}s"] = {}
        for spec, mkey in [
            ("Smooth_MPC", None),
            ("Economic_MPC", None),
            ("Safe_Economic_MPC", None),
            ("FS_PPO_100k", "fs_ppo_100k"),
            ("Std_ResPPO_20k", "std_resppo_20k"),
            ("CRN_ResPPO_20k", "crn_resppo_20k"),
        ]:
            seeds = [0] if mkey is None else TRAIN_SEEDS
            rets = []
            for ts in seeds:
                w = None if mkey is None else {k[len(f"{mkey}__s{ts}__"):]: npz[k] for k in npz.files if k.startswith(f"{mkey}__s{ts}__")}
                for es in range(10):
                    ctrl = _make_ctrl(spec, w); ctrl.reset()
                    plant = CloudEdgeDESPlant(seed=950_000 + es, cold_start_sec=tb, dur_cdf_table=dur_q)
                    prev_u = np.zeros(ACTION_DIM)
                    tel = None
                    rt = 0.0
                    for k in range(len(az_burst)):
                        u = ctrl.act(tel)
                        tel = plant.step(k, float(az_burst[k]), u, job_scale=1.15 if k >= 25 else 1.0)
                        rt += compute_step_reward(tel, u, prev_u)["r_total"]
                        prev_u = u.copy()
                    rets.append(rt)
            out[f"tboot_{tb:.1f}s"][spec] = round(float(np.mean(rets)), 2)
    return out


def main():
    t0 = time.perf_counter()
    traces = load_real_traces()
    npz = np.load(ROOT / "data" / "des_policies_8seed.npz")

    # ClarkNet 1995 real 2-second (1:1 exact real-time!) and 10-second windows (60 epochs)
    c2 = traces["clark_2s"]
    roll2 = np.convolve(c2, np.ones(60) / 60.0, mode="valid")
    idx2 = int(np.argsort(roll2)[int(0.90 * len(roll2))])
    seg2 = c2[idx2 : idx2 + 60].copy()
    seg2 = np.maximum(0.35, seg2 / max(1.0, float(np.median(seg2))))

    c10 = traces["clark_10s"]
    seg10 = c10[23239 : 23239 + 60].copy()
    seg10 = np.maximum(0.35, seg10 / max(1.0, float(np.median(seg10))))
    dur_q = traces["clark_dur_q"]

    jobs = []
    for det in ("Threshold_HPA", "PID", "Smooth_MPC", "Economic_MPC", "Safe_Economic_MPC"):
        jobs.append((det, 0, None, seg2, seg10, dur_q))
    for spec, mkey in [
        ("FS_PPO_20k", "fs_ppo_20k"),
        ("FS_PPO_100k", "fs_ppo_100k"),
        ("Std_ResPPO_20k", "std_resppo_20k"),
        ("CRN_ResPPO_20k", "crn_resppo_20k"),
    ]:
        for ts in TRAIN_SEEDS:
            pref = f"{mkey}__s{ts}__"
            w = {k[len(pref):]: npz[k] for k in npz.files if k.startswith(pref)}
            jobs.append((spec, ts, w, seg2, seg10, dur_q))

    print(f"[1/2] Running Independent SimPy 4.1.2 Zero-Shot Cross-Engine Validation ({len(jobs)} jobs x {len(EVAL_SEEDS)} eval seeds)...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        raw = list(ex.map(_eval_simpy_job, jobs))

    by_spec: dict[str, list[dict]] = {}
    for item in raw:
        by_spec.setdefault(item["spec"], []).append(item)

    simpy_summary = {}
    ev_c1_by_spec = {}
    ev_c2_by_spec = {}
    for spec, items in by_spec.items():
        c1_mat = np.array([it["c1_rets"] for it in items])  # (n_train, n_eval)
        c2_mat = np.array([it["c2_rets"] for it in items])
        c1_ev = c1_mat.mean(axis=0)
        c2_ev = c2_mat.mean(axis=0)
        ev_c1_by_spec[spec] = c1_ev
        ev_c2_by_spec[spec] = c2_ev
        comb_tr = 0.5 * (c1_mat.mean(axis=1) + c2_mat.mean(axis=1))
        simpy_summary[spec] = {
            "C1_ClarkNet_1x_Return": round(float(c1_ev.mean()), 2),
            "C1_SLA_pct": round(float(np.mean([it["c1_sla"] for it in items])), 2),
            "C1_Power": round(float(np.mean([it["c1_pwr"] for it in items])), 3),
            "C2_ClarkNet_Outage_Return": round(float(c2_ev.mean()), 2),
            "C2_SLA_pct": round(float(np.mean([it["c2_sla"] for it in items])), 2),
            "C2_Power": round(float(np.mean([it["c2_pwr"] for it in items])), 3),
            "Mean_SimPy_Return": round(float(0.5 * (c1_ev.mean() + c2_ev.mean())), 2),
            "SD_tr": round(float(np.std(comb_tr, ddof=1)) if len(comb_tr) > 1 else 0.0, 2),
        }

    wil_simpy = {}
    crn_comb = 0.5 * (ev_c1_by_spec["CRN_ResPPO_20k"] + ev_c2_by_spec["CRN_ResPPO_20k"])
    for spec in by_spec:
        if spec == "CRN_ResPPO_20k":
            continue
        b_comb = 0.5 * (ev_c1_by_spec[spec] + ev_c2_by_spec[spec])
        d = crn_comb - b_comb
        _, p = wilcoxon(d)
        wil_simpy[spec] = {"delta": round(float(d.mean()), 2), "p": float(p)}

    print("[2/2] Running Cold-Start-to-Epoch Scale Sensitivity Audit (t_boot in {0.5, 1.0, 2.0}s)...", flush=True)
    cold_sens = _run_coldstart_sensitivity(traces, npz)

    out = {
        "simpy_version": __import__("simpy").__version__,
        "simpy_cross_engine": simpy_summary,
        "simpy_wilcoxon_vs_crn": wil_simpy,
        "coldstart_sensitivity": cold_sens,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = ROOT / "results" / "simpy_cross_validation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s")
    print("=== INDEPENDENT SIMPY 4.1.2 ZERO-SHOT CROSS-ENGINE RESULTS ===")
    for k, v in simpy_summary.items():
        print(f"  {k:18s}: Mean={v['Mean_SimPy_Return']:+6.1f} (SD_tr={v['SD_tr']:4.1f}) | C1(1:1 2s)={v['C1_ClarkNet_1x_Return']:+6.1f} (SLA={v['C1_SLA_pct']:4.1f}%, Pwr={v['C1_Power']:.3f}) | C2(Outage)={v['C2_ClarkNet_Outage_Return']:+6.1f} (SLA={v['C2_SLA_pct']:4.1f}%)")
    print("\n=== COLD-START RATIO SENSITIVITY ===")
    print(json.dumps(cold_sens, indent=2))


if __name__ == "__main__":
    main()
