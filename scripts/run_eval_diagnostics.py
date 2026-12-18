import json
import pathlib
import sys
from collections import deque
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cloud_edge_des.simulator import (
    ACTION_DIM,
    CloudEdgeDESPlant,
    STATE_DIM,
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


def main():
    summary = json.loads((ROOT / "results" / "des_benchmark_summary.json").read_text(encoding="utf-8"))

    # 1. Holm-Bonferroni correction across all 9 baseline comparisons vs CRN_ResPPO_20k
    w_items = []
    for name, d in summary["wilcoxon_vs_crn"].items():
        if not name.startswith("Abl_"):
            rt = d["R_total"]
            w_items.append((name, rt["p"], rt["delta"], rt["dz"]))
    w_items.sort(key=lambda x: x[1])
    m = len(w_items)
    holm_out = {}
    print("=== HOLM-BONFERRONI (m=9 baselines vs CRN-ResPPO) ===")
    running_max = 0.0
    for idx, (name, p, diff, dz) in enumerate(w_items):
        p_holm = min(1.0, max(running_max, p * (m - idx)))
        running_max = p_holm
        holm_out[name] = {"diff": diff, "dz": dz, "p_raw": p, "p_holm": p_holm}
        print(f"  {name:20s}: diff={diff:+7.2f}, dz={dz:+5.2f}, p_raw={p:.2e}, p_Holm={p_holm:.2e}")

    # 2. Eval-only per-actuator churn decomposition (NO RETRAINING)
    npz = np.load(ROOT / "data" / "des_policies_8seed.npz", allow_pickle=True)
    en_trace = load_trace(ROOT / "data" / "real_trace_enwiki_202411.csv")
    ja_trace = load_trace(ROOT / "data" / "real_trace_jawiki_202411.csv")
    scenarios = make_evaluation_scenarios(en_trace, ja_trace)  # S1..S5
    eval_seeds = list(range(20))
    train_seeds = [101, 202, 303, 404, 505, 606, 707, 808]

    def load_weights(prefix, ts):
        sub = {}
        tag = f"{prefix.lower()}__s{ts}__"
        for k in npz.files:
            if k.startswith(tag):
                sub[k[len(tag):]] = npz[k]
        if sub:
            return sub
        raise KeyError(f"Cannot find weights for {prefix} seed {ts}; sample keys={npz.files[:8]}")

    def eval_churn(spec, tseeds):
        dvfs_th, rep_th, off_th, shed_th = [], [], [], []
        rep_chg_pct, rep_mag_step = [], []
        for ts in tseeds:
            w = None if ts is None else load_weights(spec, ts)
            for es in eval_seeds:
                for sc_idx, sc in enumerate(scenarios):
                    if spec == "Threshold_HPA":
                        ctrl = ThresholdHPA()
                    elif spec == "PID":
                        ctrl = MultiLoopPID()
                    elif spec == "Smooth_MPC":
                        ctrl = DelayAlignedRLSMPC(use_delay_align=True, multi_obj=False)
                    elif spec == "4D_RLS_MPC":
                        ctrl = DelayAlignedRLSMPC(use_delay_align=True, multi_obj=True)
                    elif spec == "FS_PPO_100k":
                        p = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64)
                        p.load_weights(w)
                        ctrl = FrameStackedPPOController(p, stack_len=4)
                    else:
                        p = GaussianMLPActorCritic(STATE_DIM + ACTION_DIM, ACTION_DIM, hidden=32)
                        p.load_weights(w)
                        ctrl = InnovationGatedResidualController(p, use_innovation_gate=True, use_delay_align=True, use_slew_filter=True)
                    ctrl.reset()
                    plant = CloudEdgeDESPlant(seed=800_000 + 1000 * es + 50 * sc_idx, quantize_hw=sc["quantize_hw"])
                    T = len(sc["trace"])
                    lag = sc["lag"]
                    tbuf = deque([None] * (lag + 1), maxlen=lag + 1)
                    prev_u = np.zeros(ACTION_DIM)
                    prev_rep = 6
                    c_dvfs = c_rep_u = c_off = c_shed = c_rep_int = m_rep_int = 0
                    for k in range(T):
                        u = ctrl.act(tbuf[0])
                        lm = sc["load_fn"](k, float(sc["trace"][k]))
                        ntel = plant.step(k, lm, u, sc["alpha_fn"](k), sc["edge_cap_fn"](k), sc["wan_fn"](k))
                        du = np.abs(u - prev_u)
                        if du[0] > 0.20:
                            c_dvfs += 1
                        if du[1] > 0.20:
                            c_rep_u += 1
                        if du[2] > 0.20:
                            c_off += 1
                        if du[3] > 0.20:
                            c_shed += 1
                        rep_target = int(np.clip(np.round(6 + 4 * u[1]), 2, 10))
                        if rep_target != prev_rep:
                            c_rep_int += 1
                            m_rep_int += abs(rep_target - prev_rep)
                        prev_rep = rep_target
                        tbuf.append(ntel)
                        prev_u = u.copy()
                    dvfs_th.append(100.0 * c_dvfs / T)
                    rep_th.append(100.0 * c_rep_u / T)
                    off_th.append(100.0 * c_off / T)
                    shed_th.append(100.0 * c_shed / T)
                    rep_chg_pct.append(100.0 * c_rep_int / T)
                    rep_mag_step.append(m_rep_int / T)
        return {
            "dvfs_gt020_pct": float(np.mean(dvfs_th)),
            "rep_u_gt020_pct": float(np.mean(rep_th)),
            "off_gt020_pct": float(np.mean(off_th)),
            "shed_gt020_pct": float(np.mean(shed_th)),
            "int_replica_chg_pct": float(np.mean(rep_chg_pct)),
            "int_replica_delta_per_step": float(np.mean(rep_mag_step)),
        }

    churn_out = {}
    print("\n=== EVAL-ONLY PER-ACTUATOR THRASHING & REPLICA CHURN (S1-S5, 20 eval seeds) ===")
    for spec, tseeds in [
        ("Threshold_HPA", [None]),
        ("PID", [None]),
        ("Smooth_MPC", [None]),
        ("4D_RLS_MPC", [None]),
        ("FS_PPO_100k", train_seeds),
        ("CRN_ResPPO_20k", train_seeds),
    ]:
        res = eval_churn(spec, tseeds)
        churn_out[spec] = res
        print(
            f"  {spec:16s}: DVFS={res['dvfs_gt020_pct']:5.1f}% | RepU={res['rep_u_gt020_pct']:5.1f}% | "
            f"Off={res['off_gt020_pct']:5.1f}% | Shed={res['shed_gt020_pct']:5.1f}% | "
            f"IntRepChg={res['int_replica_chg_pct']:5.1f}% ({res['int_replica_delta_per_step']:.2f}/step)"
        )

    out_path = ROOT / "results" / "eval_diagnostics.json"
    out_path.write_text(json.dumps({"holm_bonferroni": holm_out, "actuator_churn": churn_out}, indent=2), encoding="utf-8")
    print(f"\nSaved diagnostics to {out_path}")


if __name__ == "__main__":
    main()
