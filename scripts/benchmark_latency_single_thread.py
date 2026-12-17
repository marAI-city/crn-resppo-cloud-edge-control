"""Isolated single-thread latency benchmark & exact SciPy QP solver cross-verification (all 18 v4 methods)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from combat_balance.controllers import ACTION_DIM, RLSMPCController
from combat_balance.scenarios import WindowTelemetry
from run_ec_review_v4 import make_controller_v4
from run_ec_v4_final_parity import UPDATED_SPECS, make_updated_ctrl

ALL_18_METHODS = [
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


def verify_pgd_vs_scipy() -> list[dict]:
    results = []
    rng = np.random.default_rng(12345)
    for r_du in (1.6, 2.4, 3.8, 5.0):
        max_u0_err = 0.0
        max_u0_l2 = 0.0
        for _ in range(25):
            mpc = RLSMPCController(horizon=5, slew_limit=0.25, r_du=r_du)
            mpc.reset()
            mpc.prev_u = rng.uniform(-0.7, 0.7, size=ACTION_DIM)
            tel = WindowTelemetry(
                step=10, win_rate=float(rng.uniform(0.1, 0.9)), tension=0.65, entropy=0.82,
                exploit_dominance=float(rng.uniform(0.35, 0.75)), game_refinement=0.092,
                guard_break_rate=0.12, avg_duration=240.0, player_type="test",
                player_arch="SF6_Ryu", franchise="SF6", action_shares=(0.34, 0.33, 0.33),
            )
            u0_pgd = mpc.compute_mpc_action(tel)

            B = mpc.theta[:, :ACTION_DIM]
            d = mpc.theta[:, ACTION_DIM] + mpc.disturbance
            Q = mpc.Q
            H = mpc.horizon
            prev_u = mpc.prev_u.copy()
            slew = mpc.slew_limit
            w_vec = 0.90 ** np.arange(H, dtype=np.float64)

            def obj_du(dx: np.ndarray) -> float:
                dU = dx.reshape(H, ACTION_DIM)
                U = prev_u[None, :] + np.cumsum(dU, axis=0)
                Y = U @ B.T + d[None, :]
                val = float(np.sum(w_vec * np.sum((Y @ Q) * Y, axis=1)))
                val += mpc.r_u * float(np.sum(U ** 2))
                U_prev = np.vstack([prev_u[None, :], U[:-1]])
                val += r_du * float(np.sum((U - U_prev) ** 2))
                return val

            cons = []
            for j in range(H):
                for i in range(ACTION_DIM):
                    cons.append({"type": "ineq", "fun": lambda dx, j=j, i=i: 1.0 - (prev_u[i] + np.sum(dx.reshape(H, ACTION_DIM)[: j + 1, i]))})
                    cons.append({"type": "ineq", "fun": lambda dx, j=j, i=i: 1.0 + (prev_u[i] + np.sum(dx.reshape(H, ACTION_DIM)[: j + 1, i]))})
            bounds = [(-slew, slew)] * (H * ACTION_DIM)
            res = minimize(obj_du, np.zeros(H * ACTION_DIM), method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-10, "maxiter": 200})
            u0_opt = prev_u + res.x.reshape(H, ACTION_DIM)[0]
            max_u0_err = max(max_u0_err, float(np.max(np.abs(u0_pgd - u0_opt))))
            max_u0_l2 = max(max_u0_l2, float(np.linalg.norm(u0_pgd - u0_opt)))
        results.append({
            "r_du": r_du,
            "max_u0_linf_err_vs_slsqp": round(max_u0_err, 6),
            "max_u0_l2_err_vs_slsqp": round(max_u0_l2, 6),
            "converged": bool(max_u0_err < 1e-2),
        })
    return results


def benchmark_single_thread_latency() -> dict[str, dict[str, float]]:
    data_dir = ROOT / "data"
    res_dir = ROOT / "results"
    summary_v4 = json.loads((res_dir / "review_v4_summary.json").read_text(encoding="utf-8"))
    r_du_smooth = float(summary_v4["r_du_smooth"])
    mo = summary_v4["mo_mpc_selected"]
    mo_cfg = (float(mo["q_tension"]), float(mo["q_entropy"]), float(mo["r_du"]))

    npz_w = np.load(data_dir / "trained_policies.npz")
    weights_map: dict[str, dict[str, np.ndarray]] = {}
    for k in npz_w.files:
        m, p = k.split("__", 1)
        weights_map.setdefault(m, {})[p] = npz_w[k]

    rng = np.random.default_rng(2026)
    tels = [
        WindowTelemetry(
            step=i, win_rate=float(rng.uniform(0.2, 0.8)), tension=float(rng.uniform(0.55, 0.72)),
            entropy=float(rng.uniform(0.75, 0.86)), exploit_dominance=float(rng.uniform(0.42, 0.65)),
            game_refinement=0.092, guard_break_rate=float(rng.uniform(0.08, 0.16)), avg_duration=240.0,
            player_type="BalancedTacticalBot", player_arch="SF6_Ryu", franchise="SF6", action_shares=(0.35, 0.32, 0.33),
        )
        for i in range(2200)
    ]

    timings: dict[str, dict[str, float]] = {}
    for spec in ALL_18_METHODS:
        ctrl = make_updated_ctrl(spec, weights_map) if spec in UPDATED_SPECS else make_controller_v4(spec, weights_map, r_du_smooth, mo_cfg)
        ctrl.reset()
        rng_c = np.random.default_rng(999)
        for i in range(200):
            ctrl.act(tels[i], rng_c)
        dts_ms = np.zeros(2000, dtype=np.float64)
        for i in range(2000):
            t0 = time.perf_counter()
            ctrl.act(tels[200 + i], rng_c)
            dts_ms[i] = (time.perf_counter() - t0) * 1000.0
        timings[spec] = {
            "mean_ms": round(float(dts_ms.mean()), 4),
            "std_ms": round(float(dts_ms.std(ddof=1)), 4),
            "p95_ms": round(float(np.percentile(dts_ms, 95)), 4),
        }
        print(f"  {spec:<28} | mean={timings[spec]['mean_ms']:.4f} ms ± {timings[spec]['std_ms']:.4f} ms (p95={timings[spec]['p95_ms']:.4f} ms)", flush=True)
    return timings


def main() -> None:
    print("=== 1. Verifying Lipschitz-Normalized PGD (eta=1/L) vs SciPy SLSQP ===", flush=True)
    qp_check = verify_pgd_vs_scipy()
    for row in qp_check:
        print(f"  r_du={row['r_du']:.1f} | max L_inf err vs SLSQP = {row['max_u0_linf_err_vs_slsqp']:.6f} | converged={row['converged']}", flush=True)

    print("\n=== 2. Isolated Single-Thread Latency Benchmark (200 warmup + 2,000 timed calls) ===", flush=True)
    timings = benchmark_single_thread_latency()

    out = {"qp_verification_vs_slsqp": qp_check, "single_thread_latency_ms": timings}
    out_path = ROOT / "results" / "latency_and_qp_check_v4.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
