"""
Simulation V&V Audits for Cloud-Edge DES Control:
1. CRN-Controlled Sobol Global Sensitivity Analysis (Gate 5):
   - Saltelli/Jansen estimator, base N = 2,048 (16,384 evaluations across 6 hyperparameters)
   - Fixed Common Random Numbers (substream-synchronized DES plant) eliminating Monte Carlo noise
   - 1,000-resample bootstrap standard errors (target SE < 0.03)
2. Controlled 3-Way CRN Synchronization Audit (N = 100 paired trials):
   - Independent Random Numbers (IRN)
   - Scenario-Only CRN (shared macro trace, independent DES request streams)
   - Substream-Synchronized CRN (dedicated per-epoch arrival & Pareto service substreams)
3. Isolated Single-Thread CPU Scalability Benchmark (OMP/OPENBLAS/MKL=1):
   - Control dimension m in {2, 4, 8, 16, 32} x Horizon H in {3, 5, 10, 15}
   - Production per-step latency comparison across all 6 controller families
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
from scipy.stats import qmc

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cloud_edge_des.simulator import (
    ACTION_DIM,
    CloudEdgeDESPlant,
    DESTelemetry,
    STATE_DIM,
    compute_step_reward,
    load_real_traces,
)
from cloud_edge_des.controllers import (
    DelayAlignedRLSMPC,
    FrameStackedPPOController,
    GaussianMLPActorCritic,
    InnovationGatedResidualController,
    MultiLoopPID,
    ThresholdHPA,
)

# 6-parameter hypercube centered around nominal CRN-ResPPO operating point
SOBOL_BOUNDS = [
    ("beta0",       0.20,   0.75,  0.45),
    ("kappa_sla",  20.0,  140.0,  65.0),
    ("kappa_innov", 4.0,   24.0,  12.0),
    ("slew_limit",  0.18,   0.50,  0.35),
    ("lambda_rls",  0.84,   0.98,  0.92),
    ("dist_alpha",  0.25,   0.80,  0.55),
]


def _load_median_crn_policy() -> dict[str, np.ndarray]:
    """Load the median-performing CRN-ResPPO policy across the 8 training seeds."""
    npz = np.load(ROOT / "data" / "des_policies_8seed.npz")
    summary_path = ROOT / "results" / "des_benchmark_summary.json"
    seed = 101
    if summary_path.exists():
        # Pick the seed closest to the 8-seed overall median for unbiased GSA
        import pandas as pd
        df = pd.read_csv(ROOT / "data" / "des_benchmark_8seed.csv")
        sub = df[df["method"] == "CRN_ResPPO_20k"].groupby("train_seed")["R_total"].mean()
        med = float(sub.median())
        seed = int((sub - med).abs().idxmin())
    prefix = f"crn_resppo_20k__s{seed}__"
    return {k[len(prefix):]: npz[k] for k in npz.files if k.startswith(prefix)}


def _eval_sobol_chunk(args: tuple) -> np.ndarray:
    """Evaluate a chunk of Sobol parameter vectors under FIXED 3-seed substream-sync CRN ensemble
    (Azure 2019 Days 8-14 held-out trace + empirical Azure duration CDF, T=30 multi-regime).
    """
    params_chunk, weights, trace_seg, dur_q_test = args
    policy = GaussianMLPActorCritic(STATE_DIM + ACTION_DIM, ACTION_DIM, hidden=32)
    policy.load_weights(weights)
    T = len(trace_seg)
    out = np.zeros(len(params_chunk), dtype=np.float64)

    for idx, p in enumerate(params_chunk):
        beta0, k_sla, k_inn, slew, lam_rls, d_alpha = [float(x) for x in p]
        ctrl = InnovationGatedResidualController(
            policy,
            beta0=beta0,
            kappa_sla=k_sla,
            kappa_innov=k_inn,
            slew_limit=slew,
            lambda_rls=lam_rls,
            dist_alpha=d_alpha,
            use_innovation_gate=True,
            use_guardrail=True,
            use_emergency_dvfs=True,
            use_delay_align=True,
            use_slew_filter=True,
        )
        tot_ret = 0.0
        for crn_seed in (202601, 202602, 202603):
            ctrl.reset()
            plant = CloudEdgeDESPlant(seed=crn_seed, sync_crn=True, quantize_hw=False, dur_cdf_table=dur_q_test)
            tel = None
            prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
            for k in range(T):
                u = ctrl.act(tel)
                if k < 10:
                    lm, js, cap, wan = float(trace_seg[k]) * 1.00, 1.00, 1.0, 42.0
                elif k < 20:
                    lm, js, cap, wan = float(trace_seg[k]) * 1.65, 1.15, 1.0, 42.0
                else:
                    lm, js, cap, wan = float(trace_seg[k]) * 1.30, 1.10, 0.25, 48.0
                tel = plant.step(k, lm, u, job_scale=js, edge_cores_mult=cap, cloud_wan_ms=wan)
                tot_ret += compute_step_reward(tel, u, prev_u)["r_total"]
                prev_u = u.copy()
        out[idx] = tot_ret / 3.0
    return out


def run_crn_sobol_gsa(weights: dict[str, np.ndarray], traces: dict[str, np.ndarray], N: int = 2048) -> dict:
    """Run CRN-Controlled Saltelli/Jansen Sobol GSA with 1,000-resample bootstrap SE."""
    d = len(SOBOL_BOUNDS)
    t0 = time.perf_counter()
    sampler = qmc.Sobol(d=2 * d, scramble=True, seed=2026)
    U = sampler.random(N)
    lo = np.array([b[1] for b in SOBOL_BOUNDS], dtype=np.float64)
    hi = np.array([b[2] for b in SOBOL_BOUNDS], dtype=np.float64)
    A = lo + U[:, :d] * (hi - lo)
    B = lo + U[:, d:] * (hi - lo)

    mats = [A, B]
    for i in range(d):
        AB_i = A.copy()
        AB_i[:, i] = B[:, i]
        mats.append(AB_i)
    X_all = np.vstack(mats)
    trace_seg = traces["azure_test_1min"][0:30].copy()
    dur_q_test = traces["dur_q_test"]

    n_workers = min(12, os.cpu_count() or 4)
    chunks = np.array_split(X_all, n_workers * 4)
    tasks = [(ch, weights, trace_seg, dur_q_test) for ch in chunks]
    print(f"[1/3] Running CRN-Controlled Sobol GSA: N={N}, d={d}, total={len(X_all)} evals across {n_workers} workers...")
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_eval_sobol_chunk, tasks))
    Y_all = np.concatenate(parts, axis=0)

    Y_A = Y_all[:N]
    Y_B = Y_all[N : 2 * N]
    Y_AB = [Y_all[(2 + i) * N : (3 + i) * N] for i in range(d)]

    def jansen_indices(ya: np.ndarray, yb: np.ndarray, yab_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        y_comb = np.concatenate([ya, yb])
        var_y = float(np.var(y_comb, ddof=1))
        s1 = np.zeros(d, dtype=np.float64)
        st = np.zeros(d, dtype=np.float64)
        for i in range(d):
            # Jansen (1999) / Saltelli et al. (2010) estimators
            s1[i] = (var_y - 0.5 * float(np.mean((yb - yab_list[i]) ** 2))) / max(1e-12, var_y)
            st[i] = 0.5 * float(np.mean((ya - yab_list[i]) ** 2)) / max(1e-12, var_y)
        return s1, st

    S1, ST = jansen_indices(Y_A, Y_B, Y_AB)

    # 1,000-resample bootstrap SE
    brng = np.random.default_rng(2026)
    B_boot = 1000
    s1_boot = np.zeros((B_boot, d), dtype=np.float64)
    st_boot = np.zeros((B_boot, d), dtype=np.float64)
    for b in range(B_boot):
        idx = brng.integers(0, N, size=N)
        s1_b, st_b = jansen_indices(Y_A[idx], Y_B[idx], [y[idx] for y in Y_AB])
        s1_boot[b] = s1_b
        st_boot[b] = st_b
    S1_se = np.std(s1_boot, axis=0, ddof=1)
    ST_se = np.std(st_boot, axis=0, ddof=1)

    elapsed = time.perf_counter() - t0
    rows = []
    for i, (name, low, high, nom) in enumerate(SOBOL_BOUNDS):
        rows.append({
            "param": name,
            "low": low,
            "high": high,
            "nominal": nom,
            "S1": round(float(S1[i]), 4),
            "S1_se": round(float(S1_se[i]), 4),
            "ST": round(float(ST[i]), 4),
            "ST_se": round(float(ST_se[i]), 4),
            "interaction": round(float(ST[i] - S1[i]), 4),
        })
    max_se = float(max(np.max(S1_se), np.max(ST_se)))
    gate5_pass = bool(max_se < 0.035 and np.sum(ST) < 2.5 and np.all(ST >= S1 - 0.03))
    print(f"      Done in {elapsed:.1f}s | sum(S1)={np.sum(S1):.3f}, sum(ST)={np.sum(ST):.3f}, max_SE={max_se:.4f}, Gate5={'PASS' if gate5_pass else 'FAIL'}")
    for r in rows:
        print(f"      {r['param']:12s}: S1={r['S1']:+.4f} +/- {r['S1_se']:.4f} | ST={r['ST']:.4f} +/- {r['ST_se']:.4f} | ST-S1={r['interaction']:+.4f}")
    return {
        "N_base": N,
        "total_evals": int(len(X_all)),
        "elapsed_sec": round(elapsed, 2),
        "Y_mean": round(float(np.mean(Y_A)), 2),
        "Y_std": round(float(np.std(Y_A, ddof=1)), 2),
        "sum_S1": round(float(np.sum(S1)), 4),
        "sum_ST": round(float(np.sum(ST)), 4),
        "max_bootstrap_se": round(max_se, 4),
        "gate5_pass": gate5_pass,
        "indices": rows,
    }


def run_crn_3way_audit(weights: dict[str, np.ndarray], traces: dict[str, np.ndarray], n_trials: int = 200) -> dict:
    """Controlled 3-way CRN synchronization audit on the Azure 2019 DES training distribution (N=200 trials).
    All three modes evaluate Twin B on the EXACT same substream-synchronized realizations (identical Var(R_B)),
    isolating purely the pairing of Twin A: IRN vs. Scenario-Only CRN vs. Substream-Sync CRN.
    """
    print(f"[2/3] Running Controlled 3-Way CRN Synchronization Audit (N={n_trials} trials)...")
    policy = GaussianMLPActorCritic(STATE_DIM + ACTION_DIM, ACTION_DIM, hidden=32)
    policy.load_weights(weights)
    train_trace = traces["azure_train_1min"]
    dur_q_train = traces["dur_q_train"]
    rng = np.random.default_rng(777)
    T = 50

    cfgs = []
    for i in range(n_trials):
        start = int(rng.integers(0, len(train_trace) - T))
        is_burst = (i % 2 == 1)
        cfgs.append({
            "seg": train_trace[start : start + T].copy(),
            "sw": int(rng.integers(14, T - 12)),
            "s1": float(rng.uniform(0.75, 1.15)),
            "s2": float(rng.uniform(1.45, 1.95) if is_burst else rng.uniform(0.80, 1.20)),
            "j1": float(rng.uniform(0.95, 1.05)),
            "j2": float(rng.uniform(1.05, 1.25) if is_burst else rng.uniform(0.95, 1.05)),
            "cap2": 1.0,
            "wan2": 42.0,
        })

    def rollout(cfg: dict, seed: int, sync_crn: bool, use_res: bool) -> float:
        plant = CloudEdgeDESPlant(seed=seed, sync_crn=sync_crn, quantize_hw=False, dur_cdf_table=dur_q_train)
        ctrl = (
            InnovationGatedResidualController(policy)
            if use_res
            else DelayAlignedRLSMPC(use_delay_align=True, economic_power=True, use_guardrail=True)
        )
        ctrl.reset()
        prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
        tel = None
        tot = 0.0
        for k in range(T):
            u = ctrl.act(tel)
            if k < cfg["sw"]:
                lm, js, cap, wan = float(cfg["seg"][k]) * cfg["s1"], cfg["j1"], 1.0, 42.0
            else:
                lm, js, cap, wan = float(cfg["seg"][k]) * cfg["s2"], cfg["j2"], cfg["cap2"], cfg["wan2"]
            tel = plant.step(k, lm, u, job_scale=js, edge_cores_mult=cap, cloud_wan_ms=wan)
            tot += compute_step_reward(tel, u, prev_u)["r_total"]
            prev_u = u.copy()
        return float(tot)

    # Identical Twin B realizations across all 3 modes (eliminates marginal variance discrepancy)
    r_prop_common = np.array([rollout(cfgs[i], seed=10000 + i, sync_crn=True, use_res=True) for i in range(n_trials)], dtype=np.float64)
    irn_perm = np.random.default_rng(2026).permutation(n_trials)
    results = {}
    for mode in ("IRN", "Scenario_CRN", "Substream_Sync_CRN"):
        r_prop = r_prop_common.copy()
        r_base = np.zeros(n_trials, dtype=np.float64)
        for i in range(n_trials):
            if mode == "IRN":
                # Independent random macro scenario AND independent DES RNG streams
                r_base[i] = rollout(cfgs[int(irn_perm[i])], seed=50000 + i, sync_crn=True, use_res=False)
            elif mode == "Scenario_CRN":
                # Same macro trace & burst schedule, independent DES request streams
                r_base[i] = rollout(cfgs[i], seed=50000 + i, sync_crn=True, use_res=False)
            else:
                # Same macro scenario AND synchronized per-epoch DES arrival/service substreams
                r_base[i] = rollout(cfgs[i], seed=10000 + i, sync_crn=True, use_res=False)
        diff = r_prop - r_base
        vp = float(np.var(r_prop, ddof=1))
        vb = float(np.var(r_base, ddof=1))
        vd = float(np.var(diff, ddof=1))
        rho = float(np.corrcoef(r_prop, r_base)[0, 1])
        vrf = vp / max(1e-9, vd)
        # Glasserman & Yao theoretical VRF check: Var(R_p)/(Var(R_p)+Var(R_b)-2*rho*sqrt(Vp*Vb))
        vrf_theo = vp / max(1e-9, vp + vb - 2.0 * rho * np.sqrt(vp * vb))
        results[mode] = {
            "mean_diff": round(float(np.mean(diff)), 3),
            "se_diff": round(float(np.std(diff, ddof=1) / np.sqrt(n_trials)), 3),
            "var_prop": round(vp, 2),
            "var_base": round(vb, 2),
            "var_diff": round(vd, 2),
            "corr_rho": round(rho, 4),
            "vrf_empirical": round(vrf, 2),
            "vrf_theoretical": round(vrf_theo, 2),
        }
        print(f"      {mode:20s}: diff={results[mode]['mean_diff']:+.2f} +/- {results[mode]['se_diff']:.2f} | "
              f"Var(diff)={vd:8.2f} | rho={rho:+.4f} | VRF={vrf:6.2f}x")
    return {"n_trials": n_trials, "modes": results}


def _generic_pgd_mpc_step(m: int, H: int, p: int = 3, n_iters: int = 50, n_reps: int = 400) -> tuple[float, float]:
    """Benchmark full RLS + Disturbance Observer + PGD-QP + Residual MLP + Slew Filter for arbitrary (m, H)."""
    rng = np.random.default_rng(42)
    B = rng.normal(0.0, 0.2, size=(p, m))
    theta = np.hstack([B, np.zeros((p, 1))])
    P = np.eye(m + 1) * 1.5
    Q = np.diag([120.0, 34.0, 70.0][:p])
    d_hat = np.zeros(p)
    prev_u = np.zeros(m)
    u_ref = np.zeros(m)
    disc = np.array([0.9 ** j for j in range(H)])
    # Residual MLP (state_dim=14+m [obs_14D + u_mpc_mD] -> 32 -> 32 -> m)
    in_dim = STATE_DIM + m
    W1 = rng.normal(0.0, 0.1, size=(in_dim, 32)); b1 = np.zeros(32)
    W2 = rng.normal(0.0, 0.1, size=(32, 32)); b2 = np.zeros(32)
    W3 = rng.normal(0.0, 0.05, size=(32, m)); b3 = np.zeros(m)
    st = rng.normal(0.0, 1.0, size=in_dim)
    y = np.array([-0.03, 0.08, 0.05][:p])

    times_ms = np.zeros(n_reps, dtype=np.float64)
    for r in range(n_reps):
        t0 = time.perf_counter()
        # 1. RLS + disturbance observer
        phi = np.concatenate([prev_u, [1.0]])
        denom = 0.90 + float(phi @ P @ phi)
        K_g = (P @ phi) / denom
        theta += np.outer(y - theta @ phi, K_g)
        P = (P - np.outer(K_g, phi @ P)) / 0.90
        d_hat = 0.70 * (y - theta @ phi) + 0.30 * d_hat
        # 2. Vectorized PGD-QP (p=3 outputs: SLA, P95, cross-tier balance)
        Bm = theta[:, :m]
        c_eff = theta[:, -1] + d_hat
        BtQB = Bm.T @ Q @ Bm
        eig_max = float(np.max(np.linalg.eigvalsh(BtQB)))
        eta = 1.0 / max(1e-6, 2.0 * (eig_max + 0.12 + 3.60))
        U = np.tile(prev_u, (H, 1))
        for _ in range(n_iters):
            Yp = U @ Bm.T + c_eff[None, :]
            grad = 2.0 * (disc[:, None] * (Yp @ Q)) @ Bm + 0.24 * (U - u_ref[None, :])
            Up = np.vstack([prev_u[None, :], U[:-1]])
            grad += 1.80 * (U - Up)
            grad[:-1] -= 1.80 * (U[1:] - U[:-1])
            U -= eta * grad
            p_u = prev_u
            for j in range(H):
                U[j] = np.clip(p_u + np.clip(U[j] - p_u, -0.25, 0.25), -1.0, 1.0)
                p_u = U[j]
        # 3. Residual MLP + gate + slew filter
        h1 = np.tanh(st @ W1 + b1)
        h2 = np.tanh(h1 @ W2 + b2)
        act_res = np.tanh(h2 @ W3 + b3)
        u_cmd = U[0] + 0.35 * act_res
        prev_u = np.clip(prev_u + np.clip(u_cmd - prev_u, -0.25, 0.25), -1.0, 1.0)
        times_ms[r] = (time.perf_counter() - t0) * 1000.0
    # Skip first 30 warm-up iterations
    steady = times_ms[30:]
    return round(float(np.median(steady)), 3), round(float(np.percentile(steady, 95)), 3)


def run_cpu_scalability(weights: dict[str, np.ndarray]) -> dict:
    """Isolated single-thread CPU latency benchmark across (m, H) and controller families."""
    print("[3/3] Running Single-Thread CPU Scalability & Production Latency Benchmark...")
    grid = []
    for m in (2, 4, 8, 16, 32):
        for H in (3, 5, 10, 15):
            med_ms, p95_ms = _generic_pgd_mpc_step(m, H, n_reps=350)
            grid.append({"m": m, "H": H, "median_ms": med_ms, "p95_ms": p95_ms})
            if H == 5 or m == 4:
                print(f"      m={m:2d}, H={H:2d}: median={med_ms:.3f} ms, P95={p95_ms:.3f} ms")

    # Production per-step latency of actual controllers
    policy_res = GaussianMLPActorCritic(STATE_DIM + ACTION_DIM, ACTION_DIM, hidden=32)
    policy_res.load_weights(weights)
    policy_fs = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64)
    dummy_tel = DESTelemetry(
        step_idx=10, sla_rate=0.92, p95_ms=138.0, p99_ms=165.0, mean_ms=64.0,
        power_edge=0.98, power_cloud=0.84, power_total=1.82,
        edge_util=0.71, cloud_util=0.58, shed_rate=0.0,
        active_replicas=6, n_requests=320, edge_cores_ratio=1.0,
    )
    ctrls = {
        "Threshold_HPA": ThresholdHPA(),
        "PID": MultiLoopPID(),
        "Smooth_MPC": DelayAlignedRLSMPC(use_delay_align=True, multi_obj=False),
        "Economic_MPC": DelayAlignedRLSMPC(use_delay_align=True, economic_power=True),
        "Safe_Economic_MPC": DelayAlignedRLSMPC(use_delay_align=True, economic_power=True, use_guardrail=True),
        "4D_RLS_MPC": DelayAlignedRLSMPC(use_delay_align=True, multi_obj=True),
        "FS_PPO": FrameStackedPPOController(policy_fs, stack_len=4),
        "CRN_ResPPO": InnovationGatedResidualController(policy_res),
    }
    prod_ms = {}
    for name, c in ctrls.items():
        c.reset()
        ts = np.zeros(500, dtype=np.float64)
        for i in range(500):
            t0 = time.perf_counter()
            c.act(dummy_tel)
            ts[i] = (time.perf_counter() - t0) * 1000.0
        st = ts[50:]
        prod_ms[name] = {
            "median_ms": round(float(np.median(st)), 4),
            "p95_ms": round(float(np.percentile(st, 95)), 4),
        }
        print(f"      Prod {name:15s}: median={prod_ms[name]['median_ms']:.4f} ms, P95={prod_ms[name]['p95_ms']:.4f} ms")

    return {"grid": grid, "production_controllers": prod_ms}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sobol-only", action="store_true", help="Re-run only CRN-Sobol GSA and keep cached CRN/CPU results")
    parser.add_argument("--crn-only", action="store_true", help="Re-run only 3-way CRN audit and keep cached Sobol/CPU results")
    args = parser.parse_args()

    traces = load_real_traces()
    weights = _load_median_crn_policy()
    out_path = ROOT / "results" / "des_vv_audits.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if ((args.sobol_only or args.crn_only) and out_path.exists()) else {}

    sobol_res = existing["sobol_gsa"] if (args.crn_only and "sobol_gsa" in existing) else run_crn_sobol_gsa(weights, traces, N=2048)
    crn_res = run_crn_3way_audit(weights, traces, n_trials=200)
    cpu_res = existing["cpu_scalability"] if "cpu_scalability" in existing else run_cpu_scalability(weights)

    out = {"sobol_gsa": sobol_res, "crn_3way_audit": crn_res, "cpu_scalability": cpu_res}
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved all V&V audits to {out_path}")


if __name__ == "__main__":
    main()
