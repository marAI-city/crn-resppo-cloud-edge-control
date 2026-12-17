"""Fair 5-seed checkpoint selection audit & parity fix (v6):
Applies the EXACT same disjoint 6-episode deterministic validation batch
(val_seeds = (9001, 9002, 9003, 9004, 9005, 9006), matches_per_step = 10, sw = 18,
steps = 36, deterministic = True, evaluated at init and every 5 updates + final update)
used for Proposed (4.86k) and TacticalOnly_Retrained (4.86k) to BOTH
FS_PPO_4.9k (5 seeds) and FS_PPO_50.1k (5 seeds).

Updates:
  - data/multiseed_5x_policies.npz (framestack_4.9k & framestack_50.1k keys only)
  - data/round1_multiseed_indist.csv
  - data/round1_ood_benchmark.csv
  - data/round2_cross_engine_2d.csv
  - results/round1_fortification_summary.json (with exact Wilcoxon p & dz vs Smooth/4D MPC & FS-PPO)
  - results/round2_cross_engine_2d_summary.json (with exact Wilcoxon p & dz vs Smooth/4D MPC & FS-PPO)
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
    GaussianMLPActorCritic,
    STATE_DIM,
    TARGET_WIN_RATE,
    build_state_vector,
    compute_step_reward,
)
from combat_balance.scenarios import ClosedLoopCombatPlant
from run_benchmark import sample_random_training_segment
from run_round1_multiseed_ood import (
    TRAIN_SEEDS,
    _eval_multiseed_in_dist_worker,
    _eval_ood_worker,
    _rollout_fs_50k_ep,
)
from run_round2_cross_engine_2d import _eval_2d_worker
from run_v5_multiseed_fix import _compute_dual_sds

VAL_SEEDS = (9001, 9002, 9003, 9004, 9005, 9006)


def _eval_fixed_val_batch_fs(
    policy: GaussianMLPActorCritic,
    stack_len: int = 4,
    val_seeds: tuple[int, ...] = VAL_SEEDS,
) -> float:
    """Identical 6-episode disjoint deterministic validation batch used for Proposed."""
    rets = []
    for vs in val_seeds:
        vrng = np.random.default_rng(vs)
        seg1, seg2 = sample_random_training_segment(vrng), sample_random_training_segment(vrng)
        sw = 18
        plant = ClosedLoopCombatPlant(matches_per_step=10, seed=vs * 100)
        prev_u = np.zeros(ACTION_DIM)
        err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
        hist = [np.zeros(STATE_DIM) for _ in range(stack_len)]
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
            hist.pop(0)
            hist.append(build_state_vector(tel, prev_u, err_ema, err_deriv, exploit_ema))
            st = np.concatenate(hist, axis=0)
            raw_act, _, _ = policy.sample_action(st, vrng, deterministic=True)
            u_app = np.clip(raw_act, -1.0, 1.0)
            ntel = plant.step(k, bot, pa, oa, u_app)
            ep_ret += compute_step_reward(ntel, u_app, prev_u, True, True)
            prev_u, tel = u_app, ntel
        rets.append(ep_ret)
    return float(np.mean(rets))


def train_fs_4k_fair_job(seed: int) -> tuple[int, dict[str, np.ndarray], float]:
    """Train FS-PPO (4.86k) with identical 6-episode disjoint validation checkpoint selection."""
    rng = np.random.default_rng(seed)
    gamma, lam = 0.95, 0.92
    num_updates, episodes_per_update, steps_per_ep, matches_per_step = 45, 3, 36, 8
    stack_len = 4
    policy = GaussianMLPActorCritic(STATE_DIM * stack_len, ACTION_DIM, hidden=64, seed=seed)
    best_val = _eval_fixed_val_batch_fs(policy, stack_len=stack_len)
    best_w = policy.clone_weights()

    for upd in range(1, num_updates + 1):
        buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D = [], [], [], [], [], []
        for _ in range(episodes_per_update):
            plant = ClosedLoopCombatPlant(matches_per_step=matches_per_step, seed=int(rng.integers(0, 10_000_000)))
            prev_u = np.zeros(ACTION_DIM)
            err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
            hist = [np.zeros(STATE_DIM) for _ in range(stack_len)]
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

        S, A, old_lp, R, V, D = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D))
        adv, gae = np.zeros_like(R), 0.0
        for t in reversed(range(len(R))):
            nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
            delta = R[t] + gamma * nv * (1.0 - D[t]) - V[t]
            gae = delta + gamma * lam * (1.0 - D[t]) * gae
            adv[t] = gae
        lr = 2.5e-3 * max(0.25, 1.0 - upd / (num_updates * 1.15))
        policy.ppo_update(S, A, old_lp, adv + V, adv, lr=lr, epochs=6)

        if upd % 5 == 0 or upd == num_updates:
            vsc = _eval_fixed_val_batch_fs(policy, stack_len=stack_len)
            if vsc > best_val:
                best_val, best_w = vsc, policy.clone_weights()

    return seed, best_w, best_val


def train_fs_50k_fair_seed(seed: int, ex: ProcessPoolExecutor) -> tuple[dict[str, np.ndarray], float]:
    """Train FS-PPO (50.1k) with identical 6-episode disjoint validation checkpoint selection."""
    rng = np.random.default_rng(seed)
    policy = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64, seed=seed)
    gamma, lam = 0.95, 0.92
    num_updates = 116
    best_val = _eval_fixed_val_batch_fs(policy, stack_len=4)
    best_w = policy.clone_weights()

    for upd in range(1, num_updates + 1):
        w_cur = policy.clone_weights()
        ep_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(12)]
        results = list(ex.map(_rollout_fs_50k_ep, [(w_cur, s) for s in ep_seeds]))
        buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D = [], [], [], [], [], []
        for res in results:
            buf_S.extend(res["S"]); buf_A.extend(res["A"]); buf_LP.extend(res["LP"])
            buf_R.extend(res["R"]); buf_V.extend(res["V"]); buf_D.extend(res["D"])
        S, A, old_lp, R, V, D = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D))
        adv, gae = np.zeros_like(R), 0.0
        for t in reversed(range(len(R))):
            nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
            delta = R[t] + gamma * nv * (1.0 - D[t]) - V[t]
            gae = delta + gamma * lam * (1.0 - D[t]) * gae
            adv[t] = gae
        lr = 2.2e-3 * max(0.20, 1.0 - upd / (num_updates * 1.15))
        policy.ppo_update(S, A, old_lp, adv + V, adv, lr=lr, epochs=6)

        if upd % 5 == 0 or upd == num_updates:
            vsc = _eval_fixed_val_batch_fs(policy, stack_len=4)
            if vsc > best_val:
                best_val, best_w = vsc, policy.clone_weights()

    return best_w, best_val


def main() -> None:
    t0 = time.perf_counter()
    data_dir = ROOT / "data"
    res_dir = ROOT / "results"

    # 1. Train FS-PPO (4.86k) x 5 seeds with identical disjoint 6-ep validation selection
    print("=== Step 1: Fair 6-ep Validation FS-PPO (4.86k) x 5 seeds ===", flush=True)
    fs4_w: dict[int, dict[str, np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for seed, w, vsc in ex.map(train_fs_4k_fair_job, TRAIN_SEEDS):
            fs4_w[seed] = w
            print(f"  FS_PPO_4.9k  seed={seed} val_ret={vsc:+.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Train FS-PPO (50.1k) x 5 seeds with identical disjoint 6-ep validation selection
    print("=== Step 2: Fair 6-ep Validation FS-PPO (50.1k) x 5 seeds ===", flush=True)
    fs50_w: dict[int, dict[str, np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for seed in TRAIN_SEEDS:
            w, vsc = train_fs_50k_fair_seed(seed, ex)
            fs50_w[seed] = w
            print(f"  FS_PPO_50.1k seed={seed} val_ret={vsc:+.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Save updated weights into multiseed_5x_policies.npz (preserving Proposed & TacticalOnly_Retrained)
    npz_data = dict(np.load(data_dir / "multiseed_5x_policies.npz"))
    for s in TRAIN_SEEDS:
        for k, arr in fs4_w[s].items():
            npz_data[f"framestack_4.9k__s{s}__{k}"] = arr
        for k, arr in fs50_w[s].items():
            npz_data[f"framestack_50.1k__s{s}__{k}"] = arr
    np.savez(data_dir / "multiseed_5x_policies.npz", **npz_data)

    # 3. Re-evaluate In-Distribution (20 eval seeds 0..19) for FS_PPO_4.9k & FS_PPO_50.1k
    print("=== Step 3: In-Distribution Re-Evaluation (20 eval seeds) ===", flush=True)
    eval20 = list(range(20))
    ind_jobs = (
        [(s, "FS_PPO_4.9k", fs4_w[s], eval20) for s in TRAIN_SEEDS]
        + [(s, "FS_PPO_50.1k", fs50_w[s], eval20) for s in TRAIN_SEEDS]
    )
    new_ind_rows = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for r in ex.map(_eval_multiseed_in_dist_worker, ind_jobs):
            new_ind_rows.extend(r)

    old_ind = pd.read_csv(data_dir / "round1_multiseed_indist.csv")
    keep_ind = old_ind[~old_ind["method"].isin(["FS_PPO_4.9k", "FS_PPO_50.1k"])].copy()
    full_ind = pd.concat([keep_ind, pd.DataFrame(new_ind_rows)], ignore_index=True)
    full_ind.to_csv(data_dir / "round1_multiseed_indist.csv", index=False)

    # 4. Re-evaluate OOD1-3 (15 eval seeds 0..14) for FS_PPO_50.1k
    print("=== Step 4: OOD1-3 Re-Evaluation for Fair FS_PPO_50.1k (15 eval seeds) ===", flush=True)
    eval15 = list(range(15))
    ood_rows = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for r in ex.map(_eval_ood_worker, [("FS_PPO_50.1k", s, fs50_w[s], eval15) for s in TRAIN_SEEDS]):
            ood_rows.extend(r)
    old_ood = pd.read_csv(data_dir / "round1_ood_benchmark.csv")
    keep_ood = old_ood[old_ood["method"] != "FS_PPO_50.1k"].copy()
    full_ood = pd.concat([keep_ood, pd.DataFrame(ood_rows)], ignore_index=True)
    full_ood.to_csv(data_dir / "round1_ood_benchmark.csv", index=False)

    # 5. Re-evaluate 60 Hz 2D Zero-Shot (20 eval seeds 0..19) for FS_PPO_50.1k
    print("=== Step 5: 60 Hz 2D Zero-Shot Re-Evaluation for Fair FS_PPO_50.1k ===", flush=True)
    rows_2d_fs = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for r in ex.map(_eval_2d_worker, [("FS_PPO_50.1k", s, fs50_w[s], eval20) for s in TRAIN_SEEDS]):
            rows_2d_fs.extend(r)
    old_2d = pd.read_csv(data_dir / "round2_cross_engine_2d.csv")
    keep_2d = old_2d[old_2d["method"] != "FS_PPO_50.1k"].copy()
    full_2d = pd.concat([keep_2d, pd.DataFrame(rows_2d_fs)], ignore_index=True)
    full_2d.to_csv(data_dir / "round2_cross_engine_2d.csv", index=False)

    # 6. Rebuild round1_fortification_summary.json & round2_cross_engine_2d_summary.json
    print("=== Step 6: Rebuilding JSON Summaries & Exact Wilcoxon Tables ===", flush=True)
    r1_sum = json.loads((res_dir / "round1_fortification_summary.json").read_text(encoding="utf-8"))
    r1_sum["checkpoint_selection_protocol"] = (
        "All five-seed RL policies (Proposed 4.86k, TacticalOnly_Retrained 4.86k, "
        "FS_PPO_4.9k, and FS_PPO_50.1k) use identical disjoint 6-episode deterministic "
        "validation batch checkpoint selection (val_seeds=9001..9006, matches_per_step=10, "
        "evaluated at init and every 5 updates + final update)."
    )

    r1_sum["in_dist_5_train_seeds"] = {}
    print("\n--- In-Distribution 5-Seed Summary (20 eval seeds) ---", flush=True)
    for m in ["B4_MPC_Smooth", "B4_MPC_MultiObj", "FS_PPO_4.9k", "FS_PPO_50.1k", "Proposed_Tactical_Retrained", "Proposed_4.9k"]:
        sub = full_ind[full_ind["method"] == m]
        r1_sum["in_dist_5_train_seeds"][m] = {
            c: _compute_dual_sds(sub, c)
            for c in ["win_mae", "settling", "jitter", "sat_rate", "tension", "exploit", "return"]
        }
        for c in r1_sum["in_dist_5_train_seeds"][m]:
            r1_sum["in_dist_5_train_seeds"][m][c]["train_seed_sd"] = r1_sum["in_dist_5_train_seeds"][m][c]["sd_train"]
        d = r1_sum["in_dist_5_train_seeds"][m]
        print(
            f"  {m:28s} | MAE {d['win_mae']['mean']:.3f}+/-{d['win_mae']['sd_train']:.3f}(ev {d['win_mae']['sd_eval']:.3f}) "
            f"| Settl {d['settling']['mean']:.2f}+/-{d['settling']['sd_train']:.2f}(ev {d['settling']['sd_eval']:.2f}) "
            f"| Jitt {d['jitter']['mean']:.3f}+/-{d['jitter']['sd_train']:.3f} "
            f"| Tens {d['tension']['mean']:.3f}+/-{d['tension']['sd_train']:.3f} "
            f"| Ret {d['return']['mean']:+.2f}+/-{d['return']['sd_train']:.2f}(ev {d['return']['sd_eval']:.2f}, worst {d['return']['worst']:+.2f})",
            flush=True,
        )

    per_e_ind = full_ind.groupby(["method", "eval_seed"], as_index=False)[["win_mae", "settling", "jitter", "tension", "return"]].mean()
    p_ind = per_e_ind[per_e_ind["method"] == "Proposed_4.9k"].sort_values("eval_seed")
    r1_sum["in_dist_wilcoxon"] = {}
    for oth in ("B4_MPC_Smooth", "B4_MPC_MultiObj", "FS_PPO_50.1k", "FS_PPO_4.9k"):
        osub = per_e_ind[per_e_ind["method"] == oth].sort_values("eval_seed")
        r1_sum["in_dist_wilcoxon"][f"Proposed_vs_{oth}"] = {
            c: {
                "delta": round(float((p_ind[c].to_numpy() - osub[c].to_numpy()).mean()), 4),
                "p": float(stats.wilcoxon(p_ind[c], osub[c], zero_method="wilcox").pvalue),
                "dz": round(float((p_ind[c].to_numpy() - osub[c].to_numpy()).mean() / (np.std(p_ind[c].to_numpy() - osub[c].to_numpy(), ddof=1) + 1e-12)), 2),
            }
            for c in ["win_mae", "settling", "jitter", "tension", "return"]
        }

    r1_sum["ood_benchmark"] = {}
    print("\n--- OOD1-3 Summary (15 eval seeds) ---", flush=True)
    for reg in ["OOD1_ExtremeBossGlass", "OOD2_LivePatchShift", "OOD3_SlidingW5_ZeroShot"]:
        sub_r = full_ood[full_ood["ood_regime"] == reg]
        r1_sum["ood_benchmark"][reg] = {}
        print(f"\n  [{reg}]", flush=True)
        for m in ["B1_Static", "FS_PPO_50.1k", "B4_MPC_MultiObj", "B4_MPC_Smooth", "Proposed_4.9k"]:
            sm = sub_r[sub_r["method"] == m]
            if len(sm) == 0:
                continue
            r1_sum["ood_benchmark"][reg][m] = {
                c: {**_compute_dual_sds(sm, c), "sd": _compute_dual_sds(sm, c)["sd_eval"]}
                for c in ["win_mae", "settling", "jitter", "tension", "exploit", "return"]
            }
            d = r1_sum["ood_benchmark"][reg][m]
            print(
                f"    {m:18s} | MAE {d['win_mae']['mean']:.3f}+/-{d['win_mae']['sd_eval']:.3f} "
                f"| Settl {d['settling']['mean']:.2f}+/-{d['settling']['sd_eval']:.2f} "
                f"| Jitt {d['jitter']['mean']:.3f}+/-{d['jitter']['sd_eval']:.3f} "
                f"| Tens {d['tension']['mean']:.3f}+/-{d['tension']['sd_eval']:.3f} "
                f"| Ret {d['return']['mean']:+.2f}+/-{d['return']['sd_eval']:.2f} (SD_tr {d['return']['sd_train']:.2f})",
                flush=True,
            )
        per_e_o = sub_r.groupby(["method", "eval_seed"], as_index=False)[["win_mae", "settling", "jitter", "tension", "return"]].mean()
        po = per_e_o[per_e_o["method"] == "Proposed_4.9k"].sort_values("eval_seed")
        for oth in ("FS_PPO_50.1k", "B4_MPC_MultiObj", "B4_MPC_Smooth"):
            oo = per_e_o[per_e_o["method"] == oth].sort_values("eval_seed")
            cols = ["win_mae", "settling", "jitter", "tension"] if reg.startswith("OOD3") else ["win_mae", "settling", "jitter", "tension", "return"]
            r1_sum["ood_benchmark"][reg][f"p_Proposed_vs_{oth}"] = {
                c: float(stats.wilcoxon(po[c], oo[c], zero_method="wilcox").pvalue)
                for c in cols
            }
            r1_sum["ood_benchmark"][reg][f"dz_Proposed_vs_{oth}"] = {
                c: round(float((po[c].to_numpy() - oo[c].to_numpy()).mean() / (np.std(po[c].to_numpy() - oo[c].to_numpy(), ddof=1) + 1e-12)), 2)
                for c in cols
            }
            if not reg.startswith("OOD3"):
                p_ret = r1_sum["ood_benchmark"][reg][f"p_Proposed_vs_{oth}"]["return"]
                p_ten = r1_sum["ood_benchmark"][reg][f"p_Proposed_vs_{oth}"]["tension"]
                print(f"    Wilcoxon Proposed vs {oth:15s}: dRet={po['return'].mean()-oo['return'].mean():+.2f} (p={p_ret:.4g}), dTens={po['tension'].mean()-oo['tension'].mean():+.4f} (p={p_ten:.4g})", flush=True)

    (res_dir / "round1_fortification_summary.json").write_text(json.dumps(r1_sum, indent=2), encoding="utf-8")

    # Rebuild round2_cross_engine_2d_summary.json
    r2_sum = {"overall_2d": {}, "wilcoxon_2d": {}, "scenario_2d_s3": {}}
    print("\n--- Independent 60 Hz 2D Cross-Simulator Summary (20 eval seeds) ---", flush=True)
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
            f"  2D {m:20s} | MAE {d['win_mae']['mean']:.3f}+/-{d['win_mae']['sd_eval']:.3f} "
            f"| Settl {d['settling']['mean']:.2f}+/-{d['settling']['sd_eval']:.2f} "
            f"| Jitt {d['jitter']['mean']:.3f} | Tens {d['tension']['mean']:.3f}+/-{d['tension']['sd_eval']:.3f} "
            f"| Expl {d['exploit']['mean']:.3f} | GR {d['gr']['mean']:.3f} "
            f"| S3 {r2_sum['scenario_2d_s3'][m]:+.2f} | Ret {d['return']['mean']:+.2f}+/-{d['return']['sd_eval']:.2f} (SD_tr {d['return']['sd_train']:.2f})",
            flush=True,
        )

    per_e2 = full_2d.groupby(["method", "eval_seed"], as_index=False)[["win_mae", "settling", "jitter", "tension", "exploit", "return"]].mean()
    print("\n--- 60 Hz 2D Wilcoxon Tests ---", flush=True)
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
            w_ret = r2_sum["wilcoxon_2d"][f"{label}_vs_{oth}"]["return"]
            w_ten = r2_sum["wilcoxon_2d"][f"{label}_vs_{oth}"]["tension"]
            if oth in ("FS_PPO_50.1k", "B4_MPC_Smooth", "B4_MPC_MultiObj"):
                print(
                    f"  {label:17s} vs {oth:15s} | dRet={w_ret['delta']:+.3f} (p={w_ret['p']:.4g}, dz={w_ret['dz']:+.2f}) "
                    f"| dTens={w_ten['delta']:+.4f} (p={w_ten['p']:.4g}, dz={w_ten['dz']:+.2f})",
                    flush=True,
                )

    (res_dir / "round2_cross_engine_2d_summary.json").write_text(json.dumps(r2_sum, indent=2), encoding="utf-8")
    print(f"\nALL v6 fair FS-PPO 5-seed validation parity finished in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
