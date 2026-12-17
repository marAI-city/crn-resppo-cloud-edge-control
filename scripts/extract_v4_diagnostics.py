"""Fast diagnostic extraction for 2nd-round Entertainment Computing review polish:
1. Table 8 (M_upd=1 sliding window): 30-seed Mean +/- SD, paired Wilcoxon p-values (Proposed vs 2D/4D MPC),
   and lag-1 win-outcome autocorrelation rho_1 proving why Rolling-10 WinMAE < 0.123 (feedback variance suppression).
2. Term-by-term reward decomposition: Proposed (4.86k) vs FS-PPO (50.1k) vs 4D MPC across 30 seeds.
3. Training-vs-Evaluation gap diagnosis for FS-PPO (50.1k) vs Pure PPO (50.1k):
   stochastic (training sigma) vs deterministic (mu) on M=8/36-step domain-randomized episodes vs M=10/80-step eval.
"""

from __future__ import annotations

from collections import deque
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from combat_balance.agents import ControllableOpponentAI
from combat_balance.controllers import (
    ACTION_DIM,
    ControlGuidedResidualPPOController,
    FrameStackedPPOController,
    GaussianMLPActorCritic,
    MultiObjectiveRLSMPCController,
    PurePPOController,
    STATE_DIM,
    TARGET_WIN_RATE,
    build_state_vector,
    compute_step_reward,
)
from combat_balance.scenarios import ClosedLoopCombatPlant, WindowTelemetry, make_all_scenarios
from combat_balance.simulator import Action, CombatSimulator, OpponentControlParams
from run_benchmark import sample_random_training_segment


def table8_stats_and_autocorr(weights_map: dict[str, dict[str, np.ndarray]]) -> dict:
    df = pd.read_csv(ROOT / "data" / "sliding_window_30seeds_v4.csv")
    cols = ["rolling10_win_mae", "settling_matches", "match_jitter", "tension", "exploit"]
    per_seed = df.groupby(["seed", "window_W", "method"], as_index=False)[cols].mean()

    summary = {}
    pvals = {}
    for W in (1, 5, 10):
        sub = per_seed[per_seed["window_W"] == W]
        summary[f"W{W}"] = {}
        for m in ["B1_Static", "B4_MPC", "B4_MPC_MultiObj", "Proposed_MPC_ResidualPPO"]:
            sm = sub[sub["method"] == m]
            summary[f"W{W}"][m] = {
                c: {"mean": round(float(sm[c].mean()), 4), "sd": round(float(sm[c].std(ddof=1)), 4)}
                for c in cols
            }
        pvals[f"W{W}"] = {}
        prop = sub[sub["method"] == "Proposed_MPC_ResidualPPO"].sort_values("seed")
        for oth in ("B4_MPC", "B4_MPC_MultiObj"):
            o = sub[sub["method"] == oth].sort_values("seed")
            pvals[f"W{W}"][f"Proposed_vs_{oth}"] = {}
            for c in cols:
                res = stats.wilcoxon(prop[c].to_numpy(), o[c].to_numpy(), zero_method="wilcox")
                pvals[f"W{W}"][f"Proposed_vs_{oth}"][c] = float(res.pvalue)

    # Measure lag-1 win-outcome autocorrelation rho_1 for Proposed under W=1, 5, 10 (5 seeds x 5 scenarios)
    autocorr = {}
    for W in (1, 5, 10):
        rhos = []
        for seed in range(6):
            for sc_idx, sc in enumerate(make_all_scenarios()):
                pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
                pol.load_weights(weights_map["proposed_v4"])
                ctrl = ControlGuidedResidualPPOController(
                    pol, residual_scale=0.28, slew_limit=0.25, r_du=2.4,
                    use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True,
                )
                ctrl.reset()
                sim = CombatSimulator(np.random.default_rng(70_000 * seed + 100 * sc_idx + W))
                opp_ai = ControllableOpponentAI()
                rng_c = np.random.default_rng(90_000 * seed + sc_idx)
                buf_w, buf_t, buf_e, buf_x, buf_g, buf_gb, buf_d = (deque(maxlen=W) for _ in range(7))
                wins_seq = []
                tel = None
                for m in range(320):
                    bot, pa, oa = sc.get_step_config(min(sc.total_steps - 1, m // 4))
                    u = ctrl.act(tel, rng_c)
                    res = sim.run_match(bot, opp_ai, pa, oa, OpponentControlParams.from_vector(u))
                    wv = 0.5 if res.draw else (1.0 if res.player_won else 0.0)
                    wins_seq.append(wv)
                    buf_w.append(wv); buf_t.append(res.tension); buf_e.append(res.player_attack_entropy)
                    buf_x.append(res.player_exploit_dominance); buf_g.append(res.game_refinement)
                    buf_gb.append(res.guard_break_rate); buf_d.append(res.duration_ticks)
                    tel = WindowTelemetry(
                        step=m, win_rate=float(np.mean(buf_w)), tension=float(np.mean(buf_t)),
                        entropy=float(np.mean(buf_e)), exploit_dominance=float(np.mean(buf_x)),
                        game_refinement=float(np.mean(buf_g)), guard_break_rate=float(np.mean(buf_gb)),
                        avg_duration=float(np.mean(buf_d)), player_type=bot.name, player_arch=pa.name,
                        franchise=pa.franchise, action_shares=(0.34, 0.33, 0.33),
                    )
                arr = np.asarray(wins_seq)
                if np.std(arr[:-1]) > 1e-6 and np.std(arr[1:]) > 1e-6:
                    rhos.append(float(np.corrcoef(arr[:-1], arr[1:])[0, 1]))
        autocorr[f"W{W}_lag1_win_autocorr"] = round(float(np.mean(rhos)), 4)

    return {"table8_summary": summary, "table8_wilcoxon_p": pvals, "lag1_autocorrelation": autocorr}


def reward_decomposition_and_fs_gap(weights_map: dict[str, dict[str, np.ndarray]]) -> dict:
    # 1. Exact term-by-term reward decomposition on 10 seeds x 5 scenarios: Proposed vs FS-PPO (50.1k) vs 4D MPC
    decomp = {}
    for spec in ("Proposed_MPC_ResidualPPO", "B5_PurePPO_FrameStack", "B4_MPC_MultiObj"):
        terms = {"r_win": [], "r_tension": [], "r_exploit": [], "r_ent": [], "r_du2": [], "r_u2": [], "total": [], "mean_u_norm": [], "mean_du2": []}
        for seed in range(10):
            for sc_idx, sc in enumerate(make_all_scenarios()):
                if spec == "Proposed_MPC_ResidualPPO":
                    pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
                    pol.load_weights(weights_map["proposed_v4"])
                    ctrl = ControlGuidedResidualPPOController(
                        pol, residual_scale=0.28, slew_limit=0.25, r_du=2.4,
                        use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True,
                    )
                elif spec == "B5_PurePPO_FrameStack":
                    pol = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64)
                    pol.load_weights(weights_map["pure_ppo_framestack"])
                    ctrl = FrameStackedPPOController(pol, stack_len=4, deterministic=True)
                else:
                    ctrl = MultiObjectiveRLSMPCController(horizon=5, slew_limit=0.25, q_tension=5.0, q_entropy=3.0, r_du=2.4)
                ctrl.reset()
                plant = ClosedLoopCombatPlant(matches_per_step=10, seed=10_000 * seed + 100 * sc_idx)
                rng_c = np.random.default_rng(50_000 * seed + sc_idx)
                tel, prev_u = None, np.zeros(ACTION_DIM)
                rw, rt, rx, re, rdu, ru, un, du2 = (0.0 for _ in range(8))
                for k in range(sc.total_steps):
                    bot, pa, oa = sc.get_step_config(k)
                    u = ctrl.act(tel, rng_c)
                    tel = plant.step(k, bot, pa, oa, u)
                    we = abs(tel.win_rate - TARGET_WIN_RATE)
                    rw += -4.5 * we**2 - 1.2 * we
                    rt += 0.45 * tel.tension
                    ex = max(0.0, tel.exploit_dominance - 0.48)
                    rx += -2.6 * ex - 3.0 * ex**2
                    re += 0.30 * tel.entropy
                    d2 = float(np.sum((u - prev_u) ** 2))
                    u2 = float(np.dot(u, u))
                    rdu += -0.55 * d2
                    ru += -0.06 * u2
                    un += float(np.linalg.norm(u))
                    du2 += d2
                    prev_u = u.copy()
                terms["r_win"].append(rw); terms["r_tension"].append(rt); terms["r_exploit"].append(rx)
                terms["r_ent"].append(re); terms["r_du2"].append(rdu); terms["r_u2"].append(ru)
                terms["total"].append(rw + rt + rx + re + rdu + ru)
                terms["mean_u_norm"].append(un / sc.total_steps); terms["mean_du2"].append(du2 / sc.total_steps)
        decomp[spec] = {k: round(float(np.mean(v)), 3) for k, v in terms.items()}

    # 2. Stochastic vs Deterministic gap on domain-randomized episodes (M=8, 36 steps) for FS-PPO 50.1k & Pure PPO 50.1k
    gap = {}
    for name, key, is_fs in [("PurePPO_50k", "pure_ppo_long", False), ("FS_PPO_50k", "pure_ppo_framestack", True)]:
        pol = GaussianMLPActorCritic(STATE_DIM * (4 if is_fs else 1), ACTION_DIM, hidden=(64 if is_fs else 32))
        pol.load_weights(weights_map[key])
        mean_std = float(np.mean(np.exp(np.clip(pol.params["log_std"], -2.2, -0.15))))
        gap[name] = {"learned_policy_std": round(mean_std, 4)}
        for det in (False, True):
            rets, jitts, maes = [], [], []
            for ep in range(24):
                rng = np.random.default_rng(88000 + ep)
                ctrl = FrameStackedPPOController(pol, stack_len=4, deterministic=det) if is_fs else PurePPOController(pol, deterministic=det)
                ctrl.reset()
                plant = ClosedLoopCombatPlant(matches_per_step=8, seed=99000 + ep)
                seg1, seg2 = sample_random_training_segment(rng), sample_random_training_segment(rng)
                sw = int(rng.integers(12, 26))
                tel, prev_u = None, np.zeros(ACTION_DIM)
                ep_r, errs, u_h = 0.0, [], []
                for k in range(36):
                    bot, pa, oa = seg1 if k < sw else seg2
                    u = ctrl.act(tel, rng)
                    tel = plant.step(k, bot, pa, oa, u)
                    ep_r += compute_step_reward(tel, u, prev_u, True, True)
                    errs.append(abs(tel.win_rate - TARGET_WIN_RATE))
                    u_h.append(u)
                    prev_u = u.copy()
                rets.append(ep_r); maes.append(float(np.mean(errs)))
                jitts.append(float(np.mean(np.linalg.norm(np.diff(np.asarray(u_h), axis=0), axis=1))))
            lbl = "deterministic_dr_M8" if det else "stochastic_dr_M8"
            gap[name][lbl] = {
                "mean_return": round(float(np.mean(rets)), 2),
                "mean_mae": round(float(np.mean(maes)), 4),
                "mean_jitter": round(float(np.mean(jitts)), 4),
            }
    return {"reward_decomposition_10seeds": decomp, "train_vs_eval_gap": gap}


def main() -> None:
    npz_w = np.load(ROOT / "data" / "trained_policies.npz")
    weights_map: dict[str, dict[str, np.ndarray]] = {}
    for k in npz_w.files:
        m, p = k.split("__", 1)
        weights_map.setdefault(m, {})[p] = npz_w[k]

    res1 = table8_stats_and_autocorr(weights_map)
    res2 = reward_decomposition_and_fs_gap(weights_map)
    out = {**res1, **res2}
    out_path = ROOT / "results" / "v4_review2_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
