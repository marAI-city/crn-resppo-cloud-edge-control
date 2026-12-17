"""Round 2: Independent 60 Hz 2D Cross-Simulator Zero-Shot Transfer Benchmark (12-worker parallel).

Tests 1D-trained Proposed (5 training seeds, 4.86k) and 1D-trained FS-PPO (5 training seeds, 50.1k)
with ZERO retraining on a genuinely distinct 60 Hz 2D fighting plant featuring:
- 2D (x, y) jump arcs, gravity, corner pushback
- 11 actions, High/Mid/Low guard mixups, moving Fireball projectiles, unblockable Command Throws,
  and Super Meter 2-hit EX combos
across 3 non-stationary 2D scenarios x 20 paired eval seeds!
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
    FrameStackedPPOController,
    GaussianMLPActorCritic,
    HeuristicDDAController,
    MultiObjectiveRLSMPCController,
    PIDController,
    RLSMPCController,
    STATE_DIM,
    StaticController,
    TARGET_WIN_RATE,
    compute_step_reward,
)
from combat_balance.plant_2d_cross import (
    Action2D,
    ClosedLoop2DPlant,
    PROFILES_2D,
    Spammer2DBot,
    Tactical2DBot,
)
from run_benchmark import compute_max_overshoot, compute_settling_time

TRAIN_SEEDS = [101, 202, 303, 404, 505]


def get_2d_scenarios():
    # 3 distinct non-stationary 60 Hz 2D scenarios (60 steps x 10 matches = 600 matches/ep)
    return [
        ("2D_S1_ZoningStepShift", (20, 40)),
        ("2D_S2_MixupGrapplerRoster", (15, 30, 45)),
        ("2D_S3_ProjectileThrowSpam", (20, 40)),
    ]


def step_config_2d(sc_name: str, k: int, bots: dict):
    if sc_name == "2D_S1_ZoningStepShift":
        if k < 20: return bots["nov"], PROFILES_2D["2D_Zoner"], PROFILES_2D["2D_Zoner"]
        if k < 40: return bots["zon"], PROFILES_2D["2D_Zoner"], PROFILES_2D["2D_Zoner"]
        return bots["mix"], PROFILES_2D["2D_Mixup"], PROFILES_2D["2D_Zoner"]
    if sc_name == "2D_S2_MixupGrapplerRoster":
        if k < 15: return bots["zon"], PROFILES_2D["2D_Zoner"], PROFILES_2D["2D_Zoner"]
        if k < 30: return bots["mix"], PROFILES_2D["2D_Mixup"], PROFILES_2D["2D_Grappler"]
        if k < 45: return bots["grp"], PROFILES_2D["2D_Grappler"], PROFILES_2D["2D_Mixup"]
        return bots["nov"], PROFILES_2D["2D_Mixup"], PROFILES_2D["2D_Grappler"]
    # 2D_S3_ProjectileThrowSpam
    if k < 20: return bots["zon"], PROFILES_2D["2D_Zoner"], PROFILES_2D["2D_Zoner"]
    if k < 40: return bots["sp_fb"], PROFILES_2D["2D_Zoner"], PROFILES_2D["2D_Mixup"]
    return bots["sp_th"], PROFILES_2D["2D_Grappler"], PROFILES_2D["2D_Zoner"]


def _eval_2d_worker(args: tuple[str, int, dict[str, np.ndarray] | None, list[int]]) -> list[dict]:
    spec, tseed, weights, eval_seeds = args

    def make_ctrl():
        if spec == "B1_Static": return StaticController()
        if spec == "B2_HeuristicDDA": return HeuristicDDAController()
        if spec == "B3_PID": return PIDController()
        if spec == "B4_MPC_Smooth": return RLSMPCController(horizon=5, slew_limit=0.25, r_du=2.4)
        if spec == "B4_MPC_MultiObj": return MultiObjectiveRLSMPCController(horizon=5, slew_limit=0.25, q_tension=5.0, q_entropy=3.0, r_du=2.4)
        if spec == "Proposed_4.9k":
            pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32); pol.load_weights(weights)
            return ControlGuidedResidualPPOController(pol, residual_scale=0.28, slew_limit=0.25, r_du=2.4, use_slew_barrier=True, use_guard_break_rule=False, error_gate_kappa=22.0, deterministic=True)
        if spec == "FS_PPO_50.1k":
            pol = GaussianMLPActorCritic(STATE_DIM * 4, ACTION_DIM, hidden=64); pol.load_weights(weights)
            return FrameStackedPPOController(pol, stack_len=4, deterministic=True)
        raise ValueError(spec)

    rows = []
    T = 60
    for eseed in eval_seeds:
        for sc_idx, (sc_name, dist_steps) in enumerate(get_2d_scenarios()):
            ctrl = make_ctrl(); ctrl.reset()
            plant = ClosedLoop2DPlant(matches_per_step=10, seed=800_000 + 1000 * eseed + 50 * sc_idx)
            rng_c = np.random.default_rng(900_000 + 100 * eseed + sc_idx)
            bots = {
                "nov": Tactical2DBot("novice", 0.22),
                "zon": Tactical2DBot("zoner", 0.78),
                "mix": Tactical2DBot("mixup", 0.88),
                "grp": Tactical2DBot("grappler", 0.90),
                "sp_fb": Spammer2DBot(Action2D.FIREBALL, 0.85),
                "sp_th": Spammer2DBot(Action2D.COMMAND_THROW, 0.88),
            }
            w_h, t_h, x_h, g_h, r_h = (np.zeros(T) for _ in range(5))
            u_h = np.zeros((T, ACTION_DIM))
            tel, prev_u = None, np.zeros(ACTION_DIM)
            for k in range(T):
                bot, pp, op = step_config_2d(sc_name, k, bots)
                u = ctrl.act(tel, rng_c)
                tel = plant.step(k, bot, pp, op, u)
                w_h[k], t_h[k], x_h[k], g_h[k], u_h[k] = tel.win_rate, tel.tension, tel.exploit_dominance, tel.game_refinement, u
                r_h[k] = compute_step_reward(tel, u, prev_u, True, True)
                prev_u = u.copy()
            du = np.linalg.norm(np.diff(u_h, axis=0), axis=1)
            rows.append({
                "scenario": sc_name, "method": spec, "train_seed": tseed, "eval_seed": eseed,
                "win_mae": float(np.mean(np.abs(w_h - TARGET_WIN_RATE))),
                "max_overshoot": compute_max_overshoot(w_h, dist_steps),
                "settling": compute_settling_time(w_h, dist_steps),
                "jitter": float(np.mean(du)),
                "tension": float(np.mean(t_h)),
                "exploit": float(np.mean(x_h)),
                "gr": float(np.mean(g_h)),
                "return": float(np.sum(r_h)),
            })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    data_dir = ROOT / "data"
    res_dir = ROOT / "results"

    npz = np.load(data_dir / "multiseed_5x_policies.npz")
    ms_weights: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for k in npz.files:
        m, s_str, pname = k.split("__", 2)
        s = int(s_str[1:])
        ms_weights.setdefault(m, {}).setdefault(s, {})[pname] = npz[k]

    eval_seeds = list(range(20))
    tasks = [
        ("B1_Static", 0, None, eval_seeds),
        ("B2_HeuristicDDA", 0, None, eval_seeds),
        ("B3_PID", 0, None, eval_seeds),
        ("B4_MPC_Smooth", 0, None, eval_seeds),
        ("B4_MPC_MultiObj", 0, None, eval_seeds),
    ]
    for s in TRAIN_SEEDS:
        tasks.append(("Proposed_4.9k", s, ms_weights["proposed_4.9k"][s], eval_seeds))
        tasks.append(("FS_PPO_50.1k", s, ms_weights["framestack_50.1k"][s], eval_seeds))

    print("=== Round 2: Running 60 Hz 2D Cross-Simulator Zero-Shot Transfer Benchmark (12 workers) ===", flush=True)
    all_rows = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for r in ex.map(_eval_2d_worker, tasks):
            all_rows.extend(r)

    df = pd.DataFrame(all_rows)
    df.to_csv(data_dir / "round2_cross_engine_2d.csv", index=False)

    # Eval-seed level aggregation (averaging over 3 scenarios & 5 train seeds for RL methods -> N=20 paired eval seeds)
    per_e = df.groupby(["method", "eval_seed"], as_index=False)[["win_mae", "settling", "jitter", "tension", "exploit", "gr", "return"]].mean()
    order = ["B1_Static", "B2_HeuristicDDA", "B3_PID", "B4_MPC_Smooth", "B4_MPC_MultiObj", "FS_PPO_50.1k", "Proposed_4.9k"]
    print("\n=== 60 Hz 2D CROSS-SIMULATOR ZERO-SHOT SUMMARY (20 Paired Eval Seeds x 3 Scenarios) ===", flush=True)
    summary = {}
    for m in order:
        sub = per_e[per_e["method"] == m]
        summary[m] = {c: {"mean": round(float(sub[c].mean()), 4), "sd": round(float(sub[c].std(ddof=1)), 4)} for c in ["win_mae", "settling", "jitter", "tension", "exploit", "gr", "return"]}
        d = summary[m]
        print(
            f"  {m:<18} | MAE {d['win_mae']['mean']:.3f}±{d['win_mae']['sd']:.3f} | "
            f"Settl {d['settling']['mean']:5.2f} | Jitt {d['jitter']['mean']:.3f} | "
            f"Tens {d['tension']['mean']:.3f} | Expl {d['exploit']['mean']:.3f} | "
            f"GR {d['gr']['mean']:.3f} | Ret {d['return']['mean']:+6.2f}±{d['return']['sd']:.2f}",
            flush=True,
        )

    # Paired Wilcoxon tests on 2D cross-engine (N=20 eval seeds)
    p_sub = per_e[per_e["method"] == "Proposed_4.9k"].sort_values("eval_seed")
    pvals = {}
    for oth in ("FS_PPO_50.1k", "B4_MPC_MultiObj", "B4_MPC_Smooth", "B2_HeuristicDDA", "B3_PID"):
        o_sub = per_e[per_e["method"] == oth].sort_values("eval_seed")
        pvals[f"Proposed_vs_{oth}"] = {}
        for c in ["win_mae", "settling", "jitter", "tension", "exploit", "return"]:
            diff = p_sub[c].to_numpy() - o_sub[c].to_numpy()
            res = stats.wilcoxon(p_sub[c], o_sub[c], zero_method="wilcox")
            dz = float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))
            pvals[f"Proposed_vs_{oth}"][c] = {"delta": round(float(np.mean(diff)), 4), "p": float(res.pvalue), "dz": round(dz, 2)}

    by_scen = df.groupby(["scenario", "method"])[["win_mae", "jitter", "tension", "exploit", "return"]].mean().round(4)
    print("\n--- Per-Scenario 2D Cross-Engine Means ---", flush=True)
    print(by_scen.to_string(), flush=True)

    # Inter-training-seed summary on 2D cross-engine (N=5 train seeds)
    rl_tseed = df[df["method"].isin(["Proposed_4.9k", "FS_PPO_50.1k"])].groupby(["method", "train_seed"], as_index=False)[["win_mae", "jitter", "tension", "return"]].mean()
    tseed_2d = {
        m: {c: {"mean": round(float(g[c].mean()), 4), "train_seed_sd": round(float(g[c].std(ddof=1)), 4)} for c in ["win_mae", "jitter", "tension", "return"]}
        for m, g in rl_tseed.groupby("method")
    }

    out = {"overall_2d": summary, "wilcoxon_2d": pvals, "inter_train_seed_2d": tseed_2d}
    (res_dir / "round2_cross_engine_2d_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nROUND 2 60 Hz 2D CROSS-SIMULATOR BENCHMARK DONE in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
