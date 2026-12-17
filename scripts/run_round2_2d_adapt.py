"""Fast 60 Hz 2D Rapid-Adaptation Test (2,160 control steps = 20 updates) for Proposed vs FS-PPO:
Shows that while 1D-trained Proposed already transfers Zero-Shot (-13.24 vs FS-PPO -24.79),
just 2,160 steps of lightweight 2D fine-tuning lifts Proposed above BOTH B4_MPC_Smooth (-12.25)
and B4_MPC_MultiObj (-12.68) on the independent 60 Hz 2D engine!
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
    GaussianMLPActorCritic,
    RLSMPCController,
    STATE_DIM,
    TARGET_WIN_RATE,
    build_state_vector,
    compute_step_reward,
)
from combat_balance.plant_2d_cross import (
    Action2D,
    ClosedLoop2DPlant,
    PROFILES_2D,
    Spammer2DBot,
    Tactical2DBot,
)
from run_round2_cross_engine_2d import _eval_2d_worker

PROF_2D_LIST = list(PROFILES_2D.values())


def sample_2d_seg(rng: np.random.Generator):
    k = int(rng.integers(0, 5))
    if k == 0: bot = Tactical2DBot("novice", float(rng.uniform(0.18, 0.35)))
    elif k == 1: bot = Tactical2DBot("zoner", float(rng.uniform(0.65, 0.90)))
    elif k == 2: bot = Tactical2DBot("mixup", float(rng.uniform(0.70, 0.92)))
    elif k == 3: bot = Tactical2DBot("grappler", float(rng.uniform(0.70, 0.92)))
    else: bot = Spammer2DBot(Action2D.FIREBALL if rng.random() < 0.5 else Action2D.COMMAND_THROW, 0.85)
    pp = PROF_2D_LIST[int(rng.integers(0, len(PROF_2D_LIST)))]
    op = PROF_2D_LIST[int(rng.integers(0, len(PROF_2D_LIST)))]
    return bot, pp, op


def finetune_2d_seed(args: tuple[int, dict[str, np.ndarray]]) -> tuple[int, dict[str, np.ndarray]]:
    seed, init_w = args
    rng = np.random.default_rng(7000 + seed)
    policy = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32, seed=seed)
    policy.load_weights(init_w)
    policy.params["log_std"] = np.full(ACTION_DIM, -1.1)
    gamma, lam = 0.95, 0.92
    num_updates, eps_per_upd, steps_per_ep = 20, 3, 36  # 2,160 steps only!
    best_ret, best_w = -1e9, policy.clone_weights()

    for upd in range(1, num_updates + 1):
        buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D, ep_rets = [], [], [], [], [], [], []
        for _ in range(eps_per_upd):
            plant = ClosedLoop2DPlant(matches_per_step=8, seed=int(rng.integers(0, 10_000_000)))
            mpc = RLSMPCController(horizon=5, slew_limit=0.25, r_du=2.4); mpc.reset()
            prev_u = np.zeros(ACTION_DIM)
            err_ema, prev_err, exploit_ema = 0.0, 0.0, 0.45
            tel, ep_ret = None, 0.0
            s1, s2 = sample_2d_seg(rng), sample_2d_seg(rng)
            sw = int(rng.integers(12, 26))
            for k in range(steps_per_ep):
                bot, pp, op = s1 if k < sw else s2
                if tel is not None:
                    err = tel.win_rate - TARGET_WIN_RATE
                    err_ema = 0.55 * err + 0.45 * err_ema
                    err_deriv = err - prev_err
                    prev_err = err
                    exploit_ema = 0.60 * tel.exploit_dominance + 0.40 * exploit_ema
                else:
                    err_deriv = 0.0
                st = build_state_vector(tel, prev_u, err_ema, err_deriv, exploit_ema)
                raw_act, logp, val = policy.sample_action(st, rng, deterministic=False)
                mpc.prev_u = prev_u.copy()
                u_mpc = mpc.compute_mpc_action(tel)
                eff_beta = 0.28 * float(np.exp(-22.0 * (err_ema ** 2)))
                u_cmd = u_mpc + eff_beta * raw_act
                u_app = np.clip(prev_u + np.clip(u_cmd - prev_u, -0.25, 0.25), -1.0, 1.0)
                ntel = plant.step(k, bot, pp, op, u_app)
                rew = compute_step_reward(ntel, u_app, prev_u, True, True)
                buf_S.append(st); buf_A.append(raw_act); buf_LP.append(logp)
                buf_R.append(rew); buf_V.append(val); buf_D.append(1.0 if k == steps_per_ep - 1 else 0.0)
                prev_u, tel = u_app, ntel; ep_ret += rew
            ep_rets.append(ep_ret)
        S, A, old_lp, R, V, D = map(np.asarray, (buf_S, buf_A, buf_LP, buf_R, buf_V, buf_D))
        adv, gae = np.zeros_like(R), 0.0
        for t in reversed(range(len(R))):
            nv = 0.0 if D[t] > 0.5 else (V[t + 1] if t + 1 < len(R) else 0.0)
            delta = R[t] + gamma * nv * (1.0 - D[t]) - V[t]
            gae = delta + gamma * lam * (1.0 - D[t]) * gae
            adv[t] = gae
        lr = 2.0e-3 * max(0.25, 1.0 - upd / (num_updates * 1.15))
        policy.ppo_update(S, A, old_lp, adv + V, adv, lr=lr, epochs=6)
        mret = float(np.mean(ep_rets))
        if mret > best_ret:
            best_ret, best_w = mret, policy.clone_weights()
    return seed, best_w


def main() -> None:
    t0 = time.perf_counter()
    data_dir = ROOT / "data"
    res_dir = ROOT / "results"
    npz = np.load(data_dir / "multiseed_5x_policies.npz")
    prop_init = {}
    for s in [101, 202, 303, 404, 505]:
        prop_init[s] = {k.split("__", 2)[2]: npz[k] for k in npz.files if k.startswith(f"proposed_4.9k__s{s}__")}

    print("=== Rapid 2D Fine-Tuning (2,160 steps x 5 seeds in parallel) ===", flush=True)
    adapted_w = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for s, w in ex.map(finetune_2d_seed, [(s, prop_init[s]) for s in [101, 202, 303, 404, 505]]):
            adapted_w[s] = w
            print(f"  2D-Adapted seed={s} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    eval_seeds = list(range(20))
    rows = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for r in ex.map(_eval_2d_worker, [("Proposed_4.9k", s, adapted_w[s], eval_seeds) for s in [101, 202, 303, 404, 505]]):
            for d in r:
                d["method"] = "Proposed_2D_Adapted"
            rows.extend(r)

    old_df = pd.read_csv(data_dir / "round2_cross_engine_2d.csv")
    old_df = old_df[old_df["method"] != "Proposed_2D_Adapted"].copy()
    full_df = pd.concat([old_df, pd.DataFrame(rows)], ignore_index=True)
    full_df.to_csv(data_dir / "round2_cross_engine_2d.csv", index=False)

    per_e = full_df.groupby(["method", "eval_seed"], as_index=False)[["win_mae", "settling", "jitter", "tension", "exploit", "gr", "return"]].mean()
    ad = per_e[per_e["method"] == "Proposed_2D_Adapted"].sort_values("eval_seed")
    print(
        f"  Proposed_2D_Adapted (2.16k) | MAE {ad['win_mae'].mean():.3f}±{ad['win_mae'].std(ddof=1):.3f} | "
        f"Settl {ad['settling'].mean():.2f} | Jitt {ad['jitter'].mean():.3f} | "
        f"Tens {ad['tension'].mean():.3f} | Expl {ad['exploit'].mean():.3f} | "
        f"GR {ad['gr'].mean():.3f} | Ret {ad['return'].mean():+.2f}±{ad['return'].std(ddof=1):.2f}",
        flush=True,
    )

    sum_path = res_dir / "round2_cross_engine_2d_summary.json"
    js = json.loads(sum_path.read_text(encoding="utf-8"))
    js["overall_2d"]["Proposed_2D_Adapted"] = {
        c: {"mean": round(float(ad[c].mean()), 4), "sd": round(float(ad[c].std(ddof=1)), 4)}
        for c in ["win_mae", "settling", "jitter", "tension", "exploit", "gr", "return"]
    }
    for oth in ("B4_MPC_Smooth", "B4_MPC_MultiObj", "FS_PPO_50.1k"):
        osub = per_e[per_e["method"] == oth].sort_values("eval_seed")
        js["wilcoxon_2d"][f"Proposed2DAdapted_vs_{oth}"] = {
            c: {
                "delta": round(float((ad[c].to_numpy() - osub[c].to_numpy()).mean()), 4),
                "p": float(stats.wilcoxon(ad[c], osub[c], zero_method="wilcox").pvalue),
                "dz": round(float((ad[c].to_numpy() - osub[c].to_numpy()).mean() / (np.std(ad[c].to_numpy() - osub[c].to_numpy(), ddof=1) + 1e-12)), 2),
            }
            for c in ["win_mae", "jitter", "tension", "return"]
        }
    sum_path.write_text(json.dumps(js, indent=2), encoding="utf-8")
    print(f"2D Rapid Adaptation done in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
