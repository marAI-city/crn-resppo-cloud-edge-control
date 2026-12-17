"""Consistent Error-Gated hyperparameter sensitivity analysis (beta_0 x slew_limit).

Matches main benchmark protocol exactly: matches_per_step=10, error_gate_kappa=22.0,
paired seeds 0..14, including beta_0=0.0 to verify an interior optimum.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from combat_balance.controllers import (
    ACTION_DIM,
    ControlGuidedResidualPPOController,
    GaussianMLPActorCritic,
    STATE_DIM,
    TARGET_WIN_RATE,
    compute_step_reward,
)
from combat_balance.scenarios import ClosedLoopCombatPlant, make_all_scenarios


def eval_grid_point(args: tuple[float, float, dict[str, np.ndarray], int]) -> dict:
    beta, slew, weights, n_seeds = args
    maes, jitters, exploits, tensions, returns = [], [], [], [], []
    for seed in range(n_seeds):
        for sc_idx, _ in enumerate(make_all_scenarios()):
            sc = make_all_scenarios()[sc_idx]
            pol = GaussianMLPActorCritic(STATE_DIM, ACTION_DIM, hidden=32)
            pol.load_weights(weights)
            ctrl = ControlGuidedResidualPPOController(
                pol,
                residual_scale=beta,
                slew_limit=slew,
                use_slew_barrier=True,
                use_guard_break_rule=True,
                error_gate_kappa=22.0,
                deterministic=True,
            )
            ctrl.reset()
            plant = ClosedLoopCombatPlant(matches_per_step=10, seed=10_000 * seed + 100 * sc_idx)
            rng_c = np.random.default_rng(50_000 * seed + sc_idx)
            tel = None
            prev_u = np.zeros(ACTION_DIM)
            u_hist = np.zeros((sc.total_steps, ACTION_DIM))
            w_errs, exps, tens, rews = [], [], [], []
            for k in range(sc.total_steps):
                bot, pa, oa = sc.get_step_config(k)
                u = ctrl.act(tel, rng_c)
                tel = plant.step(k, bot, pa, oa, u)
                u_hist[k] = u
                w_errs.append(abs(tel.win_rate - TARGET_WIN_RATE))
                exps.append(tel.exploit_dominance)
                tens.append(tel.tension)
                rews.append(compute_step_reward(tel, u, prev_u, True, True))
                prev_u = u.copy()
            maes.append(float(np.mean(w_errs)))
            jitters.append(float(np.mean(np.linalg.norm(np.diff(u_hist, axis=0), axis=1))))
            exploits.append(float(np.mean(exps)))
            tensions.append(float(np.mean(tens)))
            returns.append(float(np.sum(rews)))
    return {
        "beta": beta,
        "slew_limit": slew,
        "win_mae": float(np.mean(maes)),
        "control_jitter": float(np.mean(jitters)),
        "tension": float(np.mean(tensions)),
        "exploit_dominance": float(np.mean(exploits)),
        "episode_return": float(np.mean(returns)),
    }


def main() -> None:
    t0 = time.perf_counter()
    npz = np.load(ROOT / "data" / "trained_policies.npz")
    weights = {k.split("__", 1)[1]: npz[k] for k in npz.files if k.startswith("proposed__")}

    n_seeds = 15
    grid = [
        (beta, slew, weights, n_seeds)
        for beta in (0.00, 0.15, 0.28, 0.45)
        for slew in (0.15, 0.25, 0.40)
    ]
    with ProcessPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(eval_grid_point, grid))

    df = pd.DataFrame(rows)
    out_csv = ROOT / "results" / "sensitivity_grid.csv"
    df.to_csv(out_csv, index=False)
    total_matches = len(grid) * n_seeds * 5 * 80 * 10
    print(f"Sensitivity grid ({total_matches:,} matches) finished in {time.perf_counter() - t0:.1f}s -> {out_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
