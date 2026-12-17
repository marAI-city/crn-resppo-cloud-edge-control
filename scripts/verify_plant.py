"""Verify dual-franchise (SF6 & Tekken 8) 6-character combat plant calibration."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from combat_balance.agents import BalancedTacticalBot, ExploitUCBBot
from combat_balance.scenarios import ClosedLoopCombatPlant
from combat_balance.simulator import ARCHETYPES, Action


def main() -> None:
    print(f"{'Character':<13} | {'Franchise':<16} | {'u=-1 WR':>7} | {'u=0 WR':>7} | {'u=+1 WR':>7} | {'GB Rate':>7} | {'GR':>6}")
    print("-" * 82)
    for idx, (name, arch) in enumerate(ARCHETYPES.items()):
        wrs = []
        gbs = []
        grs = []
        for u_val in (-1.0, 0.0, 1.0):
            plant = ClosedLoopCombatPlant(matches_per_step=40, seed=300 + idx)
            tel = plant.step(0, BalancedTacticalBot(0.72), arch, ARCHETYPES["SF6_Ryu"], np.full(4, u_val))
            wrs.append(tel.win_rate)
            gbs.append(tel.guard_break_rate)
            grs.append(tel.game_refinement)
        print(
            f"{name:<13} | {arch.franchise:<16} | {wrs[0]:7.3f} | {wrs[1]:7.3f} | {wrs[2]:7.3f} | "
            f"{gbs[1]:7.3f} | {grs[1]:6.3f}"
        )


if __name__ == "__main__":
    main()
