"""Five dual-franchise (Street Fighter 6 & Tekken 8) non-stationary disturbance scenarios."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from combat_balance.agents import (
    AggressiveRushBot,
    BalancedTacticalBot,
    ControllableOpponentAI,
    DefensiveCounterBot,
    ExploitUCBBot,
    NoviceBot,
    PlayerBot,
)
from combat_balance.simulator import (
    ARCHETYPES,
    Action,
    CharacterArchetype,
    CombatSimulator,
    OpponentControlParams,
)


@dataclass(frozen=True)
class WindowTelemetry:
    """Aggregated telemetry output y_k over M matches at control step k."""

    step: int
    win_rate: float
    tension: float
    entropy: float
    exploit_dominance: float
    game_refinement: float
    guard_break_rate: float
    avg_duration: float
    player_type: str
    player_arch: str
    franchise: str
    action_shares: tuple[float, float, float]  # (Light, Heavy, Jump) shares


class CombatScenario:
    name: str = "base"
    total_steps: int = 80
    disturbance_steps: tuple[int, ...] = ()

    def get_step_config(self, step: int) -> tuple[PlayerBot, CharacterArchetype, CharacterArchetype]:
        raise NotImplementedError


class SF6StepSkillShiftScenario(CombatScenario):
    """S1 (Street Fighter 6): Abrupt skill step shifts Novice -> Balanced -> DefensiveCounter (Ryu)."""

    name = "S1_SF6_StepShift"
    total_steps = 80
    disturbance_steps = (25, 55)

    def __init__(self) -> None:
        self._novice = NoviceBot(skill_level=0.18)
        self._balanced = BalancedTacticalBot(skill_level=0.72)
        self._counter = DefensiveCounterBot(skill_level=0.90)

    def get_step_config(self, step: int) -> tuple[PlayerBot, CharacterArchetype, CharacterArchetype]:
        if step < 25:
            bot = self._novice
        elif step < 55:
            bot = self._balanced
        else:
            bot = self._counter
        return bot, ARCHETYPES["SF6_Ryu"], ARCHETYPES["SF6_Ryu"]


class T8RampProgressionScenario(CombatScenario):
    """S2 (Tekken 8): Smooth continuous skill ramp from 0.15 to 0.95 (Jin vs King)."""

    name = "S2_T8_RampProgression"
    total_steps = 80
    disturbance_steps = (0,)

    def __init__(self) -> None:
        self._bot = BalancedTacticalBot(skill_level=0.15)

    def get_step_config(self, step: int) -> tuple[PlayerBot, CharacterArchetype, CharacterArchetype]:
        progress = step / max(1, self.total_steps - 1)
        self._bot.skill = 0.15 + 0.80 * progress
        return self._bot, ARCHETYPES["T8_Jin"], ARCHETYPES["T8_King"]


class DualExploitShockScenario(CombatScenario):
    """S3 (Cross-Franchise Exploit Shock): SF6 Cammy light-spam -> T8 King adaptive UCB1 exploit."""

    name = "S3_Dual_ExploitShock"
    total_steps = 80
    disturbance_steps = (20, 50)

    def __init__(self) -> None:
        self._balanced = BalancedTacticalBot(skill_level=0.68)
        self._ucb_light = ExploitUCBBot(preferred_exploit=Action.LIGHT_PUNCH)
        self._ucb_adaptive = ExploitUCBBot(preferred_exploit=None, exploration_c=0.65)

    def get_step_config(self, step: int) -> tuple[PlayerBot, CharacterArchetype, CharacterArchetype]:
        if step < 20:
            return self._balanced, ARCHETYPES["SF6_Ryu"], ARCHETYPES["SF6_Ryu"]
        if step < 50:
            return self._ucb_light, ARCHETYPES["SF6_Cammy"], ARCHETYPES["SF6_Ryu"]
        if step == 50:
            self._ucb_adaptive.reset_bandit(preferred_exploit=None)
        return self._ucb_adaptive, ARCHETYPES["T8_King"], ARCHETYPES["T8_Jin"]


class SF6RosterSwitchScenario(CombatScenario):
    """S4 (Street Fighter 6 Asymmetric Roster): Ryu -> Cammy (Rush) -> Zangief (Grappler) -> Cammy (Novice)."""

    name = "S4_SF6_RosterSwitch"
    total_steps = 80
    disturbance_steps = (20, 40, 60)

    def __init__(self) -> None:
        self._balanced = BalancedTacticalBot(skill_level=0.70)
        self._rush = AggressiveRushBot(skill_level=0.82)
        self._counter = DefensiveCounterBot(skill_level=0.88)
        self._novice = NoviceBot(skill_level=0.22)

    def get_step_config(self, step: int) -> tuple[PlayerBot, CharacterArchetype, CharacterArchetype]:
        if step < 20:
            return self._balanced, ARCHETYPES["SF6_Ryu"], ARCHETYPES["SF6_Ryu"]
        if step < 40:
            return self._rush, ARCHETYPES["SF6_Cammy"], ARCHETYPES["SF6_Zangief"]
        if step < 60:
            return self._counter, ARCHETYPES["SF6_Zangief"], ARCHETYPES["SF6_Cammy"]
        return self._novice, ARCHETYPES["SF6_Cammy"], ARCHETYPES["SF6_Zangief"]


class T8RosterSwitchScenario(CombatScenario):
    """S5 (Tekken 8 Asymmetric Roster): Jin -> Hwoarang (Stance Rush) -> King (Grappler) -> Jin (Novice)."""

    name = "S5_T8_RosterSwitch"
    total_steps = 80
    disturbance_steps = (20, 40, 60)

    def __init__(self) -> None:
        self._balanced = BalancedTacticalBot(skill_level=0.72)
        self._rush = AggressiveRushBot(skill_level=0.84)
        self._counter = DefensiveCounterBot(skill_level=0.88)
        self._novice = NoviceBot(skill_level=0.22)

    def get_step_config(self, step: int) -> tuple[PlayerBot, CharacterArchetype, CharacterArchetype]:
        if step < 20:
            return self._balanced, ARCHETYPES["T8_Jin"], ARCHETYPES["T8_Jin"]
        if step < 40:
            return self._rush, ARCHETYPES["T8_Hwoarang"], ARCHETYPES["T8_King"]
        if step < 60:
            return self._counter, ARCHETYPES["T8_King"], ARCHETYPES["T8_Hwoarang"]
        return self._novice, ARCHETYPES["T8_Jin"], ARCHETYPES["T8_King"]


def make_all_scenarios() -> list[CombatScenario]:
    return [
        SF6StepSkillShiftScenario(),
        T8RampProgressionScenario(),
        DualExploitShockScenario(),
        SF6RosterSwitchScenario(),
        T8RosterSwitchScenario(),
    ]


class ClosedLoopCombatPlant:
    """Evaluates a batch of M duels at each control step k."""

    def __init__(self, matches_per_step: int = 12, seed: int = 0) -> None:
        self.matches_per_step = matches_per_step
        self.rng = np.random.default_rng(seed)
        self.sim = CombatSimulator(self.rng)
        self.opp_ai = ControllableOpponentAI()

    def step(
        self,
        step_idx: int,
        player_bot: PlayerBot,
        player_arch: CharacterArchetype,
        opponent_arch: CharacterArchetype,
        u: np.ndarray,
    ) -> WindowTelemetry:
        params = OpponentControlParams.from_vector(u)
        wins = 0.0
        tensions, entropies, exploits, grs, gbs, durations = [], [], [], [], [], []
        atk_totals = np.zeros(3, dtype=np.float64)

        for _ in range(self.matches_per_step):
            res = self.sim.run_match(
                player_bot=player_bot,
                opponent_bot=self.opp_ai,
                player_arch=player_arch,
                opponent_arch=opponent_arch,
                control_params=params,
            )
            wins += 0.5 if res.draw else (1.0 if res.player_won else 0.0)
            tensions.append(res.tension)
            entropies.append(res.player_attack_entropy)
            exploits.append(res.player_exploit_dominance)
            grs.append(res.game_refinement)
            gbs.append(res.guard_break_rate)
            durations.append(res.duration_ticks)
            atk_totals[0] += res.player_action_counts[int(Action.LIGHT_PUNCH)]
            atk_totals[1] += res.player_action_counts[int(Action.HEAVY_STRIKE)]
            atk_totals[2] += res.player_action_counts[int(Action.JUMP_STRIKE)]

        atk_sum = max(1.0, float(atk_totals.sum()))
        shares = (
            float(atk_totals[0] / atk_sum),
            float(atk_totals[1] / atk_sum),
            float(atk_totals[2] / atk_sum),
        )

        return WindowTelemetry(
            step=step_idx,
            win_rate=float(wins / self.matches_per_step),
            tension=float(np.mean(tensions)),
            entropy=float(np.mean(entropies)),
            exploit_dominance=float(np.mean(exploits)),
            game_refinement=float(np.mean(grs)),
            guard_break_rate=float(np.mean(gbs)),
            avg_duration=float(np.mean(durations)),
            player_type=player_bot.name,
            player_arch=player_arch.name,
            franchise=player_arch.franchise,
            action_shares=shares,
        )
