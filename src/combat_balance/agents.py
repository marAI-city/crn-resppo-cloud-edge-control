"""Five diverse player bot archetypes (including UCB1 exploit-seeker) and controllable AI opponent."""

from __future__ import annotations

import math
import numpy as np

from combat_balance.simulator import (
    ATTACK_ACTIONS,
    Action,
    FighterState,
    MOVE_SPECS,
    NUM_ACTIONS,
    OpponentControlParams,
)


class PlayerBot:
    """Base interface for simulated player archetypes (zero human testing)."""

    name: str = "base"

    def on_match_start(self) -> None:
        pass

    def on_match_end(self, won: bool, hp_diff: float) -> None:
        pass

    def select_action(
        self,
        me: FighterState,
        opp: FighterState,
        dist: float,
        rng: np.random.Generator,
    ) -> Action:
        raise NotImplementedError


class NoviceBot(PlayerBot):
    """Low-skill player: slow spacing, rare blocks, high random noise."""

    name = "novice"

    def __init__(self, skill_level: float = 0.22) -> None:
        self.skill = skill_level

    def select_action(self, me: FighterState, opp: FighterState, dist: float, rng: np.random.Generator) -> Action:
        if rng.random() > self.skill + 0.35:
            return Action(int(rng.integers(0, NUM_ACTIONS)))
        if dist > 1.8:
            return Action.ADVANCE if rng.random() < 0.72 else Action.IDLE
        if opp.current_action in ATTACK_ACTIONS and rng.random() < 0.18:
            return Action.BLOCK
        return Action.LIGHT_PUNCH if rng.random() < 0.65 else Action.HEAVY_STRIKE


class BalancedTacticalBot(PlayerBot):
    """Competent all-around martial artist reading range, stamina, and enemy recovery."""

    name = "balanced"

    def __init__(self, skill_level: float = 0.72) -> None:
        self.skill = skill_level

    def select_action(self, me: FighterState, opp: FighterState, dist: float, rng: np.random.Generator) -> Action:
        if rng.random() > self.skill + 0.22:
            return Action.IDLE if me.stamina < 25.0 else Action.ADVANCE

        if me.stamina < 18.0:
            return Action.RETREAT if dist < 1.8 else Action.IDLE

        # Punish opponent recovery or stun
        if opp.stun_timer > 0 and dist <= 1.68:
            return Action.HEAVY_STRIKE if me.stamina >= 22.0 else Action.LIGHT_PUNCH

        # React to incoming enemy attack
        if opp.current_action in ATTACK_ACTIONS and dist <= 2.0:
            if opp.current_action == Action.HEAVY_STRIKE and dist <= 1.4:
                return Action.LIGHT_PUNCH  # interrupt slow heavy startup
            if rng.random() < 0.55 * self.skill:
                return Action.BLOCK

        if dist > 2.05:
            return Action.JUMP_STRIKE if (dist < 2.55 and rng.random() < 0.25) else Action.ADVANCE
        if dist > 1.42:
            r = rng.random()
            if r < 0.38:
                return Action.JUMP_STRIKE
            if r < 0.72:
                return Action.HEAVY_STRIKE
            return Action.ADVANCE

        # Close quarters mixup
        if opp.blocking:
            return Action.HEAVY_STRIKE
        r = rng.random()
        if r < 0.48:
            return Action.LIGHT_PUNCH
        if r < 0.78:
            return Action.HEAVY_STRIKE
        return Action.BLOCK


class AggressiveRushBot(PlayerBot):
    """Relentless offense archetype favoring fast gap-closing and high-tempo strikes."""

    name = "aggressive"

    def __init__(self, skill_level: float = 0.78) -> None:
        self.skill = skill_level

    def select_action(self, me: FighterState, opp: FighterState, dist: float, rng: np.random.Generator) -> Action:
        if me.stamina < 14.0:
            return Action.IDLE
        if dist > 1.95:
            return Action.JUMP_STRIKE if rng.random() < 0.45 else Action.ADVANCE
        if dist > 1.38:
            return Action.JUMP_STRIKE if rng.random() < 0.40 else Action.HEAVY_STRIKE
        if opp.blocking and rng.random() < self.skill:
            return Action.HEAVY_STRIKE
        return Action.LIGHT_PUNCH if rng.random() < 0.62 else Action.HEAVY_STRIKE


class DefensiveCounterBot(PlayerBot):
    """High-skill counter-puncher blocking incoming pressure and punishing openings."""

    name = "defensive"

    def __init__(self, skill_level: float = 0.88) -> None:
        self.skill = skill_level

    def select_action(self, me: FighterState, opp: FighterState, dist: float, rng: np.random.Generator) -> Action:
        if me.stamina < 16.0:
            return Action.RETREAT if dist < 1.8 else Action.IDLE
        # Immediate lethal counter when opponent is stunned or recovering
        if opp.stun_timer > 0 and dist <= 1.72:
            return Action.HEAVY_STRIKE if me.stamina >= 20.0 else Action.LIGHT_PUNCH
        if opp.current_action in ATTACK_ACTIONS and dist <= 2.0:
            if opp.current_action == Action.HEAVY_STRIKE and dist <= 1.38 and rng.random() < self.skill:
                return Action.LIGHT_PUNCH
            if rng.random() < 0.62 * self.skill:
                return Action.BLOCK
        if dist > 1.95:
            return Action.JUMP_STRIKE if (dist < 2.35 and rng.random() < 0.30) else Action.ADVANCE
        if dist > 1.38:
            r = rng.random()
            if r < 0.42:
                return Action.HEAVY_STRIKE
            if r < 0.72:
                return Action.JUMP_STRIKE
            return Action.ADVANCE
        if opp.blocking:
            return Action.HEAVY_STRIKE
        r = rng.random()
        if r < 0.46:
            return Action.LIGHT_PUNCH
        if r < 0.78:
            return Action.HEAVY_STRIKE
        return Action.BLOCK


class ExploitUCBBot(PlayerBot):
    """Adversarial UCB1 multi-armed bandit bot that discovers & spams the highest-value attack.

    When the opponent's anti-exploit adaptation suppresses the spammed move (blocking or
    countering it), the bandit's online payoff drops and forces exploration into mixed attacks,
    modeling realistic meta-collapse vs. counter-adaptation dynamics.
    """

    name = "exploit_ucb"

    def __init__(self, preferred_exploit: Action | None = None, exploration_c: float = 0.85) -> None:
        self.preferred_exploit = preferred_exploit
        self.c = exploration_c
        self.arms = list(ATTACK_ACTIONS)
        self.counts = np.ones(len(self.arms), dtype=np.float64)
        self.values = np.full(len(self.arms), 0.55, dtype=np.float64)
        self.current_arm_idx = 0
        self.total_matches = len(self.arms)
        self._last_opp_blocked = 0
        self._spam_bias = 0.90

    def reset_bandit(self, preferred_exploit: Action | None = None) -> None:
        self.preferred_exploit = preferred_exploit
        self.counts[:] = 1.0
        self.values[:] = 0.55
        self.total_matches = len(self.arms)
        self._spam_bias = 0.90

    def on_match_start(self) -> None:
        self._last_opp_blocked = 0
        if self.preferred_exploit is not None:
            pref_idx = self.arms.index(self.preferred_exploit)
            # Only abandon preferred exploit if its recent value collapses due to enemy anti-exploit
            if self.values[pref_idx] >= 0.42 or self.counts[pref_idx] < 3.0:
                self.current_arm_idx = pref_idx
                return
        ucb = self.values + self.c * np.sqrt(np.log(self.total_matches + 1.0) / self.counts)
        self.current_arm_idx = int(np.argmax(ucb))

    def on_match_end(self, won: bool, hp_diff: float) -> None:
        reward = 0.65 * (1.0 if won else 0.0) + 0.35 * (0.5 + 0.5 * hp_diff)
        idx = self.current_arm_idx
        self.counts[idx] += 1.0
        self.total_matches += 1
        # Exponential recency-weighted update for non-stationary opponent adaptation
        alpha = max(0.28, 1.0 / self.counts[idx])
        self.values[idx] += alpha * (reward - self.values[idx])

    def select_action(self, me: FighterState, opp: FighterState, dist: float, rng: np.random.Generator) -> Action:
        # Detect within-match counter-adaptation (opponent repeatedly blocking/stuffing our exploit)
        blocked_delta = opp.blocked_hits - self._last_opp_blocked
        if blocked_delta > 0:
            self._last_opp_blocked = opp.blocked_hits
            self._spam_bias = max(0.36, self._spam_bias - 0.14 * blocked_delta)
        else:
            self._spam_bias = min(0.92, self._spam_bias + 0.012)

        target_atk = self.arms[self.current_arm_idx]
        spec = MOVE_SPECS[target_atk]
        if me.stamina < spec.stamina_cost:
            return Action.IDLE
        if dist > spec.hit_range:
            return Action.ADVANCE

        if rng.random() < self._spam_bias:
            return target_atk
        # Forced tactical diversification when countered
        alt_arms = [a for a in self.arms if a != target_atk]
        return alt_arms[int(rng.integers(0, len(alt_arms)))]


class ControllableOpponentAI:
    """Adaptive game opponent whose tactical behavior is actuated by u_k in [-1, 1]^4."""

    def on_match_start(self, params: OpponentControlParams) -> None:
        self._params = params

    def select_action(
        self,
        me: FighterState,
        player: FighterState,
        dist: float,
        params: OpponentControlParams,
        recent_player_attacks: np.ndarray,
        rng: np.random.Generator,
    ) -> Action:
        skill = params.reaction_skill
        def_p = params.defense_prob
        anti = params.anti_exploit_strength

        # Sub-optimal hesitation when reaction skill is low
        if rng.random() > skill:
            if dist > 2.1:
                return Action.ADVANCE if rng.random() < 0.65 else Action.IDLE
            return Action.IDLE if rng.random() < 0.50 else Action.RETREAT

        if me.stamina < 16.0:
            return Action.RETREAT if dist < 1.7 else Action.IDLE

        # Anti-exploit adaptation: detect if player is spamming one dominant attack
        atk_counts = np.array([recent_player_attacks[int(a)] for a in ATTACK_ACTIONS], dtype=np.float64)
        total_atks = float(atk_counts.sum())
        if total_atks >= 4.0 and anti > 0.05:
            dom_idx = int(np.argmax(atk_counts))
            dom_ratio = float(atk_counts[dom_idx] / total_atks)
            if dom_ratio > 0.55 and rng.random() < anti * min(1.0, (dom_ratio - 0.45) * 2.2):
                dom_action = ATTACK_ACTIONS[dom_idx]
                # Hard-counter the spammed exploit move!
                if dom_action == Action.LIGHT_PUNCH and dist <= 1.6:
                    return Action.BLOCK if player.current_action == Action.LIGHT_PUNCH else Action.JUMP_STRIKE
                if dom_action == Action.HEAVY_STRIKE and dist <= 1.5:
                    return Action.LIGHT_PUNCH  # stuff slow heavy startup
                if dom_action == Action.JUMP_STRIKE and dist <= 1.9:
                    return Action.HEAVY_STRIKE if dist <= 1.65 else Action.RETREAT

        # Punish stunned player
        if player.stun_timer > 0 and dist <= 1.68:
            return Action.HEAVY_STRIKE if me.stamina >= 20.0 else Action.LIGHT_PUNCH

        # Defensive reaction to incoming player attacks
        if player.current_action in ATTACK_ACTIONS and dist <= 2.05:
            if player.current_action == Action.HEAVY_STRIKE and dist <= 1.38 and rng.random() < skill:
                return Action.LIGHT_PUNCH
            if rng.random() < def_p:
                return Action.BLOCK

        # Offensive spacing & mixups
        if dist > 2.0:
            return Action.JUMP_STRIKE if (dist < 2.5 and rng.random() < 0.30 * max(0.3, 0.5 + 0.5 * params.u_offense)) else Action.ADVANCE
        if dist > 1.40:
            r = rng.random()
            if r < 0.36:
                return Action.JUMP_STRIKE
            if r < 0.72:
                return Action.HEAVY_STRIKE
            return Action.ADVANCE

        if player.blocking:
            return Action.HEAVY_STRIKE
        r = rng.random()
        if r < 0.48:
            return Action.LIGHT_PUNCH
        if r < 0.78:
            return Action.HEAVY_STRIKE
        return Action.BLOCK
