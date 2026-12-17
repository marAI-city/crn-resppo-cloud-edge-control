"""Deterministic frame-based fighting game combat simulator (30 Hz) grounded in
Street Fighter 6 (Ryu, Cammy, Zangief) and Tekken 8 (Jin, Hwoarang, King)
public frame-data & gamer-perceived archetype attributes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import math
import numpy as np


class Action(IntEnum):
    IDLE = 0
    ADVANCE = 1
    RETREAT = 2
    LIGHT_PUNCH = 3
    HEAVY_STRIKE = 4
    BLOCK = 5
    JUMP_STRIKE = 6


NUM_ACTIONS = len(Action)
ATTACK_ACTIONS = (Action.LIGHT_PUNCH, Action.HEAVY_STRIKE, Action.JUMP_STRIKE)


@dataclass(frozen=True)
class CharacterArchetype:
    """Real fighting-game character profile derived from frame-data & perceived attributes."""

    name: str
    franchise: str             # "Street Fighter 6" or "Tekken 8"
    role: str                  # "All-Rounder", "Rushdown", "Grappler"
    max_hp: float              # Normalized from SF6 (9000-10500) / T8 (180-200)
    move_speed: float          # Normalized spacing/dash speed (m/tick at 30 Hz)
    damage_mult: float         # Burst / punish power multiplier
    stamina_regen: float       # Pressure/stance tempo recovery per tick
    startup_offset: int        # Frame startup advantage (-1 fast, 0 std, +1 heavy)
    guard_break_mult: float    # Chip / command-throw / plus-frame guard-break pressure


ARCHETYPES: dict[str, CharacterArchetype] = {
    # --- Street Fighter 6 (Capcom) ---
    "SF6_Ryu": CharacterArchetype(
        name="SF6_Ryu",
        franchise="Street Fighter 6",
        role="All-Rounder (Shoto)",
        max_hp=100.0,           # 10,000 Vitality (Standard)
        move_speed=0.115,
        damage_mult=1.00,
        stamina_regen=0.56,
        startup_offset=0,       # 4f LP / 10f HP balanced
        guard_break_mult=1.00,
    ),
    "SF6_Cammy": CharacterArchetype(
        name="SF6_Cammy",
        franchise="Street Fighter 6",
        role="Rushdown (Speed)",
        max_hp=90.0,            # 9,000 Vitality (Fragile)
        move_speed=0.142,       # Top walk/rushdown speed
        damage_mult=0.92,
        stamina_regen=0.72,     # High-tempo frame-trap cadence
        startup_offset=-1,      # Fast 4f/5f normals & Cannon Spike
        guard_break_mult=0.92,
    ),
    "SF6_Zangief": CharacterArchetype(
        name="SF6_Zangief",
        franchise="Street Fighter 6",
        role="Grappler (Power)",
        max_hp=115.0,           # 10,500-11,000 Vitality (Tank)
        move_speed=0.088,       # Slow walk speed
        damage_mult=1.24,       # Massive SPD / burst damage
        stamina_regen=0.47,
        startup_offset=1,       # Slower 6f LP / heavy normals
        guard_break_mult=1.55,  # Command-throw threat punishes passive blocking!
    ),
    # --- Tekken 8 (Bandai Namco) ---
    "T8_Jin": CharacterArchetype(
        name="T8_Jin",
        franchise="Tekken 8",
        role="All-Rounder (Mishima)",
        max_hp=104.0,           # 180 HP standard balanced
        move_speed=0.118,
        damage_mult=1.04,       # Strong EWGF / counter punish
        stamina_regen=0.58,
        startup_offset=0,       # i10 jab / i14 EWGF
        guard_break_mult=1.12,  # +5 on block EWGF pressure
    ),
    "T8_Hwoarang": CharacterArchetype(
        name="T8_Hwoarang",
        franchise="Tekken 8",
        role="Rushdown (Stance)",
        max_hp=92.0,            # Effective defensive vulnerability during stances
        move_speed=0.134,
        damage_mult=0.89,
        stamina_regen=0.72,     # Perpetual Flamingo stance pressure loops
        startup_offset=-1,      # Rapid plus-frame chains
        guard_break_mult=1.10,  # Mixup chip pressure
    ),
    "T8_King": CharacterArchetype(
        name="T8_King",
        franchise="Tekken 8",
        role="Grappler (Wrestler)",
        max_hp=114.0,           # Heavyweight 190-200 effective durability
        move_speed=0.094,
        damage_mult=1.21,       # Chain grabs & Shining Wizard power
        stamina_regen=0.50,
        startup_offset=1,       # Deliberate heavy startups
        guard_break_mult=1.48,  # Unblockable throw threat punishes turtle defense!
    ),
}

SF6_ROSTER = ("SF6_Ryu", "SF6_Cammy", "SF6_Zangief")
T8_ROSTER = ("T8_Jin", "T8_Hwoarang", "T8_King")


@dataclass(frozen=True)
class MoveSpec:
    startup: int
    active: int
    recovery: int
    stamina_cost: float
    base_damage: float
    hit_range: float
    guard_break: float


MOVE_SPECS: dict[Action, MoveSpec] = {
    Action.LIGHT_PUNCH: MoveSpec(
        startup=4, active=3, recovery=6, stamina_cost=8.0,
        base_damage=11.0, hit_range=1.35, guard_break=0.15,
    ),
    Action.HEAVY_STRIKE: MoveSpec(
        startup=9, active=4, recovery=12, stamina_cost=17.0,
        base_damage=24.0, hit_range=1.68, guard_break=0.52,
    ),
    Action.JUMP_STRIKE: MoveSpec(
        startup=6, active=4, recovery=9, stamina_cost=14.0,
        base_damage=17.0, hit_range=1.95, guard_break=0.35,
    ),
}


@dataclass
class FighterState:
    archetype: CharacterArchetype
    x: float
    facing: int
    hp: float = 0.0
    stamina: float = 100.0
    current_action: Action = Action.IDLE
    action_timer: int = 0
    action_total: int = 0
    hit_applied: bool = False
    stun_timer: int = 0
    blocking: bool = False
    airborne: bool = False
    action_counts: np.ndarray = field(default_factory=lambda: np.zeros(NUM_ACTIONS, dtype=np.int64))
    landed_hits: int = 0
    blocked_hits: int = 0
    guard_broken_count: int = 0

    def __post_init__(self) -> None:
        if self.hp <= 0.0:
            self.hp = self.archetype.max_hp


@dataclass(frozen=True)
class OpponentControlParams:
    """Normalized closed-loop control vector u in [-1, 1]^4 mapped to AI combat params."""

    u_reaction: float = 0.0
    u_offense: float = 0.0
    u_defense: float = 0.0
    u_anti_exploit: float = 0.0

    @classmethod
    def from_vector(cls, u: np.ndarray) -> OpponentControlParams:
        u_clip = np.clip(np.asarray(u, dtype=np.float64), -1.0, 1.0)
        return cls(
            u_reaction=float(u_clip[0]),
            u_offense=float(u_clip[1]),
            u_defense=float(u_clip[2]),
            u_anti_exploit=float(u_clip[3]),
        )

    def to_vector(self) -> np.ndarray:
        return np.array(
            [self.u_reaction, self.u_offense, self.u_defense, self.u_anti_exploit],
            dtype=np.float64,
        )

    @property
    def reaction_skill(self) -> float:
        return 0.57 + 0.39 * self.u_reaction

    @property
    def damage_scale(self) -> float:
        return 1.05 + 0.40 * self.u_offense

    @property
    def defense_prob(self) -> float:
        return 0.50 + 0.38 * self.u_defense

    @property
    def anti_exploit_strength(self) -> float:
        return 0.50 * (self.u_anti_exploit + 1.0)


@dataclass(frozen=True)
class MatchResult:
    player_won: bool
    draw: bool
    player_hp_ratio: float
    opponent_hp_ratio: float
    tension: float
    duration_ticks: int
    total_exchanges: int
    game_refinement: float
    player_action_counts: np.ndarray
    player_attack_entropy: float
    player_exploit_dominance: float
    guard_break_rate: float


class CombatSimulator:
    """Fast deterministic 1v1 frame-based fighting game simulator."""

    ARENA_MIN = 0.0
    ARENA_MAX = 8.0
    MAX_TICKS = 450

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def run_match(
        self,
        player_bot,
        opponent_bot,
        player_arch: CharacterArchetype,
        opponent_arch: CharacterArchetype,
        control_params: OpponentControlParams,
    ) -> MatchResult:
        p = FighterState(archetype=player_arch, x=2.6, facing=1)
        o = FighterState(archetype=opponent_arch, x=5.4, facing=-1)

        player_bot.on_match_start()
        opponent_bot.on_match_start(control_params)

        exchanges = 0
        tick = 0
        recent_player_attacks = np.zeros(NUM_ACTIONS, dtype=np.float64)

        while tick < self.MAX_TICKS and p.hp > 0.0 and o.hp > 0.0:
            tick += 1
            dist = abs(o.x - p.x)

            if p.stun_timer == 0 and p.action_timer == 0:
                p_act = player_bot.select_action(p, o, dist, self.rng)
                self._start_action(p, p_act)
                if p_act in ATTACK_ACTIONS:
                    recent_player_attacks[int(p_act)] += 1.0

            if o.stun_timer == 0 and o.action_timer == 0:
                o_act = opponent_bot.select_action(
                    o, p, dist, control_params, recent_player_attacks, self.rng
                )
                self._start_action(o, o_act)

            hit_p, hit_o = self._step_frame(p, o, control_params)
            exchanges += int(hit_p) + int(hit_o)

            if o.x >= p.x:
                p.facing, o.facing = 1, -1
            else:
                p.facing, o.facing = -1, 1

        p_ratio = max(0.0, p.hp / p.archetype.max_hp)
        o_ratio = max(0.0, o.hp / o.archetype.max_hp)
        draw = abs(p_ratio - o_ratio) < 1e-6
        player_won = p_ratio > o_ratio

        hp_gap = abs(p_ratio - o_ratio)
        tension = float(max(0.0, 1.0 - hp_gap))

        total_acts = int(p.action_counts.sum())
        if total_acts > 0:
            probs = p.action_counts / total_acts
            nz = probs[probs > 0]
            entropy = float(-np.sum(nz * np.log2(nz)) / math.log2(NUM_ACTIONS))
        else:
            entropy = 0.0

        atk_counts = np.array([p.action_counts[int(a)] for a in ATTACK_ACTIONS], dtype=np.float64)
        atk_sum = float(atk_counts.sum())
        if atk_sum >= 3.0:
            exploit_dom = float(atk_counts.max() / atk_sum)
        else:
            exploit_dom = 1.0 / len(ATTACK_ACTIONS)

        # Iida's Game Refinement measure GR = sqrt(B) / D (decision turns at 6-tick / 0.2s resolution)
        d_turns = max(1.0, tick / 6.0)
        b_events = max(1.0, float(exchanges + p.blocked_hits + o.blocked_hits))
        gr = float(math.sqrt(b_events) / d_turns)

        gb_rate = float(o.guard_broken_count / max(1, o.blocked_hits + o.guard_broken_count))
        player_bot.on_match_end(player_won, p_ratio - o_ratio)

        return MatchResult(
            player_won=player_won,
            draw=draw,
            player_hp_ratio=p_ratio,
            opponent_hp_ratio=o_ratio,
            tension=tension,
            duration_ticks=tick,
            total_exchanges=exchanges,
            game_refinement=gr,
            player_action_counts=p.action_counts.copy(),
            player_attack_entropy=entropy,
            player_exploit_dominance=exploit_dom,
            guard_break_rate=gb_rate,
        )

    def _start_action(self, f: FighterState, act: Action) -> None:
        if act in MOVE_SPECS:
            spec = MOVE_SPECS[act]
            if f.stamina < spec.stamina_cost:
                act = Action.IDLE
            else:
                f.stamina -= spec.stamina_cost
                startup = max(2, spec.startup + f.archetype.startup_offset)
                f.current_action = act
                f.action_total = startup + spec.active + spec.recovery
                f.action_timer = f.action_total
                f.hit_applied = False
                f.blocking = False
                f.airborne = (act == Action.JUMP_STRIKE)
                f.action_counts[int(act)] += 1
                return

        if act == Action.BLOCK:
            if f.stamina < 4.0:
                act = Action.IDLE
            else:
                f.stamina -= 4.0
                f.current_action = Action.BLOCK
                f.action_total = 8
                f.action_timer = 8
                f.blocking = True
                f.airborne = False
                f.action_counts[int(act)] += 1
                return

        f.current_action = act
        f.action_total = 4
        f.action_timer = 4
        f.blocking = False
        f.airborne = False
        f.hit_applied = False
        f.action_counts[int(act)] += 1

    def _step_frame(
        self,
        p: FighterState,
        o: FighterState,
        control_params: OpponentControlParams,
    ) -> tuple[bool, bool]:
        for f in (p, o):
            if f.stun_timer > 0:
                f.stun_timer -= 1
                f.blocking = False
                f.airborne = False
                continue

            if f.current_action == Action.ADVANCE:
                f.x += f.facing * f.archetype.move_speed
            elif f.current_action == Action.RETREAT:
                f.x -= f.facing * f.archetype.move_speed * 0.85
            elif f.current_action == Action.JUMP_STRIKE and f.action_timer > 5:
                f.x += f.facing * f.archetype.move_speed * 1.45

            if f.current_action == Action.IDLE:
                f.stamina = min(100.0, f.stamina + f.archetype.stamina_regen * 1.8)
            elif f.current_action in (Action.ADVANCE, Action.RETREAT):
                f.stamina = min(100.0, f.stamina + f.archetype.stamina_regen * 0.8)
            else:
                f.stamina = min(100.0, f.stamina + f.archetype.stamina_regen * 0.2)

        p.x = float(np.clip(p.x, self.ARENA_MIN, self.ARENA_MAX))
        o.x = float(np.clip(o.x, self.ARENA_MIN, self.ARENA_MAX))
        if abs(o.x - p.x) < 0.65:
            mid = 0.5 * (p.x + o.x)
            if p.x <= o.x:
                p.x = max(self.ARENA_MIN, mid - 0.325)
                o.x = min(self.ARENA_MAX, mid + 0.325)
            else:
                o.x = max(self.ARENA_MIN, mid - 0.325)
                p.x = min(self.ARENA_MAX, mid + 0.325)

        dist = abs(o.x - p.x)
        p_landed = self._resolve_attack(attacker=p, defender=o, dist=dist, damage_scale=1.0)
        o_landed = self._resolve_attack(
            attacker=o, defender=p, dist=dist, damage_scale=control_params.damage_scale
        )

        for f in (p, o):
            if f.action_timer > 0:
                f.action_timer -= 1
                if f.action_timer == 0:
                    f.current_action = Action.IDLE
                    f.blocking = False
                    f.airborne = False

        return p_landed, o_landed

    def _resolve_attack(
        self,
        attacker: FighterState,
        defender: FighterState,
        dist: float,
        damage_scale: float,
    ) -> bool:
        if attacker.stun_timer > 0 or attacker.hit_applied:
            return False
        if attacker.current_action not in MOVE_SPECS:
            return False

        spec = MOVE_SPECS[attacker.current_action]
        startup = max(2, spec.startup + attacker.archetype.startup_offset)
        elapsed = attacker.action_total - attacker.action_timer
        if not (startup <= elapsed < startup + spec.active):
            return False
        if dist > spec.hit_range:
            return False

        if attacker.current_action == Action.LIGHT_PUNCH and defender.airborne:
            return False

        attacker.hit_applied = True
        raw_dmg = spec.base_damage * attacker.archetype.damage_mult * damage_scale

        if defender.blocking:
            defender.blocked_hits += 1
            eff_gb = min(0.95, spec.guard_break * attacker.archetype.guard_break_mult)
            chip = raw_dmg * eff_gb
            defender.hp = max(0.0, defender.hp - chip)
            if attacker.current_action == Action.LIGHT_PUNCH and attacker.archetype.guard_break_mult < 1.35:
                attacker.stun_timer = 5
            elif attacker.current_action == Action.HEAVY_STRIKE or eff_gb >= 0.72:
                # Grapplers (Zangief / King) & heavy moves punish passive turtle blocking!
                defender.stun_timer = 6 if attacker.archetype.guard_break_mult >= 1.35 else 5
                defender.blocking = False
                defender.guard_broken_count += 1
            defender.x = float(np.clip(defender.x + attacker.facing * 0.25, self.ARENA_MIN, self.ARENA_MAX))
            return True

        defender.hp = max(0.0, defender.hp - raw_dmg)
        defender.stun_timer = 4 if attacker.current_action == Action.LIGHT_PUNCH else 7
        defender.action_timer = 0
        defender.current_action = Action.IDLE
        defender.blocking = False
        defender.airborne = False
        attacker.landed_hits += 1
        defender.x = float(np.clip(defender.x + attacker.facing * 0.42, self.ARENA_MIN, self.ARENA_MAX))
        return True
