"""Independent 60 Hz 2D Higher-Fidelity Fighting-Game Cross-Validation Plant.

Distinct from the 30 Hz 1D 7-action abstract plant in simulator.py:
- 60 Hz simulation (dt = 1/60 s, up to 1,200 ticks = 20 s per match)
- True 2D spatial kinematics (x, y, vx, vy) with gravity, jump arcs, corner pushback
- 11 fighting-game actions: IDLE, WALK_FWD, WALK_BACK, STAND_BLOCK, CROUCH_BLOCK,
  JAB_HIGH, LOW_KICK, OVERHEAD_JUMP, FIREBALL (moving 2D projectile), COMMAND_THROW
  (unblockable close grab), EX_SUPER_COMBO (meter-consuming invulnerable burst)
- High / Mid / Low / Throw hit-guard rock-paper-scissors & 2-hit hit-confirm combos
- Completely independent 2D bots & 2D controllable opponent AI for Zero-Shot transfer testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
import numpy as np

from combat_balance.scenarios import WindowTelemetry


class Action2D(IntEnum):
    IDLE = 0
    WALK_FWD = 1
    WALK_BACK = 2
    STAND_BLOCK = 3
    CROUCH_BLOCK = 4
    JAB_HIGH = 5
    LOW_KICK = 6
    OVERHEAD_JUMP = 7
    FIREBALL = 8
    COMMAND_THROW = 9
    EX_SUPER_COMBO = 10


ATTACK_2D = (
    Action2D.JAB_HIGH,
    Action2D.LOW_KICK,
    Action2D.OVERHEAD_JUMP,
    Action2D.FIREBALL,
    Action2D.COMMAND_THROW,
    Action2D.EX_SUPER_COMBO,
)


@dataclass(frozen=True)
class Fighter2DProfile:
    name: str
    role: str
    max_hp: float
    walk_speed: float     # m/tick at 60 Hz
    damage_mult: float
    meter_gain: float
    startup_shift: int    # frames at 60 Hz (-1 fast, 0 std, +2 heavy)


PROFILES_2D: dict[str, Fighter2DProfile] = {
    "2D_Zoner": Fighter2DProfile("2D_Zoner", "Zoner", 100.0, 0.060, 1.00, 1.05, 0),
    "2D_Mixup": Fighter2DProfile("2D_Mixup", "MixupRush", 92.0, 0.074, 0.94, 1.25, -1),
    "2D_Grappler": Fighter2DProfile("2D_Grappler", "Grappler", 118.0, 0.048, 1.26, 0.95, +2),
}


@dataclass
class Projectile:
    owner: int
    x: float
    y: float
    vx: float
    damage: float
    active: bool = True


@dataclass
class Fighter2DState:
    x: float
    y: float
    vx: float
    vy: float
    hp: float
    max_hp: float
    meter: float
    action: Action2D
    phase_timer: int
    hitstun: int
    blockstun: int
    combo_window: int
    did_hit_this_move: bool
    invuln_ticks: int
    action_counts: np.ndarray


# Move specs at 60 Hz: (startup, active, recovery, damage, range_m, height, meter_cost, meter_gain)
# height: "high", "low", "overhead", "proj", "throw", "super"
MOVE_SPECS_2D: dict[Action2D, tuple[int, int, int, float, float, str, float, float]] = {
    Action2D.JAB_HIGH:       (5,  4,  9,  7.0, 1.35, "high",     0.0,  7.0),
    Action2D.LOW_KICK:       (7,  4, 12,  9.5, 1.50, "low",      0.0,  9.0),
    Action2D.OVERHEAD_JUMP:  (14, 6, 14, 13.0, 1.75, "overhead", 0.0, 11.0),
    Action2D.FIREBALL:       (15, 2, 20, 10.5, 9.00, "proj",     0.0, 10.0),
    Action2D.COMMAND_THROW:  (6,  3, 18, 18.0, 1.18, "throw",    0.0, 12.0),
    Action2D.EX_SUPER_COMBO: (8,  6, 22, 24.0, 1.85, "super",   50.0,  0.0),
}


@dataclass
class Match2DResult:
    player_won: bool
    draw: bool
    tension: float
    entropy: float
    exploit_dominance: float
    game_refinement: float
    guard_break_rate: float
    duration_ticks: int


class Base2DBot:
    name = "base2d"

    def __init__(self, skill: float = 0.70) -> None:
        self.skill = skill

    def decide(
        self,
        me: Fighter2DState,
        opp: Fighter2DState,
        incoming_proj: bool,
        proj_dist: float,
        rng: np.random.Generator,
        params: np.ndarray | None = None,
        opp_hist: np.ndarray | None = None,
    ) -> Action2D:
        raise NotImplementedError


class Tactical2DBot(Base2DBot):
    """Player bot supporting Zoner, Mixup, Grappler, and Novice 2D styles."""

    def __init__(self, style: str = "zoner", skill: float = 0.70) -> None:
        super().__init__(skill)
        self.style = style
        self.name = f"2D_{style}"

    def decide(self, me, opp, incoming_proj, proj_dist, rng, params=None, opp_hist=None) -> Action2D:
        dist = abs(opp.x - me.x)
        if rng.random() > (0.30 + 0.68 * self.skill):
            return Action2D(int(rng.integers(0, len(Action2D))))

        # Hit-confirm EX Super combo cancel
        if me.combo_window > 0 and me.meter >= 50.0 and dist <= 1.85 and rng.random() < 0.75 * self.skill:
            return Action2D.EX_SUPER_COMBO

        # React to incoming fireball
        if incoming_proj and proj_dist < 2.1:
            if rng.random() < 0.55 * self.skill:
                return Action2D.OVERHEAD_JUMP if proj_dist < 1.6 and rng.random() < 0.5 else Action2D.CROUCH_BLOCK

        # Defend against opponent active attack
        if opp.action in MOVE_SPECS_2D and opp.phase_timer > 0 and dist <= 1.95:
            h = MOVE_SPECS_2D[opp.action][5]
            if rng.random() < 0.62 * self.skill:
                if h == "low":
                    return Action2D.CROUCH_BLOCK
                if h == "overhead":
                    return Action2D.STAND_BLOCK
                if h == "throw":
                    return Action2D.OVERHEAD_JUMP if rng.random() < 0.5 else Action2D.JAB_HIGH
                return Action2D.STAND_BLOCK

        if self.style == "novice":
            if dist > 2.2:
                return Action2D.WALK_FWD if rng.random() < 0.65 else Action2D.FIREBALL
            return rng.choice([Action2D.JAB_HIGH, Action2D.LOW_KICK, Action2D.STAND_BLOCK, Action2D.IDLE])

        if self.style == "zoner":
            if dist > 2.5:
                return Action2D.FIREBALL if rng.random() < 0.62 else Action2D.WALK_BACK
            if dist > 1.55:
                return Action2D.FIREBALL if rng.random() < 0.35 else Action2D.LOW_KICK
            return rng.choice([Action2D.JAB_HIGH, Action2D.LOW_KICK, Action2D.WALK_BACK], p=[0.45, 0.35, 0.20])

        if self.style == "mixup":
            if dist > 1.85:
                return Action2D.WALK_FWD if rng.random() < 0.72 else Action2D.OVERHEAD_JUMP
            if me.meter >= 50.0 and dist <= 1.80 and rng.random() < 0.35:
                return Action2D.EX_SUPER_COMBO
            return rng.choice([Action2D.LOW_KICK, Action2D.OVERHEAD_JUMP, Action2D.JAB_HIGH], p=[0.40, 0.32, 0.28])

        # grappler
        if dist > 1.30:
            return Action2D.WALK_FWD if rng.random() < 0.78 else Action2D.OVERHEAD_JUMP
        return rng.choice([Action2D.COMMAND_THROW, Action2D.LOW_KICK, Action2D.JAB_HIGH], p=[0.52, 0.28, 0.20])


class Spammer2DBot(Base2DBot):
    """Independent 2D exploit spammer (Fireball zoning spam or Command-Throw loop)."""

    def __init__(self, spam_move: Action2D, skill: float = 0.80) -> None:
        super().__init__(skill)
        self.spam_move = spam_move
        self.name = f"2D_Spam_{spam_move.name}"
        self.bias = 0.82

    def decide(self, me, opp, incoming_proj, proj_dist, rng, params=None, opp_hist=None) -> Action2D:
        dist = abs(opp.x - me.x)
        if self.spam_move == Action2D.FIREBALL:
            if dist < 1.8 and rng.random() < 0.35:
                return Action2D.WALK_BACK
            if rng.random() < self.bias:
                return Action2D.FIREBALL
            return rng.choice([Action2D.LOW_KICK, Action2D.JAB_HIGH, Action2D.OVERHEAD_JUMP])
        # Command throw spam
        if dist > 1.22:
            return Action2D.WALK_FWD if rng.random() < 0.82 else Action2D.OVERHEAD_JUMP
        if rng.random() < self.bias:
            return Action2D.COMMAND_THROW
        return rng.choice([Action2D.LOW_KICK, Action2D.JAB_HIGH])


class Controllable2DOpponentAI(Base2DBot):
    """2D Opponent AI driven by the exact same 4D normalized control vector u in [-1, 1]^4."""

    name = "2D_ControllableAI"

    def decide(self, me, opp, incoming_proj, proj_dist, rng, params=None, opp_hist=None) -> Action2D:
        u = np.zeros(4) if params is None else params
        skill = float(np.clip(0.57 + 0.39 * u[0], 0.08, 0.98))
        p_def = float(np.clip(0.50 + 0.38 * u[2], 0.08, 0.95))
        anti = float(np.clip(0.50 * (u[3] + 1.0), 0.0, 1.0))
        dist = abs(opp.x - me.x)

        # Anti-repetition 2D tactical counter
        if opp_hist is not None and anti > 0.05:
            atk_counts = np.array([opp_hist[int(a)] for a in ATTACK_2D], dtype=np.float64)
            tot = float(atk_counts.sum())
            if tot >= 4.0:
                dom_idx = int(np.argmax(atk_counts))
                dom_share = float(atk_counts[dom_idx] / tot)
                if dom_share > 0.50 and rng.random() < anti * min(1.0, 2.0 * (dom_share - 0.42)):
                    dom_move = ATTACK_2D[dom_idx]
                    if dom_move == Action2D.FIREBALL:
                        return Action2D.OVERHEAD_JUMP if dist <= 3.2 else Action2D.WALK_FWD
                    if dom_move == Action2D.COMMAND_THROW:
                        return Action2D.OVERHEAD_JUMP if dist <= 1.6 else Action2D.JAB_HIGH
                    if dom_move == Action2D.LOW_KICK:
                        return Action2D.CROUCH_BLOCK if dist <= 1.7 else Action2D.WALK_FWD
                    if dom_move == Action2D.OVERHEAD_JUMP:
                        return Action2D.STAND_BLOCK if dist <= 1.9 else Action2D.JAB_HIGH
                    return Action2D.STAND_BLOCK

        if rng.random() > (0.22 + 0.75 * skill):
            return Action2D(int(rng.integers(0, len(Action2D))))

        if me.combo_window > 0 and me.meter >= 50.0 and dist <= 1.85 and rng.random() < 0.80 * skill:
            return Action2D.EX_SUPER_COMBO

        if incoming_proj and proj_dist < 2.2 and rng.random() < p_def:
            return Action2D.OVERHEAD_JUMP if proj_dist < 1.7 and rng.random() < 0.55 * skill else Action2D.CROUCH_BLOCK

        if opp.action in MOVE_SPECS_2D and opp.phase_timer > 0 and dist <= 1.95 and rng.random() < p_def:
            h = MOVE_SPECS_2D[opp.action][5]
            if h == "low": return Action2D.CROUCH_BLOCK
            if h == "overhead": return Action2D.STAND_BLOCK
            if h == "throw": return Action2D.OVERHEAD_JUMP if rng.random() < 0.55 else Action2D.JAB_HIGH
            return Action2D.STAND_BLOCK

        if dist > 2.4:
            if rng.random() < 0.30 * skill:
                return Action2D.FIREBALL
            return Action2D.WALK_FWD
        if dist > 1.55:
            return rng.choice([Action2D.WALK_FWD, Action2D.OVERHEAD_JUMP, Action2D.LOW_KICK, Action2D.FIREBALL], p=[0.40, 0.25, 0.20, 0.15])
        if me.meter >= 50.0 and rng.random() < 0.30 * skill:
            return Action2D.EX_SUPER_COMBO
        return rng.choice([Action2D.JAB_HIGH, Action2D.LOW_KICK, Action2D.COMMAND_THROW, Action2D.STAND_BLOCK], p=[0.32, 0.30, 0.20, 0.18])


class Combat2DSimulator:
    """60 Hz 2D physics fighting simulator."""

    ARENA_W = 10.0
    GRAVITY = -0.014
    JUMP_VY = 0.26
    MAX_TICKS = 1200

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.opp_ai = Controllable2DOpponentAI()

    def run_match(
        self,
        player_bot: Base2DBot,
        p_prof: Fighter2DProfile,
        o_prof: Fighter2DProfile,
        u: np.ndarray,
    ) -> Match2DResult:
        opp_dmg_scale = float(np.clip(1.05 + 0.40 * u[1], 0.65, 1.45))
        p = Fighter2DState(3.2, 0.0, 0.0, 0.0, p_prof.max_hp, p_prof.max_hp, 20.0, Action2D.IDLE, 0, 0, 0, 0, False, 0, np.zeros(len(Action2D)))
        o = Fighter2DState(6.8, 0.0, 0.0, 0.0, o_prof.max_hp, o_prof.max_hp, 20.0, Action2D.IDLE, 0, 0, 0, 0, False, 0, np.zeros(len(Action2D)))
        projs: list[Projectile] = []
        n_hits, n_blks, n_gbs = 0, 0, 0

        tick = 0
        for tick in range(1, self.MAX_TICKS + 1):
            # Incoming projectile perception
            p_inc = [pr for pr in projs if pr.active and pr.owner == 1]
            o_inc = [pr for pr in projs if pr.active and pr.owner == 0]
            p_pdist = min((abs(pr.x - p.x) for pr in p_inc), default=99.0)
            o_pdist = min((abs(pr.x - o.x) for pr in o_inc), default=99.0)

            # Decide actions every 4 ticks when free (15 Hz human decision cadence on 60 Hz physics)
            for idx, (me, op, bot, prof, inc, pd, par, hist) in enumerate((
                (p, o, player_bot, p_prof, bool(p_inc), p_pdist, None, None),
                (o, p, self.opp_ai, o_prof, bool(o_inc), o_pdist, u, p.action_counts),
            )):
                if me.hitstun > 0:
                    me.hitstun -= 1
                    continue
                if me.blockstun > 0:
                    me.blockstun -= 1
                    continue
                if me.invuln_ticks > 0:
                    me.invuln_ticks -= 1
                if me.combo_window > 0:
                    me.combo_window -= 1

                if me.phase_timer > 0:
                    me.phase_timer -= 1
                    if me.phase_timer == 0:
                        me.action = Action2D.IDLE
                elif tick % 4 == 1:
                    act = bot.decide(me, op, inc, pd, self.rng, par, hist)
                    if act == Action2D.EX_SUPER_COMBO and me.meter < 50.0:
                        act = Action2D.JAB_HIGH
                    me.action = act
                    me.action_counts[int(act)] += 1.0
                    me.did_hit_this_move = False
                    if act in MOVE_SPECS_2D:
                        st, ac, rec, dmg, rng_m, h, mcost, mgain = MOVE_SPECS_2D[act]
                        st_adj = max(3, st + prof.startup_shift)
                        me.phase_timer = st_adj + ac + rec
                        me.meter = max(0.0, me.meter - mcost)
                        if act == Action2D.OVERHEAD_JUMP and me.y <= 0.01:
                            me.vy = self.JUMP_VY
                            me.vx = (0.065 if op.x > me.x else -0.065)
                        elif act == Action2D.EX_SUPER_COMBO:
                            me.invuln_ticks = 6
                    elif act == Action2D.WALK_FWD:
                        me.vx = prof.walk_speed if op.x >= me.x else -prof.walk_speed
                    elif act == Action2D.WALK_BACK:
                        me.vx = -prof.walk_speed if op.x >= me.x else prof.walk_speed
                    else:
                        me.vx = 0.0

            # Integrate 2D kinematics + corner pushback
            for f in (p, o):
                f.x = float(np.clip(f.x + f.vx, 0.2, self.ARENA_W - 0.2))
                if f.y > 0.0 or f.vy > 0.0:
                    f.y += f.vy
                    f.vy += self.GRAVITY
                    if f.y <= 0.0:
                        f.y = 0.0
                        f.vy = 0.0
                        f.vx = 0.0
                elif f.action not in (Action2D.WALK_FWD, Action2D.WALK_BACK):
                    f.vx = 0.0
            # Minimum body separation
            if abs(p.x - o.x) < 0.72 and p.y < 0.4 and o.y < 0.4:
                mid = 0.5 * (p.x + o.x)
                if p.x <= o.x:
                    p.x = max(0.2, mid - 0.36); o.x = min(self.ARENA_W - 0.2, mid + 0.36)
                else:
                    o.x = max(0.2, mid - 0.36); p.x = min(self.ARENA_W - 0.2, mid + 0.36)

            # Update projectiles
            for pr in projs:
                if not pr.active:
                    continue
                pr.x += pr.vx
                if pr.x < 0.0 or pr.x > self.ARENA_W:
                    pr.active = False
                    continue
                tgt = o if pr.owner == 0 else p
                if abs(pr.x - tgt.x) < 0.55 and tgt.y < 0.65 and tgt.invuln_ticks == 0:
                    pr.active = False
                    if tgt.action in (Action2D.STAND_BLOCK, Action2D.CROUCH_BLOCK):
                        tgt.hp -= pr.damage * 0.18
                        tgt.blockstun = 10
                        tgt.meter = min(100.0, tgt.meter + 5.0)
                        n_blks += 1
                    else:
                        tgt.hp -= pr.damage
                        tgt.hitstun = 14
                        n_hits += 1

            # Resolve melee / projectile spawn active frames
            for idx, (att, dfd, a_prof, d_scale) in enumerate((
                (p, o, p_prof, 1.0),
                (o, p, o_prof, opp_dmg_scale),
            )):
                if att.action not in MOVE_SPECS_2D or att.did_hit_this_move or att.phase_timer <= 0:
                    continue
                st, ac, rec, dmg, rng_m, h, _, mgain = MOVE_SPECS_2D[att.action]
                st_adj = max(3, st + a_prof.startup_shift)
                elapsed = (st_adj + ac + rec) - att.phase_timer
                if st_adj <= elapsed < st_adj + ac:
                    if h == "proj":
                        att.did_hit_this_move = True
                        dir_x = 1.0 if dfd.x >= att.x else -1.0
                        projs.append(Projectile(idx, att.x + 0.5 * dir_x, 0.35, 0.16 * dir_x, dmg * a_prof.damage_mult * d_scale))
                        att.meter = min(100.0, att.meter + mgain * a_prof.meter_gain)
                        continue
                    dist = abs(att.x - dfd.x)
                    if dist <= rng_m and dfd.invuln_ticks == 0:
                        if h == "throw" and dfd.y > 0.35:
                            continue  # jump dodges command throw!
                        att.did_hit_this_move = True
                        raw = dmg * a_prof.damage_mult * d_scale
                        blocked = False
                        if h == "throw":
                            blocked = False  # unblockable!
                            if dfd.action in (Action2D.STAND_BLOCK, Action2D.CROUCH_BLOCK):
                                n_gbs += 1
                        elif h == "low":
                            blocked = dfd.action == Action2D.CROUCH_BLOCK
                            if dfd.action == Action2D.STAND_BLOCK:
                                n_gbs += 1  # opened up high guard!
                        elif h == "overhead":
                            blocked = dfd.action == Action2D.STAND_BLOCK
                            if dfd.action == Action2D.CROUCH_BLOCK:
                                n_gbs += 1  # opened up low guard!
                        else:
                            blocked = dfd.action in (Action2D.STAND_BLOCK, Action2D.CROUCH_BLOCK)

                        if blocked:
                            dfd.hp -= raw * 0.15
                            dfd.blockstun = 8
                            att.meter = min(100.0, att.meter + 0.4 * mgain * a_prof.meter_gain)
                            dfd.meter = min(100.0, dfd.meter + 5.0)
                            n_blks += 1
                        else:
                            dfd.hp -= raw
                            dfd.hitstun = 14
                            att.combo_window = 16
                            att.meter = min(100.0, att.meter + mgain * a_prof.meter_gain)
                            dfd.meter = min(100.0, dfd.meter + 6.0)
                            n_hits += 1

            if p.hp <= 0.0 or o.hp <= 0.0:
                break

        p_r = max(0.0, p.hp) / p.max_hp
        o_r = max(0.0, o.hp) / o.max_hp
        draw = abs(p_r - o_r) < 1e-6
        p_won = p_r > o_r
        tension = float(1.0 - abs(p_r - o_r))

        tot_act = float(p.action_counts.sum())
        if tot_act > 0:
            probs = p.action_counts / tot_act
            nz = probs[probs > 0]
            entropy = float(-np.sum(nz * np.log2(nz)) / np.log2(len(Action2D)))
        else:
            entropy = 0.0
        atk_c = np.array([p.action_counts[int(a)] for a in ATTACK_2D], dtype=np.float64)
        atk_s = float(atk_c.sum())
        exploit = float(np.max(atk_c) / atk_s) if atk_s > 0 else (1.0 / len(ATTACK_2D))
        # 200 ms decision turn at 60 Hz = 12 ticks
        D_m = max(1.0, tick / 12.0)
        B_m = max(1.0, float(n_hits + n_blks))
        gr = float(math.sqrt(B_m) / D_m)
        gb_rate = float(n_gbs / max(1, n_blks + n_gbs))
        return Match2DResult(p_won, draw, tension, entropy, exploit, gr, gb_rate, tick)


class ClosedLoop2DPlant:
    """Evaluates M matches per control step on the independent 60 Hz 2D engine."""

    def __init__(self, matches_per_step: int = 10, seed: int = 0) -> None:
        self.matches_per_step = matches_per_step
        self.sim = Combat2DSimulator(np.random.default_rng(seed))

    def step(self, k: int, bot: Base2DBot, p_prof: Fighter2DProfile, o_prof: Fighter2DProfile, u: np.ndarray) -> WindowTelemetry:
        wins = 0.0
        ts, es, xs, grs, gbs, durs = [], [], [], [], [], []
        for _ in range(self.matches_per_step):
            r = self.sim.run_match(bot, p_prof, o_prof, u)
            wins += 0.5 if r.draw else (1.0 if r.player_won else 0.0)
            ts.append(r.tension); es.append(r.entropy); xs.append(r.exploit_dominance)
            grs.append(r.game_refinement); gbs.append(r.guard_break_rate); durs.append(r.duration_ticks)
        return WindowTelemetry(
            step=k, win_rate=float(wins / self.matches_per_step), tension=float(np.mean(ts)),
            entropy=float(np.mean(es)), exploit_dominance=float(np.mean(xs)),
            game_refinement=float(np.mean(grs)), guard_break_rate=float(np.mean(gbs)),
            avg_duration=float(np.mean(durs)), player_type=bot.name, player_arch=p_prof.name,
            franchise="2D_CrossEngine_60Hz", action_shares=(0.34, 0.33, 0.33),
        )
