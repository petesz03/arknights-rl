from __future__ import annotations

import math
from collections.abc import Sequence

from arknights_rl.board import Direction, Point, Route, tile_of
from arknights_rl.specs import DamageType, EnemySpec, OperatorSpec, Pos, SkillSpec, Stats

EPSILON = 1e-9
MIN_DAMAGE_RATIO = 0.05
MIN_ASPD, MAX_ASPD = 10.0, 600.0
BLOCK_HALF_EXTENT = 0.5


def mitigate(raw: float, damage_type: DamageType, def_: float, res: float) -> float:
    if raw <= 0:
        return 0.0
    floor = raw * MIN_DAMAGE_RATIO
    if damage_type is DamageType.PHYSICAL:
        return max(raw - def_, floor)
    if damage_type is DamageType.ARTS:
        return max(raw * (1.0 - min(max(res, 0.0), 100.0) / 100.0), floor)
    if damage_type is DamageType.TRUE:
        return raw
    raise ValueError("healing is not damage; use Unit.heal")


class Skill:
    def __init__(self, spec: SkillSpec) -> None:
        self.spec = spec
        self.sp = float(spec.initial_sp)
        self.remaining = 0.0

    @property
    def active(self) -> bool:
        return self.remaining > 0

    @property
    def ready(self) -> bool:
        return not self.active and self.sp + EPSILON >= self.spec.sp_cost

    def charge(self, mode: str, amount: float = 1.0) -> None:
        if not self.active and mode == self.spec.charge:
            self.sp = min(self.sp + amount, float(self.spec.sp_cost))

    def tick(self, owner: Unit, dt: float) -> None:
        if self.active:
            self.remaining -= dt
            if self.remaining <= EPSILON:
                self.end(owner)
        else:
            self.charge("time", dt)

    def activate(self, owner: Unit) -> None:
        if not self.ready:
            raise RuntimeError(f"skill {self.spec.id} is not ready")
        self.sp = 0.0
        self.remaining = self.spec.duration
        owner.buffs[self._buff_key] = dict(self.spec.buffs)

    def end(self, owner: Unit) -> None:
        self.remaining = 0.0
        owner.buffs.pop(self._buff_key, None)

    @property
    def _buff_key(self) -> str:
        return f"skill:{self.spec.id}"


class Unit:
    def __init__(self, uid: int, base: Stats, damage_type: DamageType) -> None:
        self.uid = uid
        self.base = base
        self.damage_type = damage_type
        self.buffs: dict[str, dict[str, float]] = {}  # source -> {stat: bonus fraction}
        self.hp = base.max_hp
        self.attack_cooldown = 0.0
        self.last_attacker: int | None = None

    def stat(self, name: str) -> float:
        bonus = sum(b.get(name, 0.0) for b in self.buffs.values())
        return max(float(getattr(self.base, name)) * (1.0 + bonus), 0.0)

    @property
    def max_hp(self) -> float:
        return self.stat("max_hp")

    @property
    def alive(self) -> bool:
        return self.hp > EPSILON

    @property
    def hp_fraction(self) -> float:
        return self.hp / self.max_hp

    def attack_interval(self) -> float:
        aspd = min(max(self.stat("aspd"), MIN_ASPD), MAX_ASPD)
        return self.stat("attack_interval") * 100.0 / aspd

    def take_damage(
        self, raw: float, damage_type: DamageType, source_uid: int | None = None
    ) -> float:
        lost = min(self.hp, mitigate(raw, damage_type, self.stat("def_"), self.stat("res")))
        self.hp -= lost
        if source_uid is not None:
            self.last_attacker = source_uid
        self.on_hit(lost)
        return lost

    def heal(self, amount: float) -> float:
        restored = max(min(amount, self.max_hp - self.hp), 0.0)
        self.hp += restored
        return restored

    def on_hit(self, lost: float) -> None:
        pass

    def on_attack(self) -> None:
        pass

    def __repr__(self) -> str:
        return f"{type(self).__name__}(uid={self.uid}, hp={self.hp:.0f}/{self.max_hp:.0f})"


class Operator(Unit):
    def __init__(
        self, uid: int, spec: OperatorSpec, card_index: int, pos: Pos, facing: Direction
    ) -> None:
        super().__init__(uid, spec.stats, spec.damage_type)
        self.spec = spec
        self.card_index = card_index
        self.pos = pos
        self.facing = facing
        self.skill = Skill(spec.skill) if spec.skill else None
        self.range_tiles = frozenset(
            (pos[0] + dr, pos[1] + dc) for dr, dc in map(facing.rotate, spec.attack_range)
        )
        self.blocking: dict[int, int] = {}  # enemy uid -> block slots

    @property
    def position(self) -> Point:
        return (float(self.pos[0]), float(self.pos[1]))

    def can_block(self, enemy: Enemy) -> bool:
        used = sum(self.blocking.values())
        return used + enemy.spec.block_cost <= int(self.stat("block"))

    def overlaps(self, enemy: Enemy) -> bool:
        er, ec = enemy.position
        or_, oc = self.position
        # Strict inequality so enemies centered on an adjacent parallel lane do not get blocked.
        limit = 2.0 * BLOCK_HALF_EXTENT - EPSILON
        return abs(er - or_) < limit and abs(ec - oc) < limit

    def block(self, enemy: Enemy) -> None:
        if not self.can_block(enemy):
            raise ValueError(f"operator {self.uid} has no room to block enemy {enemy.uid}")
        self.blocking[enemy.uid] = enemy.spec.block_cost
        enemy.blocked_by = self.uid

    def pick_targets(self, enemies: Sequence[Enemy], allies: Sequence[Operator]) -> list[Unit]:
        n = self.spec.target_count
        if self.spec.heals:
            injured = [
                a
                for a in allies
                if a.alive and a.pos in self.range_tiles and a.hp < a.max_hp - EPSILON
            ]
            injured.sort(key=lambda a: (a.hp_fraction, a.uid))
            return list(injured[:n])
        in_range = [
            e
            for e in enemies
            if e.alive
            and (e.blocked_by == self.uid or e.tile in self.range_tiles)
            and (self.spec.hits_flying or not e.spec.flying)
        ]
        in_range.sort(key=lambda e: (e.blocked_by != self.uid, e.remaining, e.uid))
        return list(in_range[:n])

    def on_attack(self) -> None:
        if self.skill:
            self.skill.charge("attack")

    def on_hit(self, lost: float) -> None:
        if self.skill and lost > 0:
            self.skill.charge("hit")


class Enemy(Unit):
    def __init__(self, uid: int, spec: EnemySpec, route: Route) -> None:
        if spec.flying != route.flying:
            raise ValueError(f"enemy {spec.id} cannot use route {route.id}")
        super().__init__(uid, spec.stats, spec.damage_type)
        self.spec = spec
        self.route = route
        self.distance = 0.0
        self.blocked_by: int | None = None

    @property
    def position(self) -> Point:
        return self.route.point_at(self.distance)

    @property
    def tile(self) -> Pos:
        return tile_of(self.position)

    @property
    def remaining(self) -> float:
        return max(self.route.length - self.distance, 0.0)

    @property
    def reached_goal(self) -> bool:
        return self.remaining <= EPSILON

    def move(self, dt: float) -> None:
        if self.blocked_by is None:
            self.distance = min(self.distance + self.stat("move_speed") * dt, self.route.length)

    def pick_targets(self, operators: Sequence[Operator]) -> list[Unit]:
        alive = [o for o in operators if o.alive]
        if self.blocked_by is not None:
            return [o for o in alive if o.uid == self.blocked_by]
        if self.spec.attack_radius <= 0:
            return []
        here = self.position
        in_reach = [o for o in alive if math.dist(here, o.position) <= self.spec.attack_radius]
        in_reach.sort(key=lambda o: (math.dist(here, o.position), o.uid))
        return list(in_reach[:1])
