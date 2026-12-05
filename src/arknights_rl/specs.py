from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from enum import Enum
from importlib import resources
from pathlib import Path
from typing import Any

Pos = tuple[int, int]


class DamageType(Enum):
    PHYSICAL = "physical"
    ARTS = "arts"
    TRUE = "true"
    HEALING = "healing"


@dataclass(frozen=True)
class Stats:
    max_hp: float
    atk: float
    def_: float = 0.0  # JSON key "def"
    res: float = 0.0  # percent
    attack_interval: float = 1.0  # seconds at 100 ASPD
    aspd: float = 100.0
    move_speed: float = 0.0  # tiles/s
    block: int = 0

    def __post_init__(self) -> None:
        if self.max_hp <= 0 or self.attack_interval <= 0:
            raise ValueError("max_hp and attack_interval must be positive")
        if min(self.atk, self.def_, self.res, self.aspd, self.move_speed, self.block) < 0:
            raise ValueError("stats cannot be negative")


STAT_NAMES = frozenset(f.name for f in fields(Stats))
CHARGE_MODES = ("time", "attack", "hit")


@dataclass(frozen=True)
class SkillSpec:
    id: str
    sp_cost: int
    duration: float
    charge: str = "time"
    auto: bool = False
    initial_sp: int = 0
    buffs: Mapping[str, float] = field(default_factory=dict)  # stat -> bonus fraction

    def __post_init__(self) -> None:
        if self.sp_cost <= 0 or self.duration <= 0:
            raise ValueError(f"skill {self.id}: sp_cost and duration must be positive")
        if not 0 <= self.initial_sp <= self.sp_cost:
            raise ValueError(f"skill {self.id}: initial_sp must be between 0 and sp_cost")
        if self.charge not in CHARGE_MODES:
            raise ValueError(f"skill {self.id}: charge must be one of {CHARGE_MODES}")
        unknown = set(self.buffs) - STAT_NAMES
        if unknown:
            raise ValueError(f"skill {self.id}: unknown stats {sorted(unknown)}")


@dataclass(frozen=True)
class OperatorSpec:
    id: str
    stats: Stats
    cost: int
    redeploy_time: float
    # (row, col) offsets authored facing RIGHT: col is forward, row is the right-hand side
    attack_range: tuple[Pos, ...]
    ranged: bool = False
    damage_type: DamageType = DamageType.PHYSICAL
    target_count: int = 1
    hits_flying: bool | None = None  # None defaults to `ranged`
    skill: SkillSpec | None = None

    def __post_init__(self) -> None:
        if self.hits_flying is None:
            object.__setattr__(self, "hits_flying", self.ranged)
        if self.cost < 0 or self.redeploy_time < 0:
            raise ValueError(f"operator {self.id}: cost and redeploy_time cannot be negative")
        if self.target_count < 1:
            raise ValueError(f"operator {self.id}: target_count must be at least 1")

    @property
    def heals(self) -> bool:
        return self.damage_type is DamageType.HEALING


@dataclass(frozen=True)
class EnemySpec:
    id: str
    stats: Stats
    flying: bool = False
    damage_type: DamageType = DamageType.PHYSICAL
    attack_radius: float = 0.0  # 0: only attacks its blocker
    life_point_damage: int = 1
    block_cost: int = 1

    def __post_init__(self) -> None:
        if self.damage_type is DamageType.HEALING:
            raise ValueError(f"enemy {self.id}: healing enemies are not supported yet")
        if self.attack_radius < 0 or self.life_point_damage < 0 or self.block_cost < 1:
            raise ValueError(f"enemy {self.id}: invalid attack_radius/life_point_damage/block_cost")


@dataclass(frozen=True)
class RouteSpec:
    id: str
    spawn: Pos
    home: Pos
    flying: bool = False
    checkpoints: tuple[Pos, ...] = ()


@dataclass(frozen=True)
class SpawnSpec:
    time: float
    enemy: str
    route: str
    count: int = 1
    interval: float = 0.0

    def __post_init__(self) -> None:
        if self.time < 0 or self.count < 1 or self.interval < 0:
            raise ValueError("spawn: need time >= 0, count >= 1 and interval >= 0")


@dataclass(frozen=True)
class WaveSpec:
    spawns: tuple[SpawnSpec, ...]
    pre_delay: float = 0.0
    post_delay: float = 0.0
    max_wait: float | None = None  # None or < 0: wait until all wave enemies leave the field

    def __post_init__(self) -> None:
        if self.pre_delay < 0 or self.post_delay < 0:
            raise ValueError("wave: pre_delay and post_delay cannot be negative")
        if self.max_wait is not None and self.max_wait < 0:
            object.__setattr__(self, "max_wait", None)


@dataclass(frozen=True)
class StageSpec:
    id: str
    map: tuple[str, ...]
    routes: tuple[RouteSpec, ...]
    spawns: tuple[SpawnSpec, ...] = ()
    waves: tuple[WaveSpec, ...] = ()
    initial_dp: int = 10
    dp_per_second: float = 1.0
    max_dp: int = 99
    life_points: int = 3
    deploy_limit: int = 8

    def __post_init__(self) -> None:
        if self.spawns and self.waves:
            raise ValueError(f"stage {self.id}: specify either spawns or waves, not both")
        route_ids = [r.id for r in self.routes]
        if len(set(route_ids)) != len(route_ids):
            raise ValueError(f"stage {self.id}: duplicate route ids")
        all_spawns = [s for w in self.all_waves() for s in w.spawns]
        unknown = {s.route for s in all_spawns} - set(route_ids)
        if unknown:
            raise ValueError(f"stage {self.id}: spawns use unknown routes {sorted(unknown)}")
        if self.life_points < 1 or self.deploy_limit < 1 or self.max_dp < 0:
            raise ValueError(f"stage {self.id}: invalid life_points/deploy_limit/max_dp")

    def all_waves(self) -> tuple[WaveSpec, ...]:
        if self.waves:
            return self.waves
        return (WaveSpec(spawns=self.spawns),) if self.spawns else ()


@dataclass
class Specs:
    operators: dict[str, OperatorSpec] = field(default_factory=dict)
    enemies: dict[str, EnemySpec] = field(default_factory=dict)

    def operator(self, op_id: str) -> OperatorSpec:
        if op_id not in self.operators:
            raise KeyError(f"unknown operator {op_id!r}")
        return self.operators[op_id]

    def enemy(self, enemy_id: str) -> EnemySpec:
        if enemy_id not in self.enemies:
            raise KeyError(f"unknown enemy {enemy_id!r}")
        return self.enemies[enemy_id]

    def add(self, other: Specs) -> None:
        for op_id in other.operators:
            if op_id in self.operators:
                raise ValueError(f"duplicate operator id {op_id!r}")
        for enemy_id in other.enemies:
            if enemy_id in self.enemies:
                raise ValueError(f"duplicate enemy id {enemy_id!r}")
        self.operators.update(other.operators)
        self.enemies.update(other.enemies)


Raw = Mapping[str, Any]
CONTENT_PACKAGE = "arknights_rl.content"


def _stat_name(key: str) -> str:
    return "def_" if key == "def" else key


def _pos(raw: Any) -> Pos:
    row, col = raw
    return (int(row), int(col))


def parse_stats(raw: Raw) -> Stats:
    unknown = {_stat_name(k) for k in raw} - STAT_NAMES
    if unknown:
        raise ValueError(f"unknown stats {sorted(unknown)}")
    return Stats(**{_stat_name(k): v for k, v in raw.items()})


def parse_skill(raw: Raw) -> SkillSpec:
    return SkillSpec(
        id=raw["id"],
        sp_cost=int(raw["sp_cost"]),
        duration=float(raw["duration"]),
        charge=raw.get("charge", "time"),
        auto=bool(raw.get("auto", False)),
        initial_sp=int(raw.get("initial_sp", 0)),
        buffs={_stat_name(k): float(v) for k, v in raw.get("buffs", {}).items()},
    )


def parse_operator(raw: Raw) -> OperatorSpec:
    return OperatorSpec(
        id=raw["id"],
        stats=parse_stats(raw["stats"]),
        cost=int(raw["cost"]),
        redeploy_time=float(raw["redeploy_time"]),
        attack_range=tuple(_pos(p) for p in raw["range"]),
        ranged=bool(raw.get("ranged", False)),
        damage_type=DamageType(raw.get("damage_type", "physical")),
        target_count=int(raw.get("target_count", 1)),
        hits_flying=raw.get("hits_flying"),
        skill=parse_skill(raw["skill"]) if raw.get("skill") else None,
    )


def parse_enemy(raw: Raw) -> EnemySpec:
    return EnemySpec(
        id=raw["id"],
        stats=parse_stats(raw["stats"]),
        flying=bool(raw.get("flying", False)),
        damage_type=DamageType(raw.get("damage_type", "physical")),
        attack_radius=float(raw.get("attack_radius", 0.0)),
        life_point_damage=int(raw.get("life_point_damage", 1)),
        block_cost=int(raw.get("block_cost", 1)),
    )


def parse_spawn(raw: Raw) -> SpawnSpec:
    return SpawnSpec(
        time=float(raw["time"]),
        enemy=raw["enemy"],
        route=raw["route"],
        count=int(raw.get("count", 1)),
        interval=float(raw.get("interval", 0.0)),
    )


def parse_wave(raw: Raw) -> WaveSpec:
    max_wait = raw.get("max_wait")
    return WaveSpec(
        spawns=tuple(parse_spawn(s) for s in raw.get("spawns", ())),
        pre_delay=float(raw.get("pre_delay", 0.0)),
        post_delay=float(raw.get("post_delay", 0.0)),
        max_wait=None if max_wait is None else float(max_wait),
    )


def parse_stage(raw: Raw) -> StageSpec:
    return StageSpec(
        id=raw["id"],
        map=tuple(raw["map"]),
        routes=tuple(
            RouteSpec(
                id=r["id"],
                spawn=_pos(r["spawn"]),
                home=_pos(r["home"]),
                flying=bool(r.get("flying", False)),
                checkpoints=tuple(_pos(c) for c in r.get("checkpoints", ())),
            )
            for r in raw["routes"]
        ),
        spawns=tuple(parse_spawn(s) for s in raw.get("spawns", ())),
        waves=tuple(parse_wave(w) for w in raw.get("waves", ())),
        initial_dp=int(raw.get("initial_dp", 10)),
        dp_per_second=float(raw.get("dp_per_second", 1.0)),
        max_dp=int(raw.get("max_dp", 99)),
        life_points=int(raw.get("life_points", 3)),
        deploy_limit=int(raw.get("deploy_limit", 8)),
    )


def parse_specs(raw: Raw) -> Specs:
    specs = Specs()
    for op in map(parse_operator, raw.get("operators", ())):
        specs.add(Specs(operators={op.id: op}))
    for enemy in map(parse_enemy, raw.get("enemies", ())):
        specs.add(Specs(enemies={enemy.id: enemy}))
    return specs


def load_specs(paths: Iterable[str | Path]) -> Specs:
    specs = Specs()
    for path in paths:
        specs.add(parse_specs(json.loads(Path(path).read_text(encoding="utf-8"))))
    return specs


def load_stage(path: str | Path) -> StageSpec:
    return parse_stage(json.loads(Path(path).read_text(encoding="utf-8")))


def load_builtin_specs() -> Specs:
    text = resources.files(CONTENT_PACKAGE).joinpath("units.json").read_text(encoding="utf-8")
    return parse_specs(json.loads(text))


def load_builtin_stage(stage_id: str) -> StageSpec:
    path = resources.files(CONTENT_PACKAGE).joinpath("stages", f"{stage_id}.json")
    return parse_stage(json.loads(path.read_text(encoding="utf-8")))
