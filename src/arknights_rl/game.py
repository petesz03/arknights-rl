from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from arknights_rl.board import Board, Direction, Route, build_route
from arknights_rl.specs import DamageType, EnemySpec, OperatorSpec, Pos, Specs, StageSpec
from arknights_rl.units import EPSILON, Enemy, Operator, Unit

TICKS_PER_SECOND = 30
REDEPLOY_COST_STEP = 0.5
MAX_COST_MULTIPLIER = 2.0
RETREAT_REFUND = 0.5


class Outcome(Enum):
    ONGOING = "ongoing"
    VICTORY = "victory"
    DEFEAT = "defeat"


class IllegalAction(ValueError):
    pass


@dataclass(frozen=True)
class _Wave:
    spawns: tuple[tuple[int, EnemySpec, str], ...]
    pre_delay_ticks: int
    post_delay_ticks: int
    max_wait_ticks: int | None


@dataclass
class Card:
    index: int
    spec: OperatorSpec
    operator: Operator | None = None
    cooldown: float = 0.0
    deploy_count: int = 0
    cost_paid: int = 0

    @property
    def deployed(self) -> bool:
        return self.operator is not None

    @property
    def ready(self) -> bool:
        return self.operator is None and self.cooldown <= 0

    def cost(self) -> int:
        multiplier = min(1.0 + REDEPLOY_COST_STEP * self.deploy_count, MAX_COST_MULTIPLIER)
        return math.floor(self.spec.cost * multiplier + 0.5)


class Game:
    def __init__(
        self,
        stage: StageSpec,
        squad: Sequence[str],
        specs: Specs,
        *,
        seed: int = 0,
        ticks_per_second: int = TICKS_PER_SECOND,
    ) -> None:
        if ticks_per_second <= 0:
            raise ValueError("ticks_per_second must be positive")
        if not squad or len(set(squad)) != len(squad):
            raise ValueError("squad must be non-empty with no repeated operators")
        self.stage = stage
        self.board = Board(stage.map)
        self.routes: dict[str, Route] = {r.id: build_route(self.board, r) for r in stage.routes}
        self.ticks_per_second = ticks_per_second
        self.tick_count = 0
        self.rng = np.random.default_rng(seed)

        self.dp = float(stage.initial_dp)
        self.life_points = stage.life_points
        self.cards = [Card(i, specs.operator(op_id)) for i, op_id in enumerate(squad)]
        self.operators: dict[int, Operator] = {}
        self.enemies: dict[int, Enemy] = {}
        self.outcome = Outcome.ONGOING

        waves: list[_Wave] = []
        for wave in stage.all_waves():
            items = []
            for s in wave.spawns:
                enemy = specs.enemy(s.enemy)
                if enemy.flying != self.routes[s.route].flying:
                    raise ValueError(f"enemy {s.enemy} cannot use route {s.route}")
                for i in range(s.count):
                    offset = round((s.time + i * s.interval) * ticks_per_second)
                    items.append((offset, enemy, s.route))
            items.sort(key=lambda item: item[0])  # stable: same-tick spawns keep file order
            waves.append(
                _Wave(
                    spawns=tuple(items),
                    pre_delay_ticks=round(wave.pre_delay * ticks_per_second),
                    post_delay_ticks=round(wave.post_delay * ticks_per_second),
                    max_wait_ticks=(
                        None if wave.max_wait is None else round(wave.max_wait * ticks_per_second)
                    ),
                )
            )
        self._waves = tuple(waves)
        self._wave_index = 0
        self._wave_start_tick = self._waves[0].pre_delay_ticks if self._waves else 0
        self._wave_next_spawn = 0
        self._wave_wait_start_tick: int | None = None
        self._wave_enemies: set[int] = set()
        self._spawns_total = sum(len(w.spawns) for w in self._waves)
        self._spawns_done = 0
        self._last_uid = 0

        self.kills = 0
        self.leaks = 0
        self.operators_lost = 0
        self.log: list[tuple[int, str]] = []

    @property
    def dt(self) -> float:
        return 1.0 / self.ticks_per_second

    @property
    def seconds(self) -> float:
        return self.tick_count / self.ticks_per_second

    @property
    def is_over(self) -> bool:
        return self.outcome is not Outcome.ONGOING

    @property
    def dp_whole(self) -> int:
        return math.floor(self.dp + EPSILON)

    @property
    def spawns_total(self) -> int:
        return self._spawns_total

    @property
    def spawns_remaining(self) -> int:
        return self._spawns_total - self._spawns_done

    @property
    def wave_index(self) -> int:
        return self._wave_index

    @property
    def waves_total(self) -> int:
        return len(self._waves)

    @property
    def waiting_for_wave_clear(self) -> bool:
        return self._wave_wait_start_tick is not None and self._wave_index + 1 < len(self._waves)

    def upcoming_spawns(self, limit: int) -> list[tuple[float | None, EnemySpec, str]]:
        if limit <= 0 or self._wave_index >= len(self._waves):
            return []
        result: list[tuple[float | None, EnemySpec, str]] = []
        active = self._waves[self._wave_index]
        for offset, spec, route in active.spawns[self._wave_next_spawn :]:
            result.append(((self._wave_start_tick + offset) / self.ticks_per_second, spec, route))
            if len(result) >= limit:
                return result
        for wave in self._waves[self._wave_index + 1 :]:
            for _, spec, route in wave.spawns:
                result.append((None, spec, route))
                if len(result) >= limit:
                    return result
        return result

    def operator_at(self, pos: Pos) -> Operator | None:
        return next((op for op in self.operators.values() if op.pos == pos), None)

    def card(self, index: int) -> Card:
        if not 0 <= index < len(self.cards):
            raise IndexError(f"no card at index {index}")
        return self.cards[index]

    def clone(self) -> Game:
        return copy.deepcopy(self)

    def check_deploy(self, card_index: int, pos: Pos, facing: Direction) -> str | None:
        if self.is_over:
            return "the stage is over"
        if not 0 <= card_index < len(self.cards):
            return f"no card at index {card_index}"
        card = self.cards[card_index]
        if card.deployed:
            return f"{card.spec.id} is already deployed"
        if card.cooldown > 0:
            return f"{card.spec.id} is on cooldown ({card.cooldown:.1f}s)"
        if sum(c.deployed for c in self.cards) >= self.stage.deploy_limit:
            return "deployment limit reached"
        if self.dp + EPSILON < card.cost():
            return f"not enough DP ({self.dp_whole} < {card.cost()})"
        if not self.board.can_deploy(pos, card.spec.ranged):
            kind = "ranged" if card.spec.ranged else "melee"
            return f"{card.spec.id} ({kind}) cannot deploy on {pos}"
        if self.operator_at(pos) is not None:
            return f"{pos} is occupied"
        return None

    def deploy(self, card_index: int, pos: Pos, facing: Direction) -> Operator:
        self._require(self.check_deploy(card_index, pos, facing))
        card = self.cards[card_index]
        cost = card.cost()
        self.dp -= cost
        op = Operator(self._new_uid(), card.spec, card_index, pos, facing)
        self.operators[op.uid] = op
        card.operator = op
        card.cost_paid = cost
        card.deploy_count += 1
        self._log(f"deployed {card.spec.id} at {pos} facing {facing.name} for {cost} DP")
        return op

    def check_retreat(self, card_index: int) -> str | None:
        if self.is_over:
            return "the stage is over"
        if self._deployed_operator(card_index) is None:
            return f"{self._card_name(card_index)} is not deployed"
        return None

    def retreat(self, card_index: int) -> None:
        self._require(self.check_retreat(card_index))
        op = self._deployed_operator(card_index)
        assert op is not None
        self._remove_operator(op)
        refund = math.floor(self.cards[card_index].cost_paid * RETREAT_REFUND)
        self.dp = min(self.dp + refund, self.stage.max_dp)
        self._log(f"retreated {op.spec.id}, refunded {refund} DP")

    def check_skill(self, card_index: int) -> str | None:
        if self.is_over:
            return "the stage is over"
        op = self._deployed_operator(card_index)
        if op is None:
            return f"{self._card_name(card_index)} is not deployed"
        if op.skill is None:
            return f"{op.spec.id} has no skill"
        if op.skill.spec.auto:
            return f"{op.skill.spec.id} activates automatically"
        if not op.skill.ready:
            return f"{op.skill.spec.id} is not ready"
        return None

    def use_skill(self, card_index: int) -> None:
        self._require(self.check_skill(card_index))
        op = self._deployed_operator(card_index)
        assert op is not None and op.skill is not None
        op.skill.activate(op)
        self._log(f"{op.spec.id} used {op.skill.spec.id}")

    def advance(self, seconds: float) -> None:
        for _ in range(round(seconds * self.ticks_per_second)):
            if self.is_over:
                break
            self.tick()

    def tick(self) -> None:
        if self.is_over:
            return
        self.tick_count += 1
        # Step order is part of the game rules.
        dt = self.dt
        self._spawn_enemies()
        self._regen_dp_and_cooldowns(dt)
        self._update_skills(dt)
        self._move_enemies(dt)
        self._block_enemies()
        self._resolve_attacks(dt)
        self._remove_dead()
        self._check_end()

    def _spawn_enemies(self) -> None:
        while self._wave_index < len(self._waves):
            wave = self._waves[self._wave_index]
            if self.tick_count < self._wave_start_tick:
                break
            while (
                self._wave_next_spawn < len(wave.spawns)
                and self._wave_start_tick + wave.spawns[self._wave_next_spawn][0] <= self.tick_count
            ):
                _, spec, route_id = wave.spawns[self._wave_next_spawn]
                enemy = Enemy(self._new_uid(), spec, self.routes[route_id])
                self.enemies[enemy.uid] = enemy
                self._wave_enemies.add(enemy.uid)
                self._wave_next_spawn += 1
                self._spawns_done += 1
                self._log(f"spawned {spec.id} #{enemy.uid} on {route_id}")
            if self._wave_next_spawn < len(wave.spawns):
                break
            if self._wave_wait_start_tick is None:
                self._wave_wait_start_tick = self.tick_count
            if self._wave_index + 1 >= len(self._waves):
                break
            timed_out = (
                wave.max_wait_ticks is not None
                and self.tick_count - self._wave_wait_start_tick >= wave.max_wait_ticks
            )
            if not self._wave_enemies or timed_out:
                self._start_next_wave(self.tick_count)
                continue
            break

    def _check_wave_clear(self) -> None:
        if (
            self.is_over
            or self._wave_wait_start_tick is None
            or self._wave_enemies
            or self._wave_index + 1 >= len(self._waves)
        ):
            return
        self._start_next_wave(self.tick_count)

    def _start_next_wave(self, cleared_at_tick: int) -> None:
        prev = self._waves[self._wave_index]
        self._wave_index += 1
        nxt = self._waves[self._wave_index]
        self._wave_start_tick = cleared_at_tick + prev.post_delay_ticks + nxt.pre_delay_ticks
        self._wave_next_spawn = 0
        self._wave_wait_start_tick = None
        self._wave_enemies.clear()
        self._log(f"wave {self._wave_index + 1} queued")

    def _regen_dp_and_cooldowns(self, dt: float) -> None:
        self.dp = min(self.dp + self.stage.dp_per_second * dt, self.stage.max_dp)
        for card in self.cards:
            if card.cooldown > 0:
                card.cooldown -= dt
                if card.cooldown <= EPSILON:
                    card.cooldown = 0.0

    def _update_skills(self, dt: float) -> None:
        for op in self.operators.values():
            if op.skill is None:
                continue
            op.skill.tick(op, dt)
            if op.skill.spec.auto and op.skill.ready:
                op.skill.activate(op)
                self._log(f"{op.spec.id} auto-used {op.skill.spec.id}")

    def _move_enemies(self, dt: float) -> None:
        for enemy in self.enemies.values():
            enemy.move(dt)

    def _block_enemies(self) -> None:
        for enemy in self.enemies.values():
            if enemy.blocked_by is not None or enemy.spec.flying:
                continue
            candidates = [
                op
                for op in self.operators.values()
                if self.board.walkable(op.pos) and op.can_block(enemy) and op.overlaps(enemy)
            ]
            if candidates:
                op = min(candidates, key=lambda o: (math.dist(enemy.position, o.position), o.uid))
                op.block(enemy)

    def _resolve_attacks(self, dt: float) -> None:
        operators = list(self.operators.values())
        enemies = list(self.enemies.values())
        attackers: list[Unit] = [*operators, *enemies]
        for unit in attackers:
            if not unit.alive:
                continue
            unit.attack_cooldown -= dt
            if unit.attack_cooldown > EPSILON:
                continue
            if isinstance(unit, Operator):
                targets = unit.pick_targets(enemies, operators)
            else:
                assert isinstance(unit, Enemy)
                targets = unit.pick_targets(operators)
            if not targets:
                unit.attack_cooldown = max(
                    unit.attack_cooldown, 0.0
                )  # idle time doesn't bank attacks
                continue
            atk = unit.stat("atk")
            for target in targets:
                if unit.damage_type is DamageType.HEALING:
                    target.heal(atk)
                else:
                    target.take_damage(atk, unit.damage_type, unit.uid)
            unit.on_attack()
            # Add rather than assign so sub-tick overshoot carries over and the rate stays exact.
            unit.attack_cooldown += unit.attack_interval()

    def _remove_dead(self) -> None:
        for enemy in [e for e in self.enemies.values() if not e.alive]:
            self._remove_enemy(enemy)
            self.kills += 1
            self._log(f"{enemy.spec.id} #{enemy.uid} killed by #{enemy.last_attacker}")
        for op in [o for o in self.operators.values() if not o.alive]:
            self._remove_operator(op)
            self.operators_lost += 1
            self._log(f"{op.spec.id} was killed")
        self._check_wave_clear()

    def _check_end(self) -> None:
        for enemy in [e for e in self.enemies.values() if e.reached_goal]:
            self._remove_enemy(enemy)
            self.leaks += 1
            self.life_points = max(self.life_points - enemy.spec.life_point_damage, 0)
            self._log(f"{enemy.spec.id} #{enemy.uid} reached home; LP {self.life_points}")
        if self.life_points <= 0:
            self.outcome = Outcome.DEFEAT
        else:
            self._check_wave_clear()
            if self.spawns_remaining == 0 and not self.enemies:
                self.outcome = Outcome.VICTORY  # leaks don't prevent victory
        if self.is_over:
            self._log(f"stage ended: {self.outcome.name}")

    def _card_name(self, card_index: int) -> str:
        if 0 <= card_index < len(self.cards):
            return self.cards[card_index].spec.id
        return f"card {card_index}"

    def _deployed_operator(self, card_index: int) -> Operator | None:
        if 0 <= card_index < len(self.cards):
            return self.cards[card_index].operator
        return None

    def _remove_operator(self, op: Operator) -> None:
        del self.operators[op.uid]
        for enemy_uid in op.blocking:
            if enemy_uid in self.enemies:
                self.enemies[enemy_uid].blocked_by = None
        op.blocking.clear()
        card = self.cards[op.card_index]
        card.operator = None
        card.cooldown = card.spec.redeploy_time

    def _remove_enemy(self, enemy: Enemy) -> None:
        del self.enemies[enemy.uid]
        self._wave_enemies.discard(enemy.uid)
        if enemy.blocked_by is not None and enemy.blocked_by in self.operators:
            self.operators[enemy.blocked_by].blocking.pop(enemy.uid, None)
        enemy.blocked_by = None

    def _new_uid(self) -> int:
        self._last_uid += 1
        return self._last_uid

    def _log(self, message: str) -> None:
        self.log.append((self.tick_count, message))

    @staticmethod
    def _require(reason: str | None) -> None:
        if reason is not None:
            raise IllegalAction(reason)
