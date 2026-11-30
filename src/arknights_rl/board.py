from __future__ import annotations

import bisect
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from itertools import pairwise
from typing import Any

import numpy as np
import numpy.typing as npt

from arknights_rl.specs import Pos, RouteSpec

Point = tuple[float, float]


class Tile(IntEnum):
    WALL = 0
    FLOOR = 1
    ROAD = 2
    HIGH_GROUND = 3
    HOLE = 4
    SPAWN = 5
    HOME = 6


GLYPHS: dict[str, Tile] = {
    "#": Tile.WALL,
    "-": Tile.FLOOR,
    ".": Tile.ROAD,
    "^": Tile.HIGH_GROUND,
    "o": Tile.HOLE,
    "S": Tile.SPAWN,
    "G": Tile.HOME,
}
TILE_GLYPH = {tile: glyph for glyph, tile in GLYPHS.items()}

WALKABLE = frozenset({Tile.FLOOR, Tile.ROAD, Tile.SPAWN, Tile.HOME})
MELEE_TILES = frozenset({Tile.ROAD})
RANGED_TILES = frozenset({Tile.HIGH_GROUND})


class Direction(Enum):
    UP = (-1, 0)
    DOWN = (1, 0)
    LEFT = (0, -1)
    RIGHT = (0, 1)

    def rotate(self, offset: Pos) -> Pos:
        side, forward = offset
        if self is Direction.RIGHT:
            return (side, forward)
        if self is Direction.DOWN:
            return (forward, -side)
        if self is Direction.LEFT:
            return (-side, -forward)
        return (-forward, side)


def tile_of(point: Point) -> Pos:
    return (math.floor(point[0] + 0.5), math.floor(point[1] + 0.5))


class Board:
    def __init__(self, rows: Sequence[str]) -> None:
        if not rows or not rows[0]:
            raise ValueError("map needs at least one non-empty row")
        if any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("map rows must all have the same length")
        bad = {ch for row in rows for ch in row} - set(GLYPHS)
        if bad:
            raise ValueError(f"unknown map characters {sorted(bad)}")
        self.tiles = tuple(tuple(GLYPHS[ch] for ch in row) for row in rows)
        self.height = len(rows)
        self.width = len(rows[0])

    def in_bounds(self, pos: Pos) -> bool:
        return 0 <= pos[0] < self.height and 0 <= pos[1] < self.width

    def tile(self, pos: Pos) -> Tile:
        if not self.in_bounds(pos):
            raise IndexError(f"{pos} is outside the {self.height}x{self.width} map")
        return self.tiles[pos[0]][pos[1]]

    def walkable(self, pos: Pos) -> bool:
        return self.in_bounds(pos) and self.tile(pos) in WALKABLE

    def can_deploy(self, pos: Pos, ranged: bool) -> bool:
        return self.in_bounds(pos) and self.tile(pos) in (RANGED_TILES if ranged else MELEE_TILES)

    def positions(self) -> list[Pos]:
        return [(r, c) for r in range(self.height) for c in range(self.width)]

    def positions_of(self, tile: Tile) -> list[Pos]:
        return [p for p in self.positions() if self.tile(p) is tile]

    def deploy_positions(self) -> list[Pos]:
        return [p for p in self.positions() if self.tile(p) in MELEE_TILES | RANGED_TILES]

    def find_path(self, start: Pos, goal: Pos) -> list[Pos]:
        for pos in (start, goal):
            if not self.walkable(pos):
                raise ValueError(f"{pos} is not walkable")
        came_from: dict[Pos, Pos | None] = {start: None}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            if current == goal:
                break
            for d in Direction:  # fixed order keeps tie-breaking deterministic
                nxt = (current[0] + d.value[0], current[1] + d.value[1])
                if nxt not in came_from and self.walkable(nxt):
                    came_from[nxt] = current
                    queue.append(nxt)
        if goal not in came_from:
            raise ValueError(f"no walkable path from {start} to {goal}")
        path: list[Pos] = []
        node: Pos | None = goal
        while node is not None:
            path.append(node)
            node = came_from[node]
        return path[::-1]

    def to_ascii(self) -> list[str]:
        return ["".join(TILE_GLYPH[t] for t in row) for row in self.tiles]

    def to_array(self) -> npt.NDArray[np.int8]:
        return np.array(self.tiles, dtype=np.int8)

    def __deepcopy__(self, memo: dict[int, Any]) -> Board:
        return self  # immutable


@dataclass(frozen=True)
class Route:
    id: str
    flying: bool
    waypoints: tuple[Point, ...]
    _cumulative: tuple[float, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.waypoints:
            raise ValueError(f"route {self.id}: needs at least one waypoint")
        lengths = [0.0]
        for a, b in pairwise(self.waypoints):
            lengths.append(lengths[-1] + math.dist(a, b))
        object.__setattr__(self, "_cumulative", tuple(lengths))

    @property
    def length(self) -> float:
        return self._cumulative[-1]

    def point_at(self, distance: float) -> Point:
        if distance <= 0:
            return self.waypoints[0]
        if distance >= self.length:
            return self.waypoints[-1]
        i = bisect.bisect_right(self._cumulative, distance) - 1
        start, end = self._cumulative[i], self._cumulative[i + 1]
        t = (distance - start) / (end - start)
        (r0, c0), (r1, c1) = self.waypoints[i], self.waypoints[i + 1]
        return (r0 + (r1 - r0) * t, c0 + (c1 - c0) * t)

    def __deepcopy__(self, memo: dict[int, Any]) -> Route:
        return self  # immutable


def build_route(board: Board, spec: RouteSpec) -> Route:
    stops = [spec.spawn, *spec.checkpoints, spec.home]
    for stop in stops:
        if not board.in_bounds(stop):
            raise ValueError(f"route {spec.id}: {stop} is outside the map")
    if spec.flying:
        cells = stops
    else:
        cells = [stops[0]]
        for a, b in pairwise(stops):
            cells.extend(board.find_path(a, b)[1:])
    return Route(spec.id, spec.flying, tuple((float(r), float(c)) for r, c in _corners(cells)))


def _corners(cells: list[Pos]) -> list[Pos]:
    cells = [c for i, c in enumerate(cells) if i == 0 or c != cells[i - 1]]
    if len(cells) <= 2:
        return cells
    kept = [cells[0]]
    for prev, cur, nxt in zip(cells, cells[1:], cells[2:], strict=False):
        d1 = (cur[0] - prev[0], cur[1] - prev[1])
        d2 = (nxt[0] - cur[0], nxt[1] - cur[1])
        same_direction = d1[0] * d2[1] == d1[1] * d2[0] and d1[0] * d2[0] + d1[1] * d2[1] > 0
        if not same_direction:
            kept.append(cur)
    kept.append(cells[-1])
    return kept
