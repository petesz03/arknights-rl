from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium import spaces

from arknights_rl.board import Board, Direction, Tile
from arknights_rl.game import TICKS_PER_SECOND, Game, Outcome
from arknights_rl.render import render_ascii
from arknights_rl.specs import Pos, Specs, StageSpec

# ("wait",) | ("deploy", card, pos, facing) | ("retreat", card) | ("skill", card)
Action = tuple[Any, ...]

DEFAULT_REWARD_WEIGHTS: dict[str, float] = {
    "victory": 1.0,
    "defeat": -1.0,
    "life_point_lost": -0.3,
    "kill": 0.02,
    "operator_lost": -0.05,
}
DIRECTIONS = tuple(Direction)
GRID_CHANNELS = len(Tile) + 6
CARD_FEATURES = 8
GLOBAL_FEATURES = 5


class ArknightsEnv(gym.Env[dict[str, Any], np.int64]):
    metadata = {"render_modes": ["ansi"], "render_fps": 4}  # noqa: RUF012

    def __init__(
        self,
        stage: StageSpec,
        squad: Sequence[str],
        specs: Specs,
        *,
        decision_interval: float = 1.0,
        max_seconds: float = 600.0,
        ticks_per_second: int = TICKS_PER_SECOND,
        reward_weights: Mapping[str, float] | None = None,
        illegal_action_penalty: float = -0.01,
        render_mode: str | None = None,
    ) -> None:
        if render_mode not in (None, "ansi"):
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        unknown = set(reward_weights or {}) - set(DEFAULT_REWARD_WEIGHTS)
        if unknown:
            raise ValueError(f"unknown reward weights {sorted(unknown)}")
        self.stage = stage
        self.squad = tuple(squad)
        self.specs = specs
        self.decision_interval = decision_interval
        self.max_seconds = max_seconds
        self.ticks_per_second = ticks_per_second
        self.reward_weights = {**DEFAULT_REWARD_WEIGHTS, **(reward_weights or {})}
        self.illegal_action_penalty = illegal_action_penalty
        self.render_mode = render_mode

        board = Board(stage.map)
        self.height, self.width = board.height, board.width
        self.tiles: tuple[Pos, ...] = tuple(board.deploy_positions())
        self._tile_index = {t: i for i, t in enumerate(self.tiles)}
        self._tile_onehot = np.stack([board.to_array() == t for t in Tile]).astype(np.float32)

        n_cards = len(self.squad)
        self._per_card = len(self.tiles) * len(DIRECTIONS)
        self._retreat_start = 1 + n_cards * self._per_card
        self._skill_start = self._retreat_start + n_cards
        self.num_actions = self._skill_start + n_cards
        self.action_space = spaces.Discrete(self.num_actions)
        self.observation_space = spaces.Dict(
            {
                "grid": spaces.Box(0, np.inf, (GRID_CHANNELS, self.height, self.width), np.float32),
                "cards": spaces.Box(0, np.inf, (n_cards, CARD_FEATURES), np.float32),
                "globals": spaces.Box(0, np.inf, (GLOBAL_FEATURES,), np.float32),
            }
        )
        self.game = self._new_game(seed=0)

    def decode(self, index: int) -> Action:
        if not 0 <= index < self.num_actions:
            raise IndexError(f"action {index} out of range")
        if index == 0:
            return ("wait",)
        if index < self._retreat_start:
            card, rest = divmod(index - 1, self._per_card)
            tile, facing = divmod(rest, len(DIRECTIONS))
            return ("deploy", card, self.tiles[tile], DIRECTIONS[facing])
        if index < self._skill_start:
            return ("retreat", index - self._retreat_start)
        return ("skill", index - self._skill_start)

    def encode(self, action: Action) -> int:
        kind = action[0]
        if kind == "wait":
            return 0
        if kind == "deploy":
            _, card, pos, facing = action
            return (
                1
                + int(card) * self._per_card
                + self._tile_index[pos] * len(DIRECTIONS)
                + DIRECTIONS.index(facing)
            )
        if kind == "retreat":
            return self._retreat_start + int(action[1])
        if kind == "skill":
            return self._skill_start + int(action[1])
        raise ValueError(f"unknown action {action!r}")

    def check(self, action: Action) -> str | None:
        kind = action[0]
        if kind == "wait":
            return None
        if kind == "deploy":
            return self.game.check_deploy(*action[1:])
        if kind == "retreat":
            return self.game.check_retreat(action[1])
        return self.game.check_skill(action[1])

    def action_masks(self) -> npt.NDArray[np.bool_]:
        mask = np.zeros(self.num_actions, dtype=np.bool_)
        mask[0] = True
        if self.game.is_over:
            return mask
        for card in range(len(self.squad)):
            base = 1 + card * self._per_card
            for t, pos in enumerate(self.tiles):
                # Facing never affects legality, so check once per tile.
                if self.game.check_deploy(card, pos, Direction.RIGHT) is None:
                    start = base + t * len(DIRECTIONS)
                    mask[start : start + len(DIRECTIONS)] = True
            mask[self._retreat_start + card] = self.game.check_retreat(card) is None
            mask[self._skill_start + card] = self.game.check_skill(card) is None
        return mask

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)
        self.game = self._new_game(seed=int(self.np_random.integers(2**31 - 1)))
        return self._observe(), self._info(illegal=False)

    def step(
        self, action: np.int64 | int
    ) -> tuple[dict[str, Any], SupportsFloat, bool, bool, dict[str, Any]]:
        if self.game.is_over:
            raise RuntimeError("episode is over; call reset()")
        game = self.game
        before = (game.kills, game.life_points, game.operators_lost)
        decoded = self.decode(int(action))
        illegal = self.check(decoded) is not None
        if not illegal:
            self._apply(decoded)
        game.advance(self.decision_interval)

        w = self.reward_weights
        reward = self.illegal_action_penalty if illegal else 0.0
        reward += w["kill"] * (game.kills - before[0])
        reward += w["life_point_lost"] * (before[1] - game.life_points)
        reward += w["operator_lost"] * (game.operators_lost - before[2])
        if game.outcome is Outcome.VICTORY:
            reward += w["victory"]
        elif game.outcome is Outcome.DEFEAT:
            reward += w["defeat"]

        terminated = game.is_over
        truncated = not terminated and game.seconds >= self.max_seconds
        return self._observe(), reward, terminated, truncated, self._info(illegal=illegal)

    def render(self) -> str | None:
        return render_ascii(self.game) if self.render_mode == "ansi" else None

    def _new_game(self, seed: int) -> Game:
        return Game(
            self.stage, self.squad, self.specs, seed=seed, ticks_per_second=self.ticks_per_second
        )

    def _apply(self, action: Action) -> None:
        kind = action[0]
        if kind == "deploy":
            self.game.deploy(*action[1:])
        elif kind == "retreat":
            self.game.retreat(action[1])
        elif kind == "skill":
            self.game.use_skill(action[1])

    def _observe(self) -> dict[str, Any]:
        game = self.game
        n = len(Tile)
        grid = np.zeros((GRID_CHANNELS, self.height, self.width), np.float32)
        grid[:n] = self._tile_onehot
        for op in game.operators.values():
            grid[n, op.pos[0], op.pos[1]] = 1.0
            grid[n + 1, op.pos[0], op.pos[1]] = op.hp_fraction
            for r, c in op.range_tiles:
                if 0 <= r < self.height and 0 <= c < self.width:
                    grid[n + 5, r, c] += 1.0
        for enemy in game.enemies.values():
            r, c = enemy.tile
            if 0 <= r < self.height and 0 <= c < self.width:
                grid[n + (3 if enemy.spec.flying else 2), r, c] += 1.0
                grid[n + 4, r, c] += enemy.hp_fraction

        cards = np.zeros((len(self.squad), CARD_FEATURES), np.float32)
        max_dp = max(game.stage.max_dp, 1)
        for card in game.cards:
            skill = card.operator.skill if card.operator else None
            cards[card.index] = (
                card.ready,
                card.deployed,
                card.cooldown / card.spec.redeploy_time if card.spec.redeploy_time else 0.0,
                card.cost() / max_dp,
                game.dp + 1e-9 >= card.cost(),
                skill.sp / skill.spec.sp_cost if skill else 0.0,
                skill.active if skill else 0.0,
                skill.ready if skill else 0.0,
            )

        total = game.spawns_total
        globals_ = np.array(
            [
                game.dp / max_dp,
                game.life_points / game.stage.life_points,
                game.seconds / 300.0,
                game.spawns_remaining / total if total else 0.0,
                len(game.enemies) / 10.0,
            ],
            dtype=np.float32,
        )
        return {"grid": grid, "cards": cards, "globals": globals_}

    def _info(self, *, illegal: bool) -> dict[str, Any]:
        return {
            "action_mask": self.action_masks(),
            "illegal_action": illegal,
            "outcome": self.game.outcome.name,
            "life_points": self.game.life_points,
            "seconds": self.game.seconds,
        }
