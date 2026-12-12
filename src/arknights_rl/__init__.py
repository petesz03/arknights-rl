from arknights_rl.board import Board, Direction, Route, Tile
from arknights_rl.env import ArknightsEnv
from arknights_rl.game import Card, Game, IllegalAction, Outcome
from arknights_rl.render import render_ascii
from arknights_rl.rl import EpisodeResult, EvalSummary, RandomAgent, RLSpec, Transition
from arknights_rl.specs import (
    DamageType,
    EnemySpec,
    OperatorSpec,
    RouteSpec,
    SkillSpec,
    SpawnSpec,
    Specs,
    StageSpec,
    Stats,
    WaveSpec,
    load_builtin_specs,
    load_builtin_stage,
    load_specs,
    load_stage,
)
from arknights_rl.units import Enemy, Operator, Skill, Unit, mitigate

__version__ = "0.1.0"

__all__ = [
    "ArknightsEnv",
    "Board",
    "Card",
    "DamageType",
    "Direction",
    "Enemy",
    "EnemySpec",
    "EpisodeResult",
    "EvalSummary",
    "Game",
    "IllegalAction",
    "Operator",
    "OperatorSpec",
    "Outcome",
    "RLSpec",
    "RandomAgent",
    "Route",
    "RouteSpec",
    "Skill",
    "SkillSpec",
    "SpawnSpec",
    "Specs",
    "StageSpec",
    "Stats",
    "Tile",
    "Transition",
    "Unit",
    "WaveSpec",
    "load_builtin_specs",
    "load_builtin_stage",
    "load_specs",
    "load_stage",
    "mitigate",
    "render_ascii",
]

try:
    from arknights_rl.rl.ppo import MaskablePPO as MaskablePPO
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
else:
    __all__.append("MaskablePPO")