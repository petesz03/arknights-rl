from arknights_rl.rl.random import RandomAgent
from arknights_rl.rl.spec import ActionMask, EpisodeResult, EvalSummary, Obs, RLSpec, Transition

__all__ = [
    "ActionMask",
    "EpisodeResult",
    "EvalSummary",
    "Obs",
    "RLSpec",
    "RandomAgent",
    "Transition",
]

try:
    from arknights_rl.rl.ppo import MaskablePPO as MaskablePPO
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
else:
    __all__.append("MaskablePPO")
