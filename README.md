# Arknights-rl

An RL engine that learns how to play the tower-defense game, Arknights.


## Install (development)

```bash
uv venv && uv pip install -e ".[dev]"     # or: python -m venv .venv && pip install -e ".[dev]"
pytest
```

Optional extras: `.[train]` (torch, stable-baselines3, sb3-contrib), `.[render]` (pygame).

## Layout

- `src/arknights_rl/` — the package (see [docs/architecture.md](docs/architecture.md) for the class design)
- `tests/` — pytest suite

## Quick start

```python
from arknights_rl import (
    ArknightsEnv,
    Direction,
    Game,
    load_builtin_specs,
    load_builtin_stage,
    render_ascii,
)

specs, stage = load_builtin_specs(), load_builtin_stage("demo_01")

# Drive the game directly
game = Game(stage, ["vanguard", "guard", "sniper"], specs, seed=0)
game.deploy(0, (1, 7), Direction.LEFT)  # card 0 at row 1, col 7
print(game.check_deploy(2, (0, 6), Direction.DOWN))  # None, or why it's not allowed
game.advance(30.0)
print(render_ascii(game))

# Or as a Gymnasium env (use env.action_masks() with sb3_contrib.MaskablePPO)
env = ArknightsEnv(stage, ["vanguard", "guard", "sniper"], specs)
obs, info = env.reset(seed=0)
```
