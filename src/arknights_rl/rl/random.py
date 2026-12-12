from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Self

import numpy as np

from arknights_rl.env import ArknightsEnv
from arknights_rl.game import Outcome
from arknights_rl.rl.spec import ActionMask, Obs, RLSpec


class RandomAgent(RLSpec):
    def __init__(
        self,
        env: ArknightsEnv,
        *,
        wait_prob: float | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(env, seed=seed)
        if wait_prob is not None and not 0.0 <= wait_prob <= 1.0:
            raise ValueError(f"wait_prob must be in [0, 1], got {wait_prob}")
        self.wait_prob = wait_prob
        self._seed = seed

    def act(self, obs: Obs, action_mask: ActionMask, *, deterministic: bool = False) -> int:
        if self.wait_prob is None:
            return self.sample_legal(action_mask)
        legal = self.legal_actions(action_mask)
        if legal.size == 0:
            raise ValueError("action_mask has no legal actions")
        non_wait = legal[legal != 0]
        if non_wait.size == 0:
            return int(legal[0])
        if not bool(action_mask[0]):
            return int(self.rng.choice(non_wait))
        if float(self.rng.random()) < self.wait_prob:
            return 0
        return int(self.rng.choice(non_wait))

    def train(self, total_steps: int, *, seed: int | None = None) -> dict[str, float]:
        if total_steps < 0:
            raise ValueError(f"total_steps must be non-negative, got {total_steps}")
        if seed is not None:
            self._seed = seed
            self.rng = np.random.default_rng(seed)
        if total_steps == 0:
            return {"steps": 0.0, "episodes": 0.0, "win_rate": 0.0, "mean_reward": 0.0}

        obs, info = self.env.reset(seed=int(self.rng.integers(2**31 - 1)))
        episodes = 0
        wins = 0
        episode_reward = 0.0
        completed_rewards: list[float] = []

        for step in range(total_steps):
            action = self.act(obs, info["action_mask"], deterministic=False)
            obs, raw_reward, terminated, truncated, info = self.env.step(action)
            episode_reward += float(raw_reward)
            if terminated or truncated:
                episodes += 1
                if self.env.game.outcome is Outcome.VICTORY:
                    wins += 1
                completed_rewards.append(episode_reward)
                episode_reward = 0.0
                if step + 1 < total_steps:
                    obs, info = self.env.reset(seed=int(self.rng.integers(2**31 - 1)))

        return {
            "steps": float(total_steps),
            "episodes": float(episodes),
            "win_rate": wins / episodes if episodes else 0.0,
            "mean_reward": sum(completed_rewards) / episodes if episodes else 0.0,
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "wait_prob": self.wait_prob,
            "seed": self._seed,
            "rng_state": self.rng.bit_generator.state,
            "metadata": self.metadata(),
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, env: ArknightsEnv) -> Self:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        wait_prob = data.get("wait_prob")
        agent = cls(
            env,
            wait_prob=None if wait_prob is None else float(wait_prob),
            seed=data.get("seed"),
        )
        rng_state = data.get("rng_state")
        if rng_state is not None:
            agent.rng.bit_generator.state = rng_state
        return agent
