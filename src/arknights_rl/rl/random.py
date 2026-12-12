from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np

from arknights_rl.env import Action, ArknightsEnv
from arknights_rl.rl.spec import ActionMask, EpisodeResult, EvalSummary, Obs, RLSpec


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
        legal = self.legal_actions(action_mask)
        if legal.size == 0:
            raise ValueError("action_mask has no legal actions")
        if deterministic:
            if self.wait_prob is None:
                return int(legal[0])
            non_wait = legal[legal != 0]
            if non_wait.size == 0:
                return int(legal[0])
            if not bool(action_mask[0]):
                return int(non_wait[0])
            return 0 if self.wait_prob >= 0.5 else int(non_wait[0])
        if self.wait_prob is None:
            return int(self.rng.choice(legal))
        non_wait = legal[legal != 0]
        if non_wait.size == 0:
            return int(legal[0])
        if not bool(action_mask[0]):
            return int(self.rng.choice(non_wait))
        if float(self.rng.random()) < self.wait_prob:
            return 0
        return int(self.rng.choice(non_wait))

    def run_episode(
        self,
        *,
        env: ArknightsEnv | None = None,
        seed: int | None = None,
        deterministic: bool = False,
        strict_mask: bool = False,
    ) -> EpisodeResult:
        return super().run_episode(
            env=env,
            seed=seed,
            deterministic=deterministic,
            strict_mask=strict_mask,
        )

    def evaluate(
        self,
        episodes: int = 10,
        *,
        env: ArknightsEnv | None = None,
        seeds: Sequence[int] | None = None,
        deterministic: bool = False,
        strict_mask: bool = False,
    ) -> EvalSummary:
        return super().evaluate(
            episodes,
            env=env,
            seeds=seeds,
            deterministic=deterministic,
            strict_mask=strict_mask,
        )

    def train(self, total_steps: int, *, seed: int | None = None) -> dict[str, float]:
        if total_steps < 0:
            raise ValueError(f"total_steps must be non-negative, got {total_steps}")
        if seed is not None:
            self._seed = seed
            self.rng = np.random.default_rng(seed)
        if total_steps == 0:
            return {"steps": 0.0, "episodes": 0.0, "win_rate": 0.0, "mean_reward": 0.0}

        obs, info = self.env.reset(seed=int(self.rng.integers(2**31 - 1)))
        self.on_episode_start(self.env)
        episodes = 0
        wins = 0
        episode_reward = 0.0
        episode_steps = 0
        illegal_actions = 0
        episode_actions: list[Action] = []
        completed_rewards: list[float] = []

        for step in range(total_steps):
            action = self.act(obs, info["action_mask"], deterministic=False)
            decoded = self.env.decode(action)
            next_obs, raw_reward, terminated, truncated, info = self.env.step(action)
            reward = float(raw_reward)
            done = terminated or truncated

            episode_reward += reward
            episode_steps += 1
            if info.get("illegal_action"):
                illegal_actions += 1
            episode_actions.append(decoded)
            self.on_step(obs, action, reward, next_obs, done, info)
            obs = next_obs

            if done:
                game = self.env.game
                result = EpisodeResult(
                    outcome=game.outcome,
                    total_reward=episode_reward,
                    steps=episode_steps,
                    seconds=game.seconds,
                    kills=game.kills,
                    leaks=game.leaks,
                    life_points=game.life_points,
                    operators_lost=game.operators_lost,
                    illegal_actions=illegal_actions,
                    truncated=truncated,
                    actions=tuple(episode_actions),
                )
                self.on_episode_end(result)
                episodes += 1
                if result.won:
                    wins += 1
                completed_rewards.append(episode_reward)
                episode_reward = 0.0
                episode_steps = 0
                illegal_actions = 0
                episode_actions = []
                if step + 1 < total_steps:
                    obs, info = self.env.reset(seed=int(self.rng.integers(2**31 - 1)))
                    self.on_episode_start(self.env)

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
