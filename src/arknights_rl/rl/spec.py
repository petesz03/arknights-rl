from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt

from arknights_rl.env import Action, ArknightsEnv
from arknights_rl.game import Outcome

Obs = dict[str, Any]
ActionMask = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Transition:
    """One environment step recorded during a rollout."""

    obs: Obs
    action: int
    reward: float
    next_obs: Obs
    terminated: bool
    truncated: bool
    action_mask: ActionMask
    next_action_mask: ActionMask


@dataclass(frozen=True)
class EpisodeResult:
    """Summary metrics and action trace from one completed episode."""

    outcome: Outcome
    total_reward: float
    steps: int
    seconds: float
    kills: int
    leaks: int
    life_points: int
    operators_lost: int
    illegal_actions: int
    truncated: bool
    actions: tuple[Action, ...] = ()

    @property
    def won(self) -> bool:
        """Return True if the episode ended in victory."""
        return self.outcome is Outcome.VICTORY

    def summary(self) -> str:
        """Format the episode metrics as a single-line string."""
        return (
            f"{self.outcome.name}  reward={self.total_reward:+.3f}  steps={self.steps}  "
            f"t={self.seconds:.1f}s  kills={self.kills}  leaks={self.leaks}  "
            f"LP={self.life_points}  lost={self.operators_lost}"
        )


@dataclass(frozen=True)
class EvalSummary:
    """Averaged evaluation metrics across multiple episodes."""

    episodes: int
    win_rate: float
    mean_reward: float
    mean_steps: float
    mean_kills: float
    mean_leaks: float
    mean_life_points: float
    mean_operators_lost: float
    mean_illegal_actions: float
    results: tuple[EpisodeResult, ...]

    def summary(self) -> str:
        """Format the averaged evaluation metrics as a single-line string."""
        return (
            f"episodes={self.episodes}  win_rate={self.win_rate:.1%}  "
            f"reward={self.mean_reward:+.3f}  steps={self.mean_steps:.1f}  "
            f"kills={self.mean_kills:.1f}  leaks={self.mean_leaks:.2f}  "
            f"LP={self.mean_life_points:.2f}"
        )


class RLSpec(ABC):
    """Base interface for RL agents interacting with ArknightsEnv."""

    def __init__(self, env: ArknightsEnv, *, seed: int | None = None) -> None:
        """Bind the agent to env and initialize its random number generator."""
        self.env = env
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def act(self, obs: Obs, action_mask: ActionMask, *, deterministic: bool = False) -> int:
        """Choose an action index from the current observation and legal action mask."""
        raise NotImplementedError

    @abstractmethod
    def train(self, total_steps: int, *, seed: int | None = None) -> dict[str, float]:
        """Train the agent for total_steps environment steps and return metrics."""
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Save the agent's parameters and state to path."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path, env: ArknightsEnv) -> Self:
        """Load a saved agent from path and attach it to env."""
        raise NotImplementedError

    def on_episode_start(self, env: ArknightsEnv) -> None:  # noqa: B027
        """Hook called right after env.reset() at the start of an episode."""
        pass

    def on_step(  # noqa: B027
        self,
        obs: Obs,
        action: int,
        reward: float,
        next_obs: Obs,
        done: bool,
        info: dict[str, Any],
    ) -> None:
        """Hook called after each env.step() during an episode."""
        pass

    def on_episode_end(self, result: EpisodeResult) -> None:  # noqa: B027
        """Hook called when an episode ends with its final EpisodeResult."""
        pass

    def check_env_compatible(self, env: ArknightsEnv) -> None:
        """Raise ValueError if env has a different observation or action space."""
        if env.observation_space != self.env.observation_space:
            raise ValueError(
                f"observation space mismatch: expected {self.env.observation_space}, "
                f"got {env.observation_space}"
            )
        if env.action_space != self.env.action_space:
            raise ValueError(
                f"action space mismatch: expected {self.env.action_space}, got {env.action_space}"
            )

    def metadata(self) -> dict[str, Any]:
        """Return a dict of model, stage, squad, and environment settings."""
        return {
            "model": type(self).__name__,
            "stage": self.env.stage.id,
            "squad": list(self.env.squad),
            "num_actions": self.env.num_actions,
            "decision_interval": self.env.decision_interval,
            "ticks_per_second": self.env.ticks_per_second,
        }

    @staticmethod
    def legal_actions(action_mask: ActionMask) -> npt.NDArray[np.intp]:
        """Return a 1D array of action indices where action_mask is True."""
        mask = np.asarray(action_mask, dtype=np.bool_)
        if mask.ndim != 1:
            raise ValueError(f"action_mask must be 1D, got shape {mask.shape}")
        return np.flatnonzero(mask)

    def sample_legal(self, action_mask: ActionMask) -> int:
        """Uniformly pick one legal action index from action_mask."""
        legal = self.legal_actions(action_mask)
        if legal.size == 0:
            raise ValueError("action_mask has no legal actions")
        return int(self.rng.choice(legal))

    @staticmethod
    def validate_action(action: int, action_mask: ActionMask) -> int:
        """Return action if it is in bounds and legal in action_mask, else raise ValueError."""
        mask = np.asarray(action_mask, dtype=np.bool_)
        if mask.ndim != 1:
            raise ValueError(f"action_mask must be 1D, got shape {mask.shape}")
        if not 0 <= action < mask.shape[0]:
            raise ValueError(f"action {action} out of range [0, {mask.shape[0]})")
        if not mask[action]:
            raise ValueError(f"action {action} is masked as illegal")
        return action

    @staticmethod
    def masked_argmax(
        scores: npt.NDArray[np.floating[Any]] | Sequence[float],
        action_mask: ActionMask,
    ) -> int:
        """Return the legal action index with the highest score."""
        scores_arr = np.asarray(scores, dtype=np.float64)
        mask_arr = np.asarray(action_mask, dtype=np.bool_)
        if scores_arr.ndim != 1 or scores_arr.shape != mask_arr.shape:
            raise ValueError(
                f"scores shape {scores_arr.shape} must match 1D action_mask shape {mask_arr.shape}"
            )
        legal = np.flatnonzero(mask_arr)
        if legal.size == 0:
            raise ValueError("action_mask has no legal actions")
        return int(legal[int(np.argmax(scores_arr[legal]))])

    @staticmethod
    def masked_softmax(
        logits: npt.NDArray[np.floating[Any]] | Sequence[float],
        action_mask: ActionMask,
        *,
        temperature: float = 1.0,
    ) -> npt.NDArray[np.float64]:
        """Compute softmax probabilities over legal logits, setting illegal actions to 0."""
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        logits_arr = np.asarray(logits, dtype=np.float64)
        mask_arr = np.asarray(action_mask, dtype=np.bool_)
        if logits_arr.ndim != 1 or logits_arr.shape != mask_arr.shape:
            raise ValueError(
                f"logits shape {logits_arr.shape} must match 1D action_mask shape {mask_arr.shape}"
            )
        legal = np.flatnonzero(mask_arr)
        if legal.size == 0:
            raise ValueError("action_mask has no legal actions")
        legal_logits = logits_arr[legal]
        if np.any(np.isnan(legal_logits)):
            raise ValueError("legal logits contain NaN")
        probs = np.zeros(logits_arr.shape, dtype=np.float64)
        pos_inf = np.isposinf(legal_logits)
        if np.any(pos_inf):
            probs[legal[pos_inf]] = 1.0 / int(pos_inf.sum())
            return probs
        max_logit = float(np.max(legal_logits))
        if np.isneginf(max_logit):
            probs[legal] = 1.0 / legal.size
            return probs
        shifted = (legal_logits - max_logit) / temperature
        exp = np.exp(shifted)
        total = float(exp.sum())
        probs[legal] = exp / total if total > 0.0 else 1.0 / legal.size
        return probs

    @staticmethod
    def discounted_returns(
        rewards: Sequence[float], gamma: float = 0.99
    ) -> npt.NDArray[np.float64]:
        """Compute discounted cumulative returns from a sequence of step rewards."""
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        returns = np.zeros(len(rewards), dtype=np.float64)
        running = 0.0
        for i in range(len(rewards) - 1, -1, -1):
            running = float(rewards[i]) + gamma * running
            returns[i] = running
        return returns

    def run_episode(
        self,
        *,
        env: ArknightsEnv | None = None,
        seed: int | None = None,
        deterministic: bool = True,
        strict_mask: bool = False,
    ) -> EpisodeResult:
        """Run one episode to completion and return its EpisodeResult."""
        _, result = self._execute_episode(
            env=env,
            seed=seed,
            deterministic=deterministic,
            strict_mask=strict_mask,
            record_transitions=False,
        )
        return result

    def collect_episode(
        self,
        *,
        env: ArknightsEnv | None = None,
        seed: int | None = None,
        deterministic: bool = False,
        strict_mask: bool = False,
    ) -> tuple[list[Transition], EpisodeResult]:
        """Run one episode and return its list of Transitions along with EpisodeResult."""
        return self._execute_episode(
            env=env,
            seed=seed,
            deterministic=deterministic,
            strict_mask=strict_mask,
            record_transitions=True,
        )

    def evaluate(
        self,
        episodes: int = 10,
        *,
        env: ArknightsEnv | None = None,
        seeds: Sequence[int] | None = None,
        deterministic: bool = True,
        strict_mask: bool = False,
    ) -> EvalSummary:
        """Run multiple episodes and return averaged results in an EvalSummary."""
        if seeds is not None:
            if not seeds:
                raise ValueError("seeds must be non-empty")
            run_seeds: Sequence[int] = seeds
        else:
            if episodes < 1:
                raise ValueError("episodes must be at least 1")
            run_seeds = range(episodes)

        results = tuple(
            self.run_episode(
                env=env,
                seed=seed,
                deterministic=deterministic,
                strict_mask=strict_mask,
            )
            for seed in run_seeds
        )
        n = len(results)
        return EvalSummary(
            episodes=n,
            win_rate=sum(r.won for r in results) / n,
            mean_reward=sum(r.total_reward for r in results) / n,
            mean_steps=sum(r.steps for r in results) / n,
            mean_kills=sum(r.kills for r in results) / n,
            mean_leaks=sum(r.leaks for r in results) / n,
            mean_life_points=sum(r.life_points for r in results) / n,
            mean_operators_lost=sum(r.operators_lost for r in results) / n,
            mean_illegal_actions=sum(r.illegal_actions for r in results) / n,
            results=results,
        )

    def _execute_episode(
        self,
        *,
        env: ArknightsEnv | None,
        seed: int | None,
        deterministic: bool,
        strict_mask: bool,
        record_transitions: bool,
    ) -> tuple[list[Transition], EpisodeResult]:
        """Step through one episode, invoking hooks and optionally recording transitions."""
        if env is not None:
            self.check_env_compatible(env)
        target_env = self.env if env is None else env
        obs, info = target_env.reset(seed=seed)
        self.on_episode_start(target_env)

        transitions: list[Transition] = []
        actions: list[Action] = []
        total_reward = 0.0
        steps = 0
        illegal_actions = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            mask: ActionMask = info["action_mask"]
            action = int(self.act(obs, mask, deterministic=deterministic))
            if strict_mask:
                self.validate_action(action, mask)
            decoded = target_env.decode(action)
            next_obs, raw_reward, terminated, truncated, info = target_env.step(action)
            reward = float(raw_reward)

            total_reward += reward
            steps += 1
            if info.get("illegal_action"):
                illegal_actions += 1
            actions.append(decoded)

            if record_transitions:
                transitions.append(
                    Transition(
                        obs=obs,
                        action=action,
                        reward=reward,
                        next_obs=next_obs,
                        terminated=terminated,
                        truncated=truncated,
                        action_mask=mask,
                        next_action_mask=info["action_mask"],
                    )
                )

            self.on_step(obs, action, reward, next_obs, terminated or truncated, info)
            obs = next_obs

        game = target_env.game
        result = EpisodeResult(
            outcome=game.outcome,
            total_reward=total_reward,
            steps=steps,
            seconds=game.seconds,
            kills=game.kills,
            leaks=game.leaks,
            life_points=game.life_points,
            operators_lost=game.operators_lost,
            illegal_actions=illegal_actions,
            truncated=truncated,
            actions=tuple(actions),
        )
        self.on_episode_end(result)
        return transitions, result
