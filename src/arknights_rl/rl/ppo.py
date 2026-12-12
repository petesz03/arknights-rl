from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import torch
from gymnasium import spaces
from torch import Tensor, nn

from arknights_rl.env import Action, ArknightsEnv
from arknights_rl.rl.spec import ActionMask, EpisodeResult, Obs, RLSpec

MASK_LOGIT_FILL = -1e8


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _init_orthogonal(layer: nn.Module, gain: float) -> None:
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


def _masked_distribution(logits: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    if not bool(torch.all(mask.any(dim=-1))):
        raise ValueError("action_mask has no legal actions")
    neg_inf = torch.tensor(float("-inf"), device=logits.device, dtype=logits.dtype)
    legal_max = torch.where(mask, logits, neg_inf).max(dim=-1, keepdim=True).values
    shifted = torch.where(mask, logits - legal_max, torch.full_like(logits, MASK_LOGIT_FILL))
    log_probs = torch.log_softmax(shifted, dim=-1)
    probs = torch.softmax(shifted, dim=-1)
    safe_probs = probs.masked_fill(~mask, 0.0)
    safe_log_probs = log_probs.masked_fill(~mask, 0.0)
    entropy = -(safe_probs * safe_log_probs).sum(dim=-1)
    return safe_probs, log_probs, entropy


class _ActorCritic(nn.Module):
    def __init__(
        self,
        grid_shape: tuple[int, int, int],
        cards_size: int,
        globals_size: int,
        num_actions: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        channels, height, width = grid_shape
        self.grid_encoder = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.vec_encoder = nn.Sequential(
            nn.Linear(cards_size + globals_size, 64),
            nn.ReLU(),
        )
        trunk_in = 16 * height * width + 64
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

        sqrt2 = math.sqrt(2.0)
        for module in (self.grid_encoder, self.vec_encoder, self.trunk):
            for layer in module:
                _init_orthogonal(layer, sqrt2)
        _init_orthogonal(self.policy_head, 0.01)
        _init_orthogonal(self.value_head, 1.0)

    def forward(self, grid: Tensor, cards: Tensor, globals_: Tensor) -> tuple[Tensor, Tensor]:
        grid_feat = self.grid_encoder(grid)
        vec = torch.cat([cards.flatten(start_dim=1), globals_], dim=-1)
        vec_feat = self.vec_encoder(vec)
        hidden = self.trunk(torch.cat([grid_feat, vec_feat], dim=-1))
        logits = self.policy_head(hidden)
        value = self.value_head(hidden).squeeze(-1)
        return logits, value


def _env_shapes(env: ArknightsEnv) -> tuple[tuple[int, int, int], tuple[int, int], tuple[int]]:
    obs_space = env.observation_space
    assert isinstance(obs_space, spaces.Dict)
    grid_space = obs_space["grid"]
    cards_space = obs_space["cards"]
    globals_space = obs_space["globals"]
    assert grid_space.shape is not None and len(grid_space.shape) == 3
    assert cards_space.shape is not None and len(cards_space.shape) == 2
    assert globals_space.shape is not None and len(globals_space.shape) == 1
    return (
        (grid_space.shape[0], grid_space.shape[1], grid_space.shape[2]),
        (cards_space.shape[0], cards_space.shape[1]),
        (globals_space.shape[0],),
    )


def _env_signature(env: ArknightsEnv) -> dict[str, Any]:
    grid_shape, cards_shape, globals_shape = _env_shapes(env)
    return {
        "grid": list(grid_shape),
        "cards": list(cards_shape),
        "globals": list(globals_shape),
        "num_actions": env.num_actions,
        "stage": env.stage.id,
        "squad": list(env.squad),
        "tiles": [list(tile) for tile in env.tiles],
        "decision_interval": env.decision_interval,
        "ticks_per_second": env.ticks_per_second,
        "max_seconds": env.max_seconds,
        "reward_weights": dict(env.reward_weights),
        "illegal_action_penalty": env.illegal_action_penalty,
    }


class MaskablePPO(RLSpec):
    def __init__(
        self,
        env: ArknightsEnv,
        *,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        n_steps: int = 1024,
        batch_size: int = 64,
        n_epochs: int = 4,
        hidden_dim: int = 256,
        device: str = "auto",
        seed: int | None = None,
    ) -> None:
        super().__init__(env, seed=seed)
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        if not 0.0 <= gae_lambda <= 1.0:
            raise ValueError(f"gae_lambda must be in [0, 1], got {gae_lambda}")
        if clip_range <= 0:
            raise ValueError(f"clip_range must be positive, got {clip_range}")
        if ent_coef < 0 or vf_coef < 0:
            raise ValueError("ent_coef and vf_coef must be non-negative")
        if max_grad_norm <= 0:
            raise ValueError(f"max_grad_norm must be positive, got {max_grad_norm}")
        if n_steps < 1 or batch_size < 1 or n_epochs < 1 or hidden_dim < 1:
            raise ValueError("n_steps, batch_size, n_epochs, and hidden_dim must be at least 1")

        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.hidden_dim = hidden_dim
        self._seed = seed
        self.device = _resolve_device(device)

        if seed is not None:
            torch.manual_seed(seed)

        self._grid_shape, self._cards_shape, self._globals_shape = _env_shapes(env)
        self.network = _ActorCritic(
            grid_shape=self._grid_shape,
            cards_size=self._cards_shape[0] * self._cards_shape[1],
            globals_size=self._globals_shape[0],
            num_actions=env.num_actions,
            hidden_dim=hidden_dim,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate, eps=1e-5)

    def _obs_to_tensors(self, obs: Obs) -> tuple[Tensor, Tensor, Tensor]:
        grid = torch.as_tensor(obs["grid"], dtype=torch.float32, device=self.device).unsqueeze(0)
        cards = torch.as_tensor(obs["cards"], dtype=torch.float32, device=self.device).unsqueeze(0)
        globals_ = torch.as_tensor(
            obs["globals"], dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        return grid, cards, globals_

    def _step_policy(
        self, obs: Obs, action_mask: ActionMask, *, deterministic: bool
    ) -> tuple[int, float, float]:
        mask_arr = np.asarray(action_mask, dtype=np.bool_)
        if mask_arr.ndim != 1 or mask_arr.shape[0] != self.env.num_actions:
            raise ValueError(
                f"action_mask must have shape ({self.env.num_actions},), got {mask_arr.shape}"
            )
        if not np.any(mask_arr):
            raise ValueError("action_mask has no legal actions")

        with torch.no_grad():
            grid, cards, globals_ = self._obs_to_tensors(obs)
            logits, value = self.network(grid, cards, globals_)
            mask_t = torch.as_tensor(mask_arr, dtype=torch.bool, device=self.device).unsqueeze(0)
            probs, log_probs, _ = _masked_distribution(logits, mask_t)
            if deterministic:
                logits_np = logits.squeeze(0).detach().cpu().numpy()
                action = self.masked_argmax(logits_np, mask_arr)
            else:
                probs_np = probs.squeeze(0).detach().cpu().numpy().astype(np.float64)
                probs_np = np.where(mask_arr, probs_np, 0.0)
                total = float(probs_np.sum())
                if total > 0.0:
                    probs_np /= total
                    action = int(self.rng.choice(self.env.num_actions, p=probs_np))
                else:
                    action = self.sample_legal(mask_arr)
            log_prob = float(log_probs[0, action].item())
            val = float(value.item())
        return action, log_prob, val

    def _predict_value(self, obs: Obs) -> float:
        with torch.no_grad():
            grid, cards, globals_ = self._obs_to_tensors(obs)
            _, value = self.network(grid, cards, globals_)
        return float(value.item())

    def act(self, obs: Obs, action_mask: ActionMask, *, deterministic: bool = False) -> int:
        action, _, _ = self._step_policy(obs, action_mask, deterministic=deterministic)
        return action

    def train(self, total_steps: int, *, seed: int | None = None) -> dict[str, float]:
        if total_steps < 0:
            raise ValueError(f"total_steps must be non-negative, got {total_steps}")
        if seed is not None:
            self._seed = seed
            self.rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
        if total_steps == 0:
            return {
                "steps": 0.0,
                "episodes": 0.0,
                "updates": 0.0,
                "win_rate": 0.0,
                "mean_reward": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
            }

        obs, info = self.env.reset(seed=int(self.rng.integers(2**31 - 1)))
        self.on_episode_start(self.env)

        steps_done = 0
        episodes = 0
        wins = 0
        updates = 0
        completed_rewards: list[float] = []
        episode_reward = 0.0
        episode_steps = 0
        illegal_actions = 0
        episode_actions: list[Action] = []
        last_losses = (0.0, 0.0, 0.0)

        while steps_done < total_steps:
            rollout_len = min(self.n_steps, total_steps - steps_done)
            buf_grid = np.zeros((rollout_len, *self._grid_shape), dtype=np.float32)
            buf_cards = np.zeros((rollout_len, *self._cards_shape), dtype=np.float32)
            buf_globals = np.zeros((rollout_len, *self._globals_shape), dtype=np.float32)
            buf_masks = np.zeros((rollout_len, self.env.num_actions), dtype=np.bool_)
            buf_actions = np.zeros(rollout_len, dtype=np.int64)
            buf_log_probs = np.zeros(rollout_len, dtype=np.float32)
            buf_values = np.zeros(rollout_len, dtype=np.float32)
            buf_rewards = np.zeros(rollout_len, dtype=np.float32)
            buf_next_values = np.zeros(rollout_len, dtype=np.float32)
            buf_continues = np.zeros(rollout_len, dtype=np.float32)

            self.network.eval()
            for t in range(rollout_len):
                mask: ActionMask = info["action_mask"]
                action, log_prob, value = self._step_policy(obs, mask, deterministic=False)
                decoded = self.env.decode(action)
                next_obs, raw_reward, terminated, truncated, next_info = self.env.step(action)
                reward = float(raw_reward)
                done = terminated or truncated

                buf_grid[t] = obs["grid"]
                buf_cards[t] = obs["cards"]
                buf_globals[t] = obs["globals"]
                buf_masks[t] = mask
                buf_actions[t] = action
                buf_log_probs[t] = log_prob
                buf_values[t] = value
                buf_rewards[t] = reward

                episode_reward += reward
                episode_steps += 1
                if next_info.get("illegal_action"):
                    illegal_actions += 1
                episode_actions.append(decoded)
                self.on_step(obs, action, reward, next_obs, done, next_info)
                steps_done += 1

                if done:
                    buf_continues[t] = 0.0
                    # Bootstrap truncated episodes while still breaking GAE across the reset.
                    buf_next_values[t] = 0.0 if terminated else self._predict_value(next_obs)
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
                    if steps_done < total_steps:
                        obs, info = self.env.reset(seed=int(self.rng.integers(2**31 - 1)))
                        self.on_episode_start(self.env)
                    else:
                        obs, info = next_obs, next_info
                else:
                    buf_continues[t] = 1.0
                    obs, info = next_obs, next_info

            for t in range(rollout_len - 1):
                if buf_continues[t] > 0.0:
                    buf_next_values[t] = buf_values[t + 1]
            if buf_continues[rollout_len - 1] > 0.0:
                buf_next_values[rollout_len - 1] = self._predict_value(obs)

            advantages = self._compute_gae(
                buf_rewards, buf_values, buf_next_values, buf_continues
            )
            returns = advantages + buf_values

            last_losses = self._update(
                buf_grid,
                buf_cards,
                buf_globals,
                buf_masks,
                buf_actions,
                buf_log_probs,
                advantages,
                returns,
            )
            updates += 1

        self.network.eval()
        return {
            "steps": float(total_steps),
            "episodes": float(episodes),
            "updates": float(updates),
            "win_rate": wins / episodes if episodes else 0.0,
            "mean_reward": sum(completed_rewards) / episodes if episodes else 0.0,
            "policy_loss": last_losses[0],
            "value_loss": last_losses[1],
            "entropy": last_losses[2],
        }

    def _compute_gae(
        self,
        rewards: npt.NDArray[np.float32],
        values: npt.NDArray[np.float32],
        next_values: npt.NDArray[np.float32],
        continues: npt.NDArray[np.float32],
    ) -> npt.NDArray[np.float32]:
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            delta = float(rewards[t]) + self.gamma * float(next_values[t]) - float(values[t])
            gae = delta + self.gamma * self.gae_lambda * float(continues[t]) * gae
            advantages[t] = gae
        return advantages

    def _update(
        self,
        grids: npt.NDArray[np.float32],
        cards: npt.NDArray[np.float32],
        globals_: npt.NDArray[np.float32],
        masks: npt.NDArray[np.bool_],
        actions: npt.NDArray[np.int64],
        old_log_probs: npt.NDArray[np.float32],
        advantages: npt.NDArray[np.float32],
        returns: npt.NDArray[np.float32],
    ) -> tuple[float, float, float]:
        self.network.train()
        grid_t = torch.as_tensor(grids, dtype=torch.float32, device=self.device)
        cards_t = torch.as_tensor(cards, dtype=torch.float32, device=self.device)
        globals_t = torch.as_tensor(globals_, dtype=torch.float32, device=self.device)
        masks_t = torch.as_tensor(masks, dtype=torch.bool, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        old_lp_t = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        n = len(actions)
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []

        for _ in range(self.n_epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)

                logits, values = self.network(grid_t[idx_t], cards_t[idx_t], globals_t[idx_t])
                _, log_probs, entropy = _masked_distribution(logits, masks_t[idx_t])
                new_lp = log_probs.gather(-1, actions_t[idx_t].unsqueeze(-1)).squeeze(-1)

                mb_adv = adv_t[idx_t]
                if mb_adv.numel() > 1:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)

                ratio = torch.exp(new_lp - old_lp_t[idx_t])
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(values, ret_t[idx_t])
                entropy_mean = entropy.mean()
                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy_mean

                self.optimizer.zero_grad()
                torch.autograd.backward(loss)
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_mean.item()))

        return (
            float(np.mean(policy_losses)),
            float(np.mean(value_losses)),
            float(np.mean(entropies)),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "config": {
                "learning_rate": self.learning_rate,
                "gamma": self.gamma,
                "gae_lambda": self.gae_lambda,
                "clip_range": self.clip_range,
                "ent_coef": self.ent_coef,
                "vf_coef": self.vf_coef,
                "max_grad_norm": self.max_grad_norm,
                "n_steps": self.n_steps,
                "batch_size": self.batch_size,
                "n_epochs": self.n_epochs,
                "hidden_dim": self.hidden_dim,
                "seed": self._seed,
            },
            "env": _env_signature(self.env),
            "model_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "rng_state": self.rng.bit_generator.state,
            "metadata": self.metadata(),
        }
        torch.save(payload, target)

    @classmethod
    def load(cls, path: str | Path, env: ArknightsEnv, *, device: str = "auto") -> Self:
        data: dict[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=True)
        saved = data["env"]
        expected = _env_signature(env)
        # Action indices decode through stage tiles and squad order; matching shapes is not enough.
        mismatched = [key for key in expected if saved.get(key) != expected[key]]
        if mismatched:
            details = "; ".join(
                "deploy tiles differ"
                if key == "tiles"
                else f"{key}: checkpoint={saved.get(key)!r}, env={expected[key]!r}"
                for key in mismatched
            )
            raise ValueError(f"environment mismatch: {details}")

        cfg = data["config"]
        agent = cls(
            env,
            learning_rate=float(cfg["learning_rate"]),
            gamma=float(cfg["gamma"]),
            gae_lambda=float(cfg["gae_lambda"]),
            clip_range=float(cfg["clip_range"]),
            ent_coef=float(cfg["ent_coef"]),
            vf_coef=float(cfg["vf_coef"]),
            max_grad_norm=float(cfg["max_grad_norm"]),
            n_steps=int(cfg["n_steps"]),
            batch_size=int(cfg["batch_size"]),
            n_epochs=int(cfg["n_epochs"]),
            hidden_dim=int(cfg["hidden_dim"]),
            device=device,
            seed=cfg["seed"],
        )
        agent.network.load_state_dict(data["model_state_dict"])
        agent.optimizer.load_state_dict(data["optimizer_state_dict"])
        rng_state = data.get("rng_state")
        if rng_state is not None:
            agent.rng.bit_generator.state = rng_state
        agent.network.eval()
        return agent
