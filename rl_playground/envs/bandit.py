"""Configurable k-armed bandit environment (Sutton & Barto, Ch. 2).

State is always 0 (``Discrete(1)``); actions are arms ``0 .. k-1`` (``Discrete(k)``).
Rewards can be configured three ways:

1. Default 10-armed Gaussian testbed: ``KArmedBandit(k=10)`` draws true arm means
   ``q*(a) ~ N(mean_loc, mean_scale^2)`` on ``reset()`` and returns ``N(q*(a), stds^2)``.
2. Explicit arm means & noise: ``KArmedBandit(means=[0.2, 1.5, -0.5], stds=0.5)`` or
   per-arm stds ``stds=[0.1, 1.0, 0.5]`` (use ``stds=0.0`` for deterministic rewards).
3. Custom per-arm reward callables: ``KArmedBandit(arms=[fn0, fn1, ...], means=[m0, m1, ...])``
   where each ``fn(rng) -> float`` samples a reward for that arm.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np

from rl_playground.core.types import StepResult
from rl_playground.envs.base import Discrete

ArmSampler = Callable[[np.random.Generator], float]


def bernoulli_arm(p: float, reward: float = 1.0) -> ArmSampler:
    """Convenience arm sampler returning ``reward`` with probability ``p``, else 0.0."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}")
    return lambda rng: reward if rng.random() < p else 0.0


class KArmedBandit:
    """Single-state k-armed bandit implementing the ``Env`` protocol."""

    def __init__(
        self,
        k: Optional[int] = None,
        means: Optional[Sequence[float]] = None,
        stds: Union[float, Sequence[float]] = 1.0,
        arms: Optional[Sequence[ArmSampler]] = None,
        mean_loc: float = 0.0,
        mean_scale: float = 1.0,
    ):
        if arms is not None:
            self._arms = tuple(arms)
            inferred_k = len(self._arms)
            if k is not None and k != inferred_k:
                raise ValueError(f"k={k} does not match len(arms)={inferred_k}")
            if means is not None and len(means) != inferred_k:
                raise ValueError(f"len(means)={len(means)} does not match len(arms)={inferred_k}")
            k = inferred_k
        else:
            self._arms = None
            if means is not None:
                inferred_k = len(means)
                if k is not None and k != inferred_k:
                    raise ValueError(f"k={k} does not match len(means)={inferred_k}")
                k = inferred_k
            elif k is None:
                k = 10

        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")

        self.k = k
        self.observation_space = Discrete(1)
        self.action_space = Discrete(k)
        self._fixed_means = None if means is None else np.asarray(means, dtype=np.float64)
        self._mean_loc = float(mean_loc)
        self._mean_scale = float(mean_scale)

        stds_arr = np.broadcast_to(np.asarray(stds, dtype=np.float64), (k,)).copy()
        if np.any(stds_arr < 0):
            raise ValueError("stds must be non-negative")
        self.stds = stds_arr

        self.rng = np.random.default_rng(0)
        self.means: Optional[np.ndarray] = None
        self.optimal_action: Optional[int] = None
        self.reset(seed=0)

    def reset(self, seed: Optional[int] = None) -> Tuple[int, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if self._fixed_means is not None:
            self.means = self._fixed_means.copy()
        elif self._arms is None:
            self.means = self.rng.normal(self._mean_loc, self._mean_scale, size=self.k)
        else:
            self.means = None

        self.optimal_action = None if self.means is None else int(np.argmax(self.means))
        info = {"optimal_action": self.optimal_action}
        if self.means is not None:
            info["means"] = self.means.copy()
        return 0, info

    def step(self, action: int) -> StepResult:
        action = int(action)
        if not 0 <= action < self.k:
            raise ValueError(f"action {action} out of range [0, {self.k})")

        if self._arms is not None:
            reward = float(self._arms[action](self.rng))
        else:
            assert self.means is not None
            std = self.stds[action]
            reward = float(self.means[action] if std == 0.0 else self.rng.normal(self.means[action], std))

        info = {
            "optimal_action": self.optimal_action,
            "is_optimal": None if self.optimal_action is None else bool(action == self.optimal_action),
        }
        return StepResult(obs=0, reward=reward, terminated=False, truncated=False, info=info)


class NonStationaryBandit(KArmedBandit):
    """k-armed bandit whose true arm means take an independent Gaussian random walk each step.

    Follows Sutton & Barto (Ex. 2.5): all arms start equal (``mean_scale=0.0`` by default) and
    after every step ``q*(a) <- q*(a) + N(0, drift_std^2)``, updating ``optimal_action``.
    """

    def __init__(
        self,
        k: Optional[int] = None,
        means: Optional[Sequence[float]] = None,
        stds: Union[float, Sequence[float]] = 1.0,
        drift_std: float = 0.01,
        mean_loc: float = 0.0,
        mean_scale: float = 0.0,
    ):
        if drift_std < 0:
            raise ValueError(f"drift_std must be non-negative, got {drift_std}")
        self.drift_std = float(drift_std)
        super().__init__(k=k, means=means, stds=stds, mean_loc=mean_loc, mean_scale=mean_scale)

    def step(self, action: int) -> StepResult:
        res = super().step(action)
        if self.drift_std > 0.0 and self.means is not None:
            self.means += self.rng.normal(0.0, self.drift_std, size=self.k)
            self.optimal_action = int(np.argmax(self.means))
        return res
