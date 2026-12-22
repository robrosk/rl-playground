"""Action-value learner for k-armed bandits (Sutton & Barto, Ch. 2).

Supports both sample-average updates (``alpha=None``, step size ``1 / N(a)``) and
constant step-size updates (``alpha=<float>``), plus optimistic initial values (``init_q``).
"""

from __future__ import annotations

import numpy as np

from rl_playground.algorithms.base import Learner
from rl_playground.core.types import ActionOut, Batch, Metrics
from rl_playground.policies.epsilon_greedy import EpsilonGreedy
from rl_playground.policies.greedy import greedy_action
from rl_playground.policies.schedules import Constant
from rl_playground.policies.softmax import Softmax
from rl_playground.policies.ucb import ucb_action


class BanditLearner(Learner):
    family = "off_policy"
    tabular = True

    def __init__(self, obs_space, action_space, config, seed: int = 0):
        self.config = config
        self.n_actions = action_space.n
        self.q = np.full(self.n_actions, config.init_q, dtype=np.float64)
        self.counts = np.zeros(self.n_actions, dtype=np.int64)
        self.behaviour = EpsilonGreedy(Constant(config.epsilon), self.n_actions, seed=seed)
        self.steps = 0

    def act(self, obs=0, explore: bool = True, mask=None) -> ActionOut:
        if not explore:
            return ActionOut(greedy_action(self.q, mask))
        action = self.behaviour.act(self.q, self.steps, mask)
        self.steps += 1
        return ActionOut(action)

    def update(self, batch: Batch) -> Metrics:
        """Incremental action-value update for each (action, reward) in ``batch``, in order.

        For each transition ``(a, r)``:
        1. Increment ``self.counts[a]`` by 1.
        2. Compute the step size:
           - If ``self.config.alpha is None`` (sample average): ``step_size = 1.0 / self.counts[a]``
           - Otherwise (constant step size): ``step_size = self.config.alpha``
        3. Compute the error ``err = r - self.q[a]`` (before updating ``self.q[a]``).
        4. Update ``self.q[a] += step_size * err``.

        Return ``{"td_error": mean |err|}`` across the transitions in ``batch``.
        """
        td_errors = []
        for a, r in zip(batch.actions, batch.rewards):
            self.counts[a] += 1

            if self.config.alpha is None:
                step_size = 1.0 / self.counts[a]
            else:
                step_size = self.config.alpha

            err = r - self.q[a]
            self.q[a] += step_size * err

            td_errors.append(abs(err))

        return {"td_error": np.mean(td_errors)}

    def state_dict(self) -> dict:
        return {"Q": self.q.copy(), "N": self.counts.copy()}


class UCBBanditLearner(BanditLearner):
    """k-armed bandit learner using Upper Confidence Bound (UCB) action selection.

    Reuses ``BanditLearner.update`` (sample-average or constant-alpha) and swaps in
    ``ucb_action`` for exploration.
    """

    def __init__(self, obs_space, action_space, config, seed: int = 0):
        self.config = config
        self.n_actions = action_space.n
        self.q = np.full(self.n_actions, config.init_q, dtype=np.float64)
        self.counts = np.zeros(self.n_actions, dtype=np.int64)
        self.steps = 0

    def act(self, obs=0, explore: bool = True, mask=None) -> ActionOut:
        if not explore:
            return ActionOut(greedy_action(self.q, mask))
        self.steps += 1
        action = ucb_action(self.q, self.counts, self.steps, self.config.c, mask)
        return ActionOut(action)


class GradientBanditLearner(Learner):
    """Gradient Bandit algorithm with softmax action preferences (Sutton & Barto, Sec. 2.8).

    Learns numerical preferences ``H(a)`` (not action values ``Q(a)``) and selects actions
    according to ``pi(a) = exp(H(a)) / sum_b exp(H(b))`` via ``Softmax(temperature=1.0)``.
    """

    family = "off_policy"
    tabular = True

    def __init__(self, obs_space, action_space, config, seed: int = 0):
        self.config = config
        self.n_actions = action_space.n
        self.preferences = np.zeros(self.n_actions, dtype=np.float64)
        self.counts = np.zeros(self.n_actions, dtype=np.int64)
        self.policy = Softmax(temperature=1.0, seed=seed)
        self.avg_reward = 0.0
        self.n_updates = 0
        self.steps = 0

    def act(self, obs=0, explore: bool = True, mask=None) -> ActionOut:
        if not explore:
            return ActionOut(greedy_action(self.preferences, mask))
        action = self.policy.act(self.preferences, self.steps, mask)
        self.steps += 1
        return ActionOut(action)

    def update(self, batch: Batch) -> Metrics:
        """Stochastic gradient ascent on preferences ``H`` for each ``(a, r)`` in ``batch``.

        For each transition ``(a, r)`` in order:
        1. Increment ``self.counts[a]`` and ``self.n_updates`` by 1.
        2. Update the running mean reward (including ``r``):
           ``self.avg_reward += (r - self.avg_reward) / self.n_updates``
           Set ``baseline = self.avg_reward`` if ``self.config.use_baseline`` else ``0.0``.
        3. Compute current softmax probabilities:
           ``probs = self.policy.probs(self.preferences)``
        4. Update preferences with step size ``alpha = self.config.alpha``:
           - For the chosen action ``a``: ``H[a] += alpha * (r - baseline) * (1.0 - probs[a])``
           - For all other actions ``b != a``: ``H[b] -= alpha * (r - baseline) * probs[b]``
           (Tip: ``one_hot - probs`` updates all arms in one vectorized line!)

        Return ``{"baseline": float(self.avg_reward)}``.
        """

        for a, r in zip(batch.actions, batch.rewards):
            self.counts[a] += 1
            self.n_updates += 1

            # update average reward
            self.avg_reward += (r - self.avg_reward) / self.n_updates
            baseline = self.avg_reward if self.config.use_baseline else 0.0

            # compute current softmax probabilities
            probs = self.policy.probs(self.preferences)

            # update preferences
            one_hot = np.zeros(self.n_actions, dtype=np.float64)
            one_hot[a] = 1.0
            self.preferences += self.config.alpha * (r - baseline) * (one_hot - probs)

        return {"baseline": float(self.avg_reward)}

    def state_dict(self) -> dict:
        return {
            "H": self.preferences.copy(),
            "N": self.counts.copy(),
            "baseline": float(self.avg_reward),
        }
