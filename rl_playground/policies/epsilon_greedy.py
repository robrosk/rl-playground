from __future__ import annotations

import numpy as np

from rl_playground.policies.schedules import Schedule
from rl_playground.policies.greedy import greedy_action


class EpsilonGreedy:
    """[TAB-1] [DQN-1] Uniform random action with probability epsilon(step), else greedy.

    The schedule is keyed on env steps, not gradient steps. The old DQN decayed epsilon per
    gradient step, which made exploration depend on ``train_every``.
    """

    def __init__(self, schedule: Schedule, n_actions: int, seed: int = 0):
        self.schedule = schedule
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def probs(self, q_row, step: int, mask=None) -> np.ndarray:
        """
        pi(. | s): epsilon / A on every action, plus 1 - epsilon on the greedy one. Shape [A].
        Expected SARSA needs this.

        [MASK-5] With ``mask`` (bool [A]), A is the number of legal actions: epsilon / A_legal
        on each legal action, 1 - epsilon more on the greedy legal one, and 0 on illegal ones.
        """
        p = np.zeros(self.n_actions, dtype=float)

        legal_actions = np.arange(self.n_actions) if mask is None else np.flatnonzero(mask)
        n_legal_actions = len(legal_actions)

        epsilon = self.schedule.value(step)

        if n_legal_actions == 0:
            return p

        p[legal_actions] = epsilon / n_legal_actions

        greedy_index = greedy_action(q_row, mask)
        p[greedy_index] += 1 - epsilon

        return p

    def act(self, q_row, step: int, mask=None) -> int:
        """A draw from ``probs``. Never returns an illegal action when given a mask."""
        p = self.probs(q_row, step, mask)
        return int(self.rng.choice(self.n_actions, p=p))
