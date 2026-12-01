"""Iterative policy evaluation: V <- T^pi V until it stops changing. See docs/planning.md."""

from __future__ import annotations

from typing import Optional

import numpy as np

from rl_playground.algorithms.base import Planner


class PolicyEvaluation(Planner):
    contracts = True

    def __init__(self, mdp, config, pi: Optional[np.ndarray] = None):
        super().__init__(mdp, config)
        if pi is not None:
            self.pi = np.asarray(pi, dtype=np.float64)

    def sweep(self) -> float:
        """[DP-2] V <- expectation_backup(mdp, V, pi) (synchronous: compute all of the new V
        from the old one). Return ||V_new - V_old||_inf. Converges to V^pi."""


        v_new = np.zeros_like(self.V)

        for state in range(self.mdp.n_states):
            if self.mdp.terminal[state]:
                continue
            
            cumulative_q = 0.0
            for action in range(self.mdp.n_actions):
                q_value = 0.0
                for next_state in range(self.mdp.n_states):
                    transition_prob = self.mdp.P[state, action, next_state]
                    reward = self.mdp.R[state, action]
                    q_value += transition_prob * (reward + self.mdp.gamma * self.V[next_state])

                cumulative_q += self.pi[state, action] * q_value

            v_new[state] = cumulative_q

        delta = np.max(np.abs(v_new - self.V))
        self.V = v_new

        return float(delta)
