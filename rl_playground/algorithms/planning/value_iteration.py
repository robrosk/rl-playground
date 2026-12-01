"""Value iteration: V <- T* V, then act greedily on the result."""

from __future__ import annotations

import numpy as np

from rl_playground.algorithms.base import Planner
from rl_playground.bellman.exact import greedy_policy


class ValueIteration(Planner):
    contracts = True

    def sweep(self) -> float:
        """[DP-6] V <- optimality_backup(mdp, V). Return ||V_new - V_old||_inf.

        If the change is below eps, ||V - V*||_inf <= eps * gamma / (1 - gamma).

        RETURN: float -> delta
        """
        v_new = np.zeros_like(self.V)

        for state in range(self.mdp.n_states):
            if self.mdp.terminal[state]:
                continue
            
            best_q = -np.inf
            for action in range(self.mdp.n_actions):
                q_value = 0.0
                for next_state in range(self.mdp.n_states):
                    transition_prob = self.mdp.P[state, action, next_state]
                    reward = self.mdp.R[state, action]
                    q_value += transition_prob * (reward + self.mdp.gamma * self.V[next_state])

                best_q = max(best_q, q_value)

            v_new[state] = best_q

        delta = np.max(np.abs(v_new - self.V))
        self.V = v_new

        return float(delta)

    def policy(self) -> np.ndarray:
        return greedy_policy(self.mdp, self.V)
