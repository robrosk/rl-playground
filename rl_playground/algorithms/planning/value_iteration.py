"""Value iteration: V <- T* V, then act greedily on the result."""

from __future__ import annotations

import numpy as np

from rl_playground.algorithms.base import Planner
from rl_playground.bellman.exact import greedy_policy


class ValueIteration(Planner):
    contracts = True

    def sweep(self) -> float:
        """[DP-6] Perform one synchronous Value Iteration backup: V <- T* V.

        Value iteration turns the Bellman optimality equation directly into an update rule,
        effectively truncating policy evaluation to a single sweep before taking a greedy max:

            V_{k+1}(s) = max_a [ R(s, a) + gamma * sum_{s'} P(s' | s, a) V_k(s') ]

        Each sweep propagates reward information one step further backward from goal states.
        Because T* is a gamma-contraction in the sup norm, repeated sweeps converge to the
        unique optimal value function V*.

        Returns:
            delta = ||V_new - V_old||_inf. Stopping when delta < eps guarantees
            ||V - V*||_inf <= eps * gamma / (1 - gamma).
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
        """Extract the greedy policy pi(s) = argmax_a Q(s, a) from the current value table V."""
        return greedy_policy(self.mdp, self.V)
