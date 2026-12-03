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
        """[DP-2] Perform one synchronous Policy Evaluation backup: V <- T^pi V.

        Iterative policy evaluation solves the *prediction* problem: given a fixed policy pi,
        estimate its state-value function V^pi by repeatedly applying the Bellman expectation
        equation across every state (a "full backup" using the known model P and R):

            V_{k+1}(s) = sum_a pi(a | s) [ R(s, a) + gamma * sum_{s'} P(s' | s, a) V_k(s') ]

        All new values are computed from the previous sweep's V_k (two-array / synchronous
        update), with terminal states fixed at 0. Because T^pi is a gamma-contraction,
        repeating sweeps converges to the unique fixed point V^pi.

        Returns:
            delta = ||V_new - V_old||_inf, the largest single-state change on this sweep.
        """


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
