"""Policy iteration: evaluate pi exactly, then make it greedy, until it stops changing."""

from __future__ import annotations

from typing import Optional

import numpy as np

from rl_playground.algorithms.base import Planner
from rl_playground.algorithms.planning.policy_evaluation import PolicyEvaluation


class PolicyIteration(Planner):
    def __init__(self, mdp, config, pi: Optional[np.ndarray] = None):
        super().__init__(mdp, config)
        if pi is not None:
            self.pi = np.asarray(pi, dtype=np.float64)
        self.improvements = 0
        self.stable = False

    def _evaluate(self) -> float:
        """Evaluate self.pi until convergence. Return ||V_after_eval - V_before||_inf."""
        v_before = self.V.copy()
        evaluator = PolicyEvaluation(self.mdp, self.config, pi=self.pi)
        evaluator.V = self.V.copy()
        while evaluator.sweep() >= self.config.eval_tol:
            pass
        self.V = evaluator.V
        return float(np.max(np.abs(self.V - v_before)))

    def _improve(self) -> bool:
        """Make self.pi greedy with respect to self.V. Return True if it changed."""
        pi_new = np.zeros_like(self.pi)
        for state in range(self.mdp.n_states):
            if self.mdp.terminal[state]:
                pi_new[state, 0] = 1.0 
                continue

            q_values = np.zeros(self.mdp.n_actions)

            for action in range(self.mdp.n_actions):
                for next_state in range(self.mdp.n_states):
                    transition_prob = self.mdp.P[state, action, next_state]
                    reward = self.mdp.R[state, action]
                    q_values[action] += transition_prob * (reward + self.mdp.gamma * self.V[next_state])

            best_action = np.argmax(q_values)
            pi_new[state, best_action] = 1.0

        changed = not np.allclose(self.pi, pi_new)

        if changed:
            self.improvements += 1

        self.pi = pi_new
        return changed

    def sweep(self) -> float:
        """[DP-5] One evaluate-and-improve round.

        1. Evaluate: repeat [DP-1] until ||change||_inf < config.eval_tol.
        2. Improve: pi_new = greedy_policy(mdp, V) [DP-4]. Count it in ``self.improvements``
           if it differs from pi.
        3. If pi did not change, set ``self.stable`` and return 0.0, which ends the run.
        Otherwise return ||V_after_eval - V_before||_inf.

        The policy improvement theorem says each round's V^pi is at least the last, so this
        ends in finitely many rounds on a finite MDP.
        """
        v_diff = self._evaluate()

        if not self._improve():
            self.stable = True
            return 0.0
        
        return v_diff
