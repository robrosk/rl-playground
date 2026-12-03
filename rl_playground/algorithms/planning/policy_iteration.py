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
        """Run iterative Policy Evaluation on the current policy self.pi until convergence.

        Warm-starts from the current self.V (which speeds up later rounds because V^pi
        usually changes little between consecutive policies) and sweeps until the largest
        state change falls below ``self.config.eval_tol``.

        Returns:
            ||V_after_eval - V_before||_inf across this evaluation phase.
        """
        v_before = self.V.copy()
        evaluator = PolicyEvaluation(self.mdp, self.config, pi=self.pi)
        evaluator.V = self.V.copy()
        while evaluator.sweep() >= self.config.eval_tol:
            pass
        self.V = evaluator.V
        return float(np.max(np.abs(self.V - v_before)))

    def _improve(self) -> bool:
        """Run one Policy Improvement step: make self.pi greedy with respect to self.V.

        For each non-terminal state, computes Q(s, a) for every action using the current
        value function and picks the maximizing action (ties go to the lowest index). By the
        Policy Improvement Theorem, acting greedily with respect to V^pi produces a policy
        that is at least as good as pi in every state, and strictly better unless pi is
        already optimal.

        Returns:
            True if the policy changed in any state (incrementing ``self.improvements``),
            False if the policy is already greedy and therefore optimal.
        """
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
        """[DP-5] Perform one Policy Iteration round: Policy Evaluation then Policy Improvement.

        Policy iteration alternates between two steps until the policy stops changing:
          1. Evaluate [DP-1]: compute V^pi for the current policy until ||delta||_inf < eval_tol.
          2. Improve [DP-4]: replace pi with the greedy policy for V^pi.

        Each improvement is guaranteed to be strictly better until convergence. Because a
        finite MDP has only finitely many deterministic policies, this process terminates in
        a finite (often very small) number of rounds at an optimal policy pi* and V*.

        Returns:
            0.0 once the policy is stable (setting ``self.stable = True`` to stop the runner);
            otherwise ||V_after_eval - V_before||_inf.
        """
        v_diff = self._evaluate()

        if not self._improve():
            self.stable = True
            return 0.0
        
        return v_diff
