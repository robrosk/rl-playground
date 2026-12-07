from __future__ import annotations

import numpy as np

from rl_playground.policies.greedy import greedy_action


def ucb_action(q_row, counts, t: int, c: float, mask=None) -> int:
    """Upper Confidence Bound action selection (Sutton & Barto, Eq. 2.10).

    Selects::

        argmax_a [ Q(a) + c * sqrt(ln(t) / N(a)) ]

    Rules:
    - Any legal action with ``counts[a] == 0`` is treated as having value ``+inf``
      (always tried before already-visited actions), with ties broken to the lowest index.
    - ``t`` is the 1-indexed step count (``t >= 1``).
    - With ``mask`` (bool ``[A]``), only legal actions are considered (illegal actions are
      never selected, even if their count is 0).
    - Ties among equal UCB scores go to the lowest legal index (same as ``greedy_action``).
    """

    ucb_values = np.full_like(q_row, np.inf, dtype=np.float64)
    visited = counts > 0

    ucb_values[visited] = q_row[visited] + c * np.sqrt(np.log(t) / counts[visited])
    return greedy_action(ucb_values, mask)
