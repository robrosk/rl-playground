"""Quick scratch script to inspect EpsilonGreedy.act on random Q-values."""

import numpy as np

from rl_playground.policies import Constant, EpsilonGreedy


def main() -> None:
    rng = np.random.default_rng(42)
    n_actions = 4
    policy = EpsilonGreedy(Constant(0.2), n_actions=n_actions, seed=0)

    print("=== Unmasked ===")
    for step in range(5):
        q_row = rng.normal(size=n_actions)
        action = policy.act(q_row, step=step)
        print(f"step={step}  q={np.round(q_row, 2)}  -> action={action}")

    print("\n=== Masked (actions 1 and 2 legal) ===")
    mask = np.array([False, True, True, False])
    for step in range(5):
        q_row = rng.normal(size=n_actions)
        action = policy.act(q_row, step=step, mask=mask)
        print(f"step={step}  q={np.round(q_row, 2)}  mask={mask.astype(int).tolist()}  -> action={action}")


if __name__ == "__main__":
    main()
