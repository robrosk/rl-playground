"""Compare greedy (epsilon=0), epsilon-greedy, and UCB bandit learners.

Examples:
    # Default 10-armed Gaussian testbed (Sutton & Barto Fig. 2.2)
    .venv/bin/python scripts/compare_bandits.py

    # Compare epsilon-greedy against UCB (Sutton & Barto Fig. 2.4)
    .venv/bin/python scripts/compare_bandits.py --epsilons 0 0.1 --ucb 2.0

    # Custom arms, noise, and constant step size
    .venv/bin/python scripts/compare_bandits.py --means 0.2 1.5 -0.5 0.8 --stds 0.5 --alpha 0.1
    .venv/bin/python scripts/compare_bandits.py --epsilons 0 0.01 0.1 --ucb 2.0 --plot bandit_comparison.png
"""

from __future__ import annotations

import argparse
from typing import Callable, Optional, Sequence

import numpy as np

from rl_playground.algorithms.tabular.bandit import BanditLearner, GradientBanditLearner, UCBBanditLearner
from rl_playground.core.config import BanditConfig, GradientBanditConfig, UCBBanditConfig
from rl_playground.core.types import Batch, Transition
from rl_playground.envs.bandit import KArmedBandit, NonStationaryBandit


def _build_agents(
    epsilons: Sequence[float],
    ucb_cs: Sequence[float],
    grad_alphas: Sequence[float],
    *,
    alpha: Optional[float],
    init_q: float,
    use_baseline: bool,
) -> list[tuple[str, Callable]]:
    agents: list[tuple[str, Callable]] = []
    for eps in epsilons:
        label = "greedy (eps=0)" if eps == 0.0 else f"eps={eps:g}"
        cfg = BanditConfig(epsilon=eps, alpha=alpha, init_q=init_q)
        agents.append((label, lambda o, a, seed, c=cfg: BanditLearner(o, a, c, seed=seed)))
    for c_val in ucb_cs:
        label = f"UCB (c={c_val:g})"
        cfg = UCBBanditConfig(c=c_val, alpha=alpha, init_q=init_q)
        agents.append((label, lambda o, a, seed, c=cfg: UCBBanditLearner(o, a, c, seed=seed)))
    for g_alpha in grad_alphas:
        suffix = "" if use_baseline else ", no-base"
        label = f"Grad (α={g_alpha:g}{suffix})"
        cfg = GradientBanditConfig(alpha=g_alpha, use_baseline=use_baseline)
        agents.append((label, lambda o, a, seed, c=cfg: GradientBanditLearner(o, a, c, seed=seed)))
    return agents


def run_experiment(
    epsilons: Sequence[float],
    *,
    ucb_cs: Sequence[float] = (),
    grad_alphas: Sequence[float] = (),
    k: int = 10,
    means: Optional[Sequence[float]] = None,
    stds: Sequence[float] | float = 1.0,
    drift: float = 0.0,
    alpha: Optional[float] = None,
    init_q: float = 0.0,
    use_baseline: bool = True,
    steps: int = 1000,
    runs: int = 200,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run ``runs`` independent bandit tasks for each agent and average reward & % optimal."""
    agents = _build_agents(
        epsilons, ucb_cs, grad_alphas, alpha=alpha, init_q=init_q, use_baseline=use_baseline
    )
    avg_rewards = {label: np.zeros(steps, dtype=np.float64) for label, _ in agents}
    pct_optimal = {label: np.zeros(steps, dtype=np.float64) for label, _ in agents}

    env_k = len(means) if means is not None else k

    for run_idx in range(runs):
        run_seed = seed + run_idx
        for label, make_learner in agents:
            # Give every agent the same bandit problem (run_seed) for a fair comparison
            if drift > 0.0:
                env = NonStationaryBandit(k=env_k, means=means, stds=stds, drift_std=drift)
            else:
                env = KArmedBandit(k=env_k, means=means, stds=stds)
            obs, _ = env.reset(seed=run_seed)
            learner = make_learner(env.observation_space, env.action_space, run_seed)

            rewards = np.empty(steps, dtype=np.float64)
            optimal = np.empty(steps, dtype=np.float64)

            for t in range(steps):
                action = learner.act(obs, explore=True).action
                res = env.step(action)
                batch = Batch.from_transitions([Transition(obs, action, res.reward, res.obs, False, False)])
                learner.update(batch)

                rewards[t] = res.reward
                optimal[t] = 1.0 if res.info["is_optimal"] else 0.0
                obs = res.obs

            avg_rewards[label] += rewards
            pct_optimal[label] += optimal

    for label in avg_rewards:
        avg_rewards[label] /= runs
        pct_optimal[label] = 100.0 * (pct_optimal[label] / runs)

    return avg_rewards, pct_optimal


def print_summary(
    avg_rewards: dict[str, np.ndarray],
    pct_optimal: dict[str, np.ndarray],
    steps: int,
) -> None:
    checkpoints = sorted({1, steps // 10, steps // 4, steps // 2, steps} - {0})
    width = max(len("agent"), *(len(label) for label in avg_rewards))
    header = f"{'agent':>{width}} | " + " | ".join(f"t={t:<5}" for t in checkpoints)

    print("\nAverage reward:")
    print(header)
    print("-" * len(header))
    for label, rewards in avg_rewards.items():
        vals = " | ".join(f"{rewards[t - 1]:>7.3f}" for t in checkpoints)
        print(f"{label:>{width}} | {vals}")

    print("\n% Optimal action:")
    print(header)
    print("-" * len(header))
    for label, optimal in pct_optimal.items():
        vals = " | ".join(f"{optimal[t - 1]:>6.1f}%" for t in checkpoints)
        print(f"{label:>{width}} | {vals}")


def maybe_plot(
    path: str,
    avg_rewards: dict[str, np.ndarray],
    pct_optimal: dict[str, np.ndarray],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib is not installed; skipping plot. Install it or inspect the table above.")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for label in avg_rewards:
        ax1.plot(avg_rewards[label], label=label)
        ax2.plot(pct_optimal[label], label=label)

    ax1.set_ylabel("Average reward")
    ax1.legend()
    ax2.set_ylabel("% Optimal action")
    ax2.set_xlabel("Steps")
    ax2.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"\nSaved plot to {path}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epsilons", type=float, nargs="*", default=[0.0, 0.01, 0.1])
    parser.add_argument("--ucb", type=float, nargs="*", default=[], metavar="C", help="UCB c values to compare")
    parser.add_argument("--grad", type=float, nargs="*", default=[], metavar="ALPHA", help="Gradient Bandit alphas")
    parser.add_argument("--no-baseline", action="store_true", help="disable reward baseline for Gradient Bandit")
    parser.add_argument("--k", type=int, default=10, help="number of arms (ignored if --means is set)")
    parser.add_argument("--means", type=float, nargs="+", default=None, help="explicit true arm means")
    parser.add_argument("--stds", type=float, nargs="+", default=[1.0], help="scalar or per-arm reward std")
    parser.add_argument("--drift", type=float, default=0.0, help="per-step random-walk std (>0 = non-stationary)")
    parser.add_argument("--alpha", type=float, default=None, help="constant step size (omit for 1/N(a))")
    parser.add_argument("--init-q", type=float, default=0.0, help="initial Q(a) estimate")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", type=str, default=None, help="optional output PNG path (needs matplotlib)")
    args = parser.parse_args(argv)

    stds = args.stds[0] if len(args.stds) == 1 else args.stds
    avg_rewards, pct_optimal = run_experiment(
        args.epsilons,
        ucb_cs=args.ucb,
        grad_alphas=args.grad,
        k=args.k,
        means=args.means,
        stds=stds,
        drift=args.drift,
        alpha=args.alpha,
        init_q=args.init_q,
        use_baseline=not args.no_baseline,
        steps=args.steps,
        runs=args.runs,
        seed=args.seed,
    )
    print_summary(avg_rewards, pct_optimal, args.steps)
    if args.plot:
        maybe_plot(args.plot, avg_rewards, pct_optimal)


if __name__ == "__main__":
    main()
