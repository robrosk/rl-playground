"""k-armed bandit environment and learner tests.

The first half checks the environment & wiring and passes now.
The second half tests your ``BanditLearner.update`` stub and fails with
NotImplementedError until you implement it.
"""

import numpy as np
import pytest

from rl_playground.algorithms.tabular.bandit import BanditLearner, GradientBanditLearner, UCBBanditLearner
from rl_playground.build import build_runner
from rl_playground.core.config import BanditConfig, GradientBanditConfig, RunConfig, UCBBanditConfig
from rl_playground.core.types import Batch, Transition
from rl_playground.envs.bandit import KArmedBandit, NonStationaryBandit, bernoulli_arm
from rl_playground.envs.base import Discrete
from rl_playground.policies.ucb import ucb_action
from rl_playground.runners import OffPolicyTrainer


def _batch(*pairs) -> Batch:
    """Build a Batch from ``(action, reward)`` pairs."""
    return Batch.from_transitions([Transition(0, a, float(r), 0, False, False) for a, r in pairs])


# --- plumbing (passes now) -----------------------------------------------------------


def test_bandit_default_spaces_and_reproducibility():
    env1 = KArmedBandit()
    env2 = KArmedBandit()
    obs1, info1 = env1.reset(seed=7)
    obs2, info2 = env2.reset(seed=7)

    assert env1.observation_space == Discrete(1)
    assert env1.action_space == Discrete(10)
    assert obs1 == obs2 == 0
    np.testing.assert_allclose(info1["means"], info2["means"])
    assert info1["optimal_action"] == info2["optimal_action"] == int(np.argmax(info1["means"]))
    assert env1.step(3).reward == env2.step(3).reward


def test_bandit_explicit_means_and_deterministic_rewards():
    env = KArmedBandit(means=[0.5, 2.0, -1.0], stds=0.0)
    assert env.action_space == Discrete(3)
    assert env.optimal_action == 1

    r0 = env.step(0)
    r1 = env.step(1)
    assert r0.obs == 0 and r0.reward == 0.5 and r0.info["is_optimal"] is False
    assert r1.obs == 0 and r1.reward == 2.0 and r1.info["is_optimal"] is True
    assert not r0.done and not r1.done


def test_bandit_per_arm_stds_and_custom_arms():
    env = KArmedBandit(means=[1.0, 5.0], stds=[0.0, 2.0])
    assert env.step(0).reward == 1.0

    bernoulli = KArmedBandit(arms=[bernoulli_arm(0.0), bernoulli_arm(1.0, reward=3.0)], means=[0.0, 3.0])
    assert bernoulli.optimal_action == 1
    assert bernoulli.step(0).reward == 0.0
    assert bernoulli.step(1).reward == 3.0


def test_bandit_rejects_out_of_range_action():
    env = KArmedBandit(k=3)
    with pytest.raises(ValueError):
        env.step(3)
    with pytest.raises(ValueError):
        env.step(-1)


def test_bandit_registered_and_wired_in_factory():
    assert isinstance(build_runner(RunConfig("bandit", env="bandit"), callbacks=[]), OffPolicyTrainer)
    assert isinstance(build_runner(RunConfig("bandit", env="nonstationary_bandit"), callbacks=[]), OffPolicyTrainer)
    assert isinstance(build_runner(RunConfig("ucb_bandit", env="bandit"), callbacks=[]), OffPolicyTrainer)
    assert isinstance(build_runner(RunConfig("gradient_bandit", env="bandit"), callbacks=[]), OffPolicyTrainer)


def test_nonstationary_bandit_drifts_means_and_updates_optimal():
    env = NonStationaryBandit(k=4, stds=0.0, drift_std=0.5)
    _, info = env.reset(seed=0)
    np.testing.assert_allclose(info["means"], [0.0, 0.0, 0.0, 0.0])

    initial = env.means.copy()
    for _ in range(20):
        env.step(0)

    assert not np.allclose(env.means, initial)
    assert env.optimal_action == int(np.argmax(env.means))


def test_bandit_learner_act_greedy_and_explore():
    learner = BanditLearner(Discrete(1), Discrete(3), BanditConfig(epsilon=0.0), seed=0)
    learner.q[:] = [0.5, 2.0, 1.0]
    assert learner.act(0, explore=True).action == 1
    assert learner.act(0, explore=False).action == 1

    ucb = UCBBanditLearner(Discrete(1), Discrete(3), UCBBanditConfig(c=2.0), seed=0)
    ucb.q[:] = [0.5, 2.0, 1.0]
    assert ucb.act(0, explore=False).action == 1

    grad = GradientBanditLearner(Discrete(1), Discrete(3), GradientBanditConfig(alpha=0.1), seed=0)
    grad.preferences[:] = [-1.0, 3.0, 0.5]
    assert grad.act(0, explore=False).action == 1


# --- your stubs (implement BanditLearner.update, ucb_action, GradientBanditLearner.update) ---


def test_bandit_sample_average_update():
    learner = BanditLearner(Discrete(1), Discrete(3), BanditConfig(alpha=None), seed=0)
    metrics = learner.update(_batch((1, 2.0), (1, 4.0), (1, 6.0), (0, -1.0)))

    assert learner.counts.tolist() == [1, 3, 0]
    np.testing.assert_allclose(learner.q, [-1.0, 4.0, 0.0])
    # errors before each update: |2-0|=2, |4-2|=2, |6-3|=3, |-1-0|=1 -> mean = 2.0
    assert metrics["td_error"] == pytest.approx(2.0)


def test_bandit_constant_alpha_update():
    learner = BanditLearner(Discrete(1), Discrete(2), BanditConfig(alpha=0.5), seed=0)
    learner.update(_batch((0, 2.0), (0, 6.0)))

    # step 1: 0 + 0.5*(2 - 0) = 1.0; step 2: 1.0 + 0.5*(6 - 1.0) = 3.5
    assert learner.counts.tolist() == [2, 0]
    assert learner.q[0] == pytest.approx(3.5)


def test_bandit_optimistic_initial_values():
    learner = BanditLearner(Discrete(1), Discrete(2), BanditConfig(alpha=0.1, init_q=5.0), seed=0)
    learner.update(_batch((1, 1.0)))
    # 5.0 + 0.1 * (1.0 - 5.0) = 4.6
    assert learner.q.tolist() == pytest.approx([5.0, 4.6])


def test_bandit_learns_optimal_arm_end_to_end():
    env = KArmedBandit(means=[0.0, 0.5, 2.0, 1.0], stds=0.1)
    learner = BanditLearner(env.observation_space, env.action_space, BanditConfig(epsilon=0.1), seed=0)
    obs, _ = env.reset(seed=0)
    for _ in range(300):
        action = learner.act(obs).action
        res = env.step(action)
        learner.update(_batch((action, res.reward)))
    assert learner.act(obs, explore=False).action == 2


def test_ucb_picks_unvisited_arms_first_lowest_index():
    q = np.array([10.0, 0.0, 0.0])
    assert ucb_action(q, np.array([5, 0, 0]), t=6, c=2.0) == 1
    assert ucb_action(q, np.array([0, 0, 0]), t=1, c=2.0) == 0


def test_ucb_exploration_bonus_beats_slightly_higher_q():
    # t = e^4 (~54.6), ln(t) = 4
    # arm 0: 1.0 + 2 * sqrt(4 / 16) = 1.0 + 1.0 = 2.0
    # arm 1: 0.8 + 2 * sqrt(4 / 1)  = 0.8 + 4.0 = 4.8  <- wins due to uncertainty
    q = np.array([1.0, 0.8])
    counts = np.array([16, 1])
    t = int(round(np.e**4))
    assert ucb_action(q, counts, t=t, c=2.0) == 1
    assert ucb_action(q, counts, t=t, c=0.0) == 0  # c=0 reduces to greedy


def test_ucb_respects_action_mask():
    q = np.array([10.0, 1.0, 2.0, 10.0])
    counts = np.array([0, 10, 10, 0])  # illegal arms 0 and 3 are unvisited
    mask = np.array([False, True, True, False])
    assert ucb_action(q, counts, t=21, c=2.0, mask=mask) == 2

    counts2 = np.array([0, 0, 10, 0])  # legal arm 1 is unvisited
    assert ucb_action(q, counts2, t=11, c=2.0, mask=mask) == 1


def test_ucb_bandit_learns_optimal_arm_end_to_end():
    env = KArmedBandit(means=[0.0, 0.5, 2.0, 1.0], stds=0.1)
    learner = UCBBanditLearner(env.observation_space, env.action_space, UCBBanditConfig(c=2.0), seed=0)
    obs, _ = env.reset(seed=0)
    for _ in range(300):
        action = learner.act(obs).action
        res = env.step(action)
        learner.update(_batch((action, res.reward)))
    assert learner.act(obs, explore=False).action == 2


def test_gradient_bandit_update_without_baseline():
    learner = GradientBanditLearner(
        Discrete(1), Discrete(4), GradientBanditConfig(alpha=0.5, use_baseline=False), seed=0
    )
    # Initial H = [0, 0, 0, 0] -> probs = [0.25, 0.25, 0.25, 0.25]
    # Take action 1 with reward 2.0, baseline = 0.0:
    # H[1] += 0.5 * 2.0 * (1 - 0.25) = +0.75
    # H[others] -= 0.5 * 2.0 * 0.25 = -0.25
    learner.update(_batch((1, 2.0)))
    assert learner.counts.tolist() == [0, 1, 0, 0]
    np.testing.assert_allclose(learner.preferences, [-0.25, 0.75, -0.25, -0.25])
    assert learner.preferences.sum() == pytest.approx(0.0)


def test_gradient_bandit_update_with_baseline():
    learner = GradientBanditLearner(
        Discrete(1), Discrete(2), GradientBanditConfig(alpha=0.5, use_baseline=True), seed=0
    )
    # Step 1: (0, 2.0) -> avg_reward becomes 2.0 -> (r - baseline) = 0 -> H stays [0, 0]
    # Step 2: (1, 6.0) -> avg_reward becomes 4.0 -> (r - baseline) = +2.0, probs = [0.5, 0.5]
    #   H[1] += 0.5 * 2.0 * 0.5 = +0.5; H[0] -= 0.5 * 2.0 * 0.5 = -0.5
    metrics = learner.update(_batch((0, 2.0), (1, 6.0)))
    assert learner.counts.tolist() == [1, 1]
    assert metrics["baseline"] == pytest.approx(4.0)
    np.testing.assert_allclose(learner.preferences, [-0.5, 0.5])


def test_gradient_bandit_learns_optimal_arm_end_to_end():
    # Shifted positive rewards (like Sutton & Barto Fig. 2.5) where baseline shines
    env = KArmedBandit(means=[4.0, 4.5, 6.0, 5.0], stds=0.1)
    learner = GradientBanditLearner(
        env.observation_space, env.action_space, GradientBanditConfig(alpha=0.4, use_baseline=True), seed=0
    )
    obs, _ = env.reset(seed=0)
    for _ in range(300):
        action = learner.act(obs).action
        res = env.step(action)
        learner.update(_batch((action, res.reward)))
    assert learner.act(obs, explore=False).action == 2
