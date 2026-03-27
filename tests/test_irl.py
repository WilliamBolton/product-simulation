"""Tests for Inverse RL: reward model, trainer, dataset relabeling, and comparison."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from productsim.data.trajectory_generator import generate_trajectory
from productsim.policies.random_policy import RandomPolicy
from productsim.policies.informed_greedy_policy import InformedGreedyPolicy
from productsim.sim.product_generator import generate_product
from productsim.sim.action_registry import NUM_ACTIONS
from productsim.training.features import STATE_DIM
from productsim.training.irl_reward import IRLRewardModel
from productsim.training.irl_trainer import IRLTrainer, compare_rewards


def _make_trajectories(n_products: int = 3):
    """Generate mixed-policy trajectories for testing."""
    trajs = []
    for i in range(n_products):
        hidden, brief = generate_product(seed=500 + i)
        for policy in [InformedGreedyPolicy(), RandomPolicy()]:
            traj = generate_trajectory(hidden, brief, policy, seed=500 + i)
            trajs.append(traj)
    return trajs


def _make_optimal_trajectories(n_products: int = 2):
    """Generate trajectories labeled as 'optimal' for testing."""
    trajs = []
    # Use informed_greedy as a proxy for optimal in tests (faster than beam search)
    for i in range(n_products):
        hidden, brief = generate_product(seed=600 + i)
        traj = generate_trajectory(hidden, brief, InformedGreedyPolicy(), seed=600 + i)
        # Relabel as "optimal" for split testing
        traj.policy_name = "optimal"
        trajs.append(traj)
    return trajs


def test_irl_reward_model_forward():
    """IRLRewardModel forward pass produces correct output shape."""
    model = IRLRewardModel(hidden=32)
    batch_size = 4
    states = torch.randn(batch_size, STATE_DIM)
    actions = F.one_hot(torch.randint(0, NUM_ACTIONS, (batch_size,)), NUM_ACTIONS).float()
    out = model(states, actions)
    assert out.shape == (batch_size, 1)


def test_irl_trainer_runs_optimal():
    """IRL trainer runs in optimal mode without errors."""
    optimal_trajs = _make_optimal_trajectories(n_products=2)
    bg_trajs = _make_trajectories(n_products=2)

    trainer = IRLTrainer(hidden=32, lr=1e-3, reg_coeff=0.01, seed=42)
    history = trainer.train(optimal_trajs, bg_trajs, epochs=10, batch_size=16)
    assert len(history) == 10
    assert all(isinstance(h, float) for h in history)


def test_irl_trainer_runs_mixed():
    """IRL trainer runs in mixed mode (percentile-based expert split)."""
    all_trajs = _make_trajectories(n_products=4)

    expert, background = IRLTrainer.split_expert_background(
        all_trajs, mode="mixed", expert_percentile=50.0,
    )
    assert len(expert) > 0
    assert len(background) > 0

    trainer = IRLTrainer(hidden=32, lr=1e-3, seed=42)
    history = trainer.train(expert, background, epochs=5, batch_size=16)
    assert len(history) == 5


def test_irl_split_optimal():
    """split_expert_background with mode='optimal' groups by policy name."""
    optimal_trajs = _make_optimal_trajectories(n_products=2)
    bg_trajs = _make_trajectories(n_products=2)
    all_trajs = optimal_trajs + bg_trajs

    expert, background = IRLTrainer.split_expert_background(
        all_trajs, mode="optimal", expert_policy="optimal",
    )
    assert len(expert) == len(optimal_trajs)
    assert all(t.policy_name == "optimal" for t in expert)
    assert all(t.policy_name != "optimal" for t in background)


def test_irl_split_mixed():
    """split_expert_background with mode='mixed' splits by reward percentile."""
    all_trajs = _make_trajectories(n_products=4)

    expert, background = IRLTrainer.split_expert_background(
        all_trajs, mode="mixed", expert_percentile=50.0,
    )
    # Top 50% should be expert
    assert len(expert) > 0
    assert len(background) > 0
    # Expert should have higher or equal rewards
    min_expert_reward = min(t.total_reward for t in expert)
    max_bg_reward = max(t.total_reward for t in background)
    assert min_expert_reward >= max_bg_reward


def test_irl_reward_comparison():
    """compare_rewards returns valid metrics dict."""
    all_trajs = _make_trajectories(n_products=3)

    model = IRLRewardModel(hidden=32)
    metrics = compare_rewards(all_trajs, model)

    assert "correlation" in metrics
    assert "rank_agreement" in metrics
    assert "expert_gap" in metrics
    assert -1.0 <= metrics["correlation"] <= 1.0
    assert 0.0 <= metrics["rank_agreement"] <= 1.0


def test_irl_relabeled_dataset():
    """build_irl_dataset produces valid OfflineRLTransition objects."""
    from productsim.data.dataset_builder import build_irl_dataset

    all_trajs = _make_trajectories(n_products=2)
    model = IRLRewardModel(hidden=32)

    dataset = build_irl_dataset(all_trajs, model)
    assert len(dataset) > 0

    # Check fields
    t = dataset[0]
    assert len(t.state_features) == STATE_DIM
    assert len(t.next_state_features) == STATE_DIM
    assert 0 <= t.action_index < NUM_ACTIONS
    assert isinstance(t.reward, float)
    assert isinstance(t.done, bool)


def test_irl_expert_higher_reward():
    """After training, expert transitions should get higher IRL reward than random."""
    optimal_trajs = _make_optimal_trajectories(n_products=3)
    random_trajs = []
    for i in range(3):
        hidden, brief = generate_product(seed=700 + i)
        traj = generate_trajectory(hidden, brief, RandomPolicy(), seed=700 + i)
        random_trajs.append(traj)

    trainer = IRLTrainer(hidden=32, lr=1e-2, reg_coeff=0.001, seed=42)
    trainer.train(optimal_trajs, random_trajs, epochs=50, batch_size=16)

    # Compare mean IRL reward for expert vs random
    metrics = compare_rewards(optimal_trajs + random_trajs, trainer.reward_model)
    # Expert gap should be positive (expert gets higher IRL reward)
    assert metrics["expert_gap"] > 0, f"Expected positive expert gap, got {metrics['expert_gap']}"
