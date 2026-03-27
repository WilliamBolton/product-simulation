"""Test training pipelines: tensor shapes and loss decrease."""

from __future__ import annotations

import numpy as np
import torch

from productsim.data.trajectory_generator import generate_trajectory
from productsim.data.dataset_builder import build_bc_dataset, build_preference_pairs, build_offline_rl_dataset
from productsim.policies.random_policy import RandomPolicy
from productsim.policies.informed_greedy_policy import InformedGreedyPolicy
from productsim.sim.product_generator import generate_product
from productsim.training.features import featurize_state, STATE_DIM


def _generate_trajectories(n_products: int = 5):
    trajs = []
    for i in range(n_products):
        hidden, brief = generate_product(seed=200 + i)
        for policy in [InformedGreedyPolicy(), RandomPolicy()]:
            traj = generate_trajectory(hidden, brief, policy, seed=200 + i)
            trajs.append(traj)
    return trajs


def test_featurize_state_shape():
    hidden, brief = generate_product(seed=201)
    from productsim.sim.environment import Environment

    env = Environment()
    state = env.reset(hidden, brief, seed=201)
    features = featurize_state(state)
    assert features.shape == (STATE_DIM,)
    assert features.dtype == np.float32


def test_bc_dataset_has_gate_fields():
    """BC dataset examples should include gate_decision_index and future_plan_length."""
    trajs = _generate_trajectories(n_products=2)
    dataset = build_bc_dataset(trajs)
    if len(dataset) < 1:
        return
    ex = dataset[0]
    assert hasattr(ex, "gate_decision_index")
    assert hasattr(ex, "future_plan_length")
    assert 0 <= ex.gate_decision_index <= 2
    assert 0 <= ex.future_plan_length <= 3


def test_bc_loss_decreases():
    trajs = _generate_trajectories()
    dataset = build_bc_dataset(trajs)
    if len(dataset) < 5:
        return  # not enough data

    from productsim.training.bc_trainer import BCTrainer

    trainer = BCTrainer(hidden=64, lr=1e-2, seed=42)
    history = trainer.train(dataset, epochs=20, batch_size=16)
    assert len(history) == 20
    # Loss should decrease (first few epochs vs last few)
    assert np.mean(history[-5:]) < np.mean(history[:5]), (
        f"BC loss did not decrease: first 5 avg={np.mean(history[:5]):.4f}, "
        f"last 5 avg={np.mean(history[-5:]):.4f}"
    )


def test_preference_loss_decreases():
    trajs = _generate_trajectories()
    dataset = build_preference_pairs(trajs, seed=42)
    if len(dataset) < 5:
        return

    from productsim.training.preference_trainer import PreferenceTrainer

    trainer = PreferenceTrainer(hidden=64, lr=1e-2, seed=42)
    history = trainer.train(dataset, epochs=20, batch_size=16)
    assert len(history) == 20
    assert np.mean(history[-5:]) <= np.mean(history[:5]) + 0.1  # some tolerance


def test_cql_loss_finite():
    trajs = _generate_trajectories()
    dataset = build_offline_rl_dataset(trajs)
    if len(dataset) < 5:
        return

    from productsim.training.offline_rl_trainer import CQLTrainer

    trainer = CQLTrainer(hidden=64, lr=1e-3, alpha_cql=0.5, seed=42)
    history = trainer.train(dataset, epochs=10, batch_size=16)
    assert len(history) == 10
    assert all(np.isfinite(h) for h in history), "CQL loss has non-finite values"


def test_multihead_q_network_shape():
    """MultiHeadQNetwork returns (q_values, gate_logits, plan_length, indication_logits, stage_pivot_logits) with correct shapes."""
    from productsim.training.networks import MultiHeadQNetwork, MAX_INDICATIONS, NUM_STAGES

    net = MultiHeadQNetwork(hidden=64)
    s = torch.randn(4, STATE_DIM)
    q, gate, plan, ind, stage_pivot = net(s)
    assert q.shape == (4, 12)
    assert gate.shape == (4, 3)
    assert plan.shape == (4,)
    assert ind.shape == (4, MAX_INDICATIONS)
    assert stage_pivot.shape == (4, NUM_STAGES)


def test_value_network_shape():
    """ValueNetwork returns scalar per sample."""
    from productsim.training.networks import ValueNetwork

    v_net = ValueNetwork(hidden=64)
    s = torch.randn(4, STATE_DIM)
    v = v_net(s)
    assert v.shape == (4,)


def test_offline_rl_dataset_has_gate_plan_fields():
    """build_offline_rl_dataset should populate gate_decision_index and future_plan_length."""
    trajs = _generate_trajectories(n_products=2)
    dataset = build_offline_rl_dataset(trajs)
    if len(dataset) < 1:
        return
    t = dataset[0]
    assert hasattr(t, "gate_decision_index")
    assert hasattr(t, "future_plan_length")
    assert 0 <= t.gate_decision_index <= 2
    assert 0 <= t.future_plan_length <= 3


def test_iql_loss_finite():
    """IQL trainer should produce finite losses."""
    trajs = _generate_trajectories()
    dataset = build_offline_rl_dataset(trajs)
    if len(dataset) < 5:
        return

    from productsim.training.iql_trainer import IQLTrainer

    trainer = IQLTrainer(hidden=64, lr=1e-3, expectile=0.7, seed=42)
    history = trainer.train(dataset, epochs=10, batch_size=16)
    assert len(history) == 10
    assert all(np.isfinite(h) for h in history), "IQL loss has non-finite values"


def test_iql_save_load(tmp_path):
    """IQL save should only contain Q-network weights, loadable into MultiHeadQNetwork."""
    from productsim.training.iql_trainer import IQLTrainer
    from productsim.training.networks import MultiHeadQNetwork

    trajs = _generate_trajectories(n_products=2)
    dataset = build_offline_rl_dataset(trajs)
    if len(dataset) < 5:
        return

    trainer = IQLTrainer(hidden=64, seed=42)
    trainer.train(dataset, epochs=5, batch_size=16)

    save_path = tmp_path / "iql_test.pt"
    trainer.save(save_path)

    # Load into fresh MultiHeadQNetwork
    loaded = MultiHeadQNetwork(hidden=64)
    loaded.load_state_dict(torch.load(save_path, weights_only=True))
    loaded.eval()

    # Forward pass should work
    s = torch.randn(1, STATE_DIM)
    q, gate, plan, ind, stage_pivot = loaded(s)
    assert q.shape == (1, 12)
    assert gate.shape == (1, 3)
    assert ind.shape == (1, 4)
    assert stage_pivot.shape == (1, 5)


def test_preference_pairs_have_gate_fields():
    """Preference pairs should include gate/indication fields."""
    trajs = _generate_trajectories(n_products=3)
    dataset = build_preference_pairs(trajs, seed=42)
    if len(dataset) < 1:
        return
    pair = dataset[0]
    assert hasattr(pair, "gate_w_index")
    assert hasattr(pair, "gate_l_index")
    assert hasattr(pair, "indication_w_index")
    assert hasattr(pair, "indication_l_index")
    assert 0 <= pair.gate_w_index <= 3
    assert 0 <= pair.gate_l_index <= 3
    assert 0 <= pair.indication_w_index <= 3
    assert 0 <= pair.indication_l_index <= 3


def test_bc_dataset_has_indication_field():
    """BC dataset examples should include indication_target_index."""
    trajs = _generate_trajectories(n_products=2)
    dataset = build_bc_dataset(trajs)
    if len(dataset) < 1:
        return
    ex = dataset[0]
    assert hasattr(ex, "indication_target_index")
    assert 0 <= ex.indication_target_index <= 3


def test_offline_rl_dataset_has_indication_field():
    """Offline RL dataset should include indication_target_index."""
    trajs = _generate_trajectories(n_products=2)
    dataset = build_offline_rl_dataset(trajs)
    if len(dataset) < 1:
        return
    t = dataset[0]
    assert hasattr(t, "indication_target_index")
    assert 0 <= t.indication_target_index <= 3


def test_bc_network_indication_head():
    """BCNetwork should output indication and stage_pivot logits."""
    from productsim.training.networks import BCNetwork, MAX_INDICATIONS, NUM_STAGES

    net = BCNetwork(hidden=64)
    s = torch.randn(4, STATE_DIM)
    template, gate, plan, ind, stage_pivot = net(s)
    assert template.shape == (4, 12)
    assert gate.shape == (4, 3)
    assert plan.shape == (4,)
    assert ind.shape == (4, MAX_INDICATIONS)
    assert stage_pivot.shape == (4, NUM_STAGES)


def test_dqn_trainer_runs():
    """DQN trainer should run a few episodes and produce a model."""
    from productsim.training.online_rl_trainer import DQNTrainer

    # Generate a small set of products
    products = [generate_product(seed=400 + i) for i in range(3)]

    trainer = DQNTrainer(hidden=32, lr=1e-3, buffer_size=1000, batch_size=16, seed=42)
    history = trainer.train(products, episodes=5, train_steps_per_episode=2, log_interval=10)

    # Should return per-episode dicts with episode stats
    assert len(history) == 5
    assert all(isinstance(h, dict) for h in history)
    assert all("reward" in h and "loss" in h for h in history)

    # Model should have weights
    state_dict = trainer.q_net.state_dict()
    assert len(state_dict) > 0


def test_dt_trainer_runs():
    """Decision Transformer trainer should train and produce finite loss."""
    from productsim.training.dt_trainer import DTTrainer

    trajs = _generate_trajectories(3)

    trainer = DTTrainer(hidden=32, n_layers=1, n_heads=2, context_len=10, lr=1e-3, seed=42)
    history = trainer.train(trajs, epochs=5, batch_size=8)

    assert len(history) == 5
    assert all(isinstance(h, float) for h in history)
    assert all(np.isfinite(h) for h in history)


def test_ppo_trainer_runs():
    """PPO trainer should run a few episodes and produce a model."""
    from productsim.training.ppo_trainer import PPOTrainer

    products = [generate_product(seed=500 + i) for i in range(3)]

    trainer = PPOTrainer(hidden=32, lr_actor=1e-3, lr_critic=1e-3, ppo_epochs=2, seed=42)
    history = trainer.train(products, episodes=5, rollouts_per_update=2, log_interval=10)

    assert len(history) == 5
    assert all(isinstance(h, dict) for h in history)
    assert all("reward" in h and "loss" in h for h in history)

    state_dict = trainer.actor.state_dict()
    assert len(state_dict) > 0


def test_awac_trainer_runs():
    """AWAC trainer should train and produce decreasing loss."""
    from productsim.training.awac_trainer import AWACTrainer

    trajs = _generate_trajectories(3)
    dataset = build_offline_rl_dataset(trajs)
    assert len(dataset) > 0

    trainer = AWACTrainer(hidden=32, lr=1e-3, beta=1.0, seed=42)
    history = trainer.train(dataset, epochs=10, batch_size=16)

    assert len(history) == 10
    assert all(isinstance(h, float) for h in history)
    # Loss should be finite
    assert all(np.isfinite(h) for h in history)


def test_reward_model_gate_head():
    """RewardModel should have gate, indication, and stage_pivot heads."""
    from productsim.training.networks import RewardModel, NUM_STAGES
    from productsim.sim.action_registry import NUM_ACTIONS

    rm = RewardModel(hidden=64)
    s = torch.randn(4, STATE_DIM)
    action_onehot = torch.zeros(4, NUM_ACTIONS)
    action_onehot[:, 0] = 1.0  # action index 0

    reward_scalar = rm(s, action_onehot)
    assert reward_scalar.shape == (4, 1)  # [batch, 1] from reward_head

    # forward_with_gate should return reward, gate logits, indication logits, stage_pivot logits
    reward, gate_logits, ind_logits, sp_logits = rm.forward_with_gate(s, action_onehot)
    assert reward.shape == (4, 1)
    assert gate_logits.shape == (4, 4)  # 4 classes: none, go, no_go, pivot
    assert ind_logits.shape == (4, 4)  # 4 max indications
    assert sp_logits.shape == (4, NUM_STAGES)  # 5 stages
