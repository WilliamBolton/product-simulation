"""Maximum Entropy IRL: learn reward from expert demonstrations."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from productsim.schemas.state import Trajectory
from productsim.sim.action_registry import NUM_ACTIONS, template_to_index
from productsim.training.features import featurize_state
from productsim.training.irl_reward import IRLRewardModel

logger = logging.getLogger("productsim")


def _extract_sa_pairs(
    trajectories: list[Trajectory],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (state_features, action_indices, step_rewards) from trajectories."""
    states: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []

    for traj in trajectories:
        for trans in traj.transitions:
            states.append(featurize_state(trans.state))
            actions.append(template_to_index(trans.action.current_step.template_id))
            rewards.append(trans.reward)

    return (
        np.array(states, dtype=np.float32),
        np.array(actions, dtype=np.int64),
        np.array(rewards, dtype=np.float32),
    )


class IRLTrainer:
    """Maximum Entropy IRL: learn reward from expert demonstrations.

    Uses the MaxEnt IRL objective:
        Loss = -E_expert[r_θ(s,a)] + log E_bg[exp(r_θ(s,a))] + λ||θ||²

    Supports two modes:
    - "optimal": expert = trajectories from a specific policy (e.g. beam search)
    - "mixed": expert = top K% by total reward (no need for labeled expert data)
    """

    def __init__(
        self,
        hidden: int = 128,
        lr: float = 1e-3,
        reg_coeff: float = 0.01,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.reward_model = IRLRewardModel(hidden=hidden)
        self.optimizer = torch.optim.Adam(self.reward_model.parameters(), lr=lr)
        self.reg_coeff = reg_coeff
        self.seed = seed
        self.history: list[float] = []

    @staticmethod
    def split_expert_background(
        trajectories: list[Trajectory],
        mode: str = "optimal",
        expert_policy: str = "optimal",
        expert_percentile: float = 75.0,
    ) -> tuple[list[Trajectory], list[Trajectory]]:
        """Split trajectories into expert and background sets.

        Args:
            trajectories: All available trajectories.
            mode: "optimal" splits by policy name; "mixed" splits by reward percentile.
            expert_policy: Policy name to use as expert (for mode="optimal").
            expert_percentile: Percentile cutoff (for mode="mixed"). Trajectories
                with total_reward >= this percentile become expert.

        Returns:
            (expert_trajectories, background_trajectories)
        """
        if mode == "optimal":
            expert = [t for t in trajectories if t.policy_name == expert_policy]
            background = [t for t in trajectories if t.policy_name != expert_policy]
        elif mode == "mixed":
            if not trajectories:
                return [], []
            rewards = [t.total_reward for t in trajectories]
            threshold = float(np.percentile(rewards, expert_percentile))
            expert = [t for t in trajectories if t.total_reward >= threshold]
            background = [t for t in trajectories if t.total_reward < threshold]
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'optimal' or 'mixed'.")

        if not expert:
            logger.warning(
                f"No expert trajectories found (mode={mode}, "
                f"expert_policy={expert_policy}, percentile={expert_percentile})"
            )
        if not background:
            logger.warning("No background trajectories found")

        logger.info(
            f"IRL split (mode={mode}): {len(expert)} expert, "
            f"{len(background)} background trajectories"
        )
        return expert, background

    def train(
        self,
        expert_trajectories: list[Trajectory],
        background_trajectories: list[Trajectory],
        epochs: int = 100,
        batch_size: int = 64,
    ) -> list[float]:
        """Train IRL reward model via MaxEnt objective.

        Loss = -E_expert[r_θ(s,a)] + log E_bg[exp(r_θ(s,a))] + reg * ||θ||²
        """
        # Extract state-action pairs
        expert_states, expert_actions, _ = _extract_sa_pairs(expert_trajectories)
        bg_states, bg_actions, _ = _extract_sa_pairs(background_trajectories)

        if len(expert_states) == 0 or len(bg_states) == 0:
            logger.warning("Cannot train IRL: need both expert and background data")
            return []

        # Convert to tensors
        expert_s = torch.tensor(expert_states, dtype=torch.float32)
        expert_a_onehot = F.one_hot(
            torch.tensor(expert_actions, dtype=torch.long), NUM_ACTIONS
        ).float()
        bg_s = torch.tensor(bg_states, dtype=torch.float32)
        bg_a_onehot = F.one_hot(
            torch.tensor(bg_actions, dtype=torch.long), NUM_ACTIONS
        ).float()

        expert_ds = TensorDataset(expert_s, expert_a_onehot)
        bg_ds = TensorDataset(bg_s, bg_a_onehot)

        gen = torch.Generator().manual_seed(self.seed)
        expert_loader = DataLoader(
            expert_ds, batch_size=batch_size, shuffle=True, generator=gen,
        )
        bg_loader = DataLoader(
            bg_ds, batch_size=batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(self.seed + 1),
        )

        self.reward_model.train()
        self.history = []

        for epoch in range(epochs):
            total_loss = 0.0
            n_batches = 0

            bg_iter = iter(bg_loader)

            for expert_batch_s, expert_batch_a in expert_loader:
                # Get background batch (cycle if exhausted)
                try:
                    bg_batch_s, bg_batch_a = next(bg_iter)
                except StopIteration:
                    bg_iter = iter(bg_loader)
                    bg_batch_s, bg_batch_a = next(bg_iter)

                # Expert reward: maximize
                r_expert = self.reward_model(expert_batch_s, expert_batch_a)
                expert_term = r_expert.mean()

                # Background partition: log E_bg[exp(r_θ)]
                r_bg = self.reward_model(bg_batch_s, bg_batch_a)
                partition = torch.logsumexp(r_bg.squeeze(-1), dim=0) - np.log(
                    len(r_bg)
                )

                # L2 regularization
                reg_loss = sum(
                    p.pow(2).sum() for p in self.reward_model.parameters()
                )

                loss = -expert_term + partition + self.reg_coeff * reg_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.reward_model.parameters(), 1.0
                )
                self.optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            self.history.append(avg_loss)

            if (epoch + 1) % 10 == 0:
                logger.info(f"IRL epoch {epoch+1}/{epochs} | loss={avg_loss:.4f}")

        return self.history

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.reward_model.state_dict(), path)
        logger.info(f"IRL reward model saved to {path}")

    def load(self, path: str | Path) -> None:
        self.reward_model.load_state_dict(
            torch.load(path, weights_only=True)
        )
        self.reward_model.eval()


def compare_rewards(
    trajectories: list[Trajectory],
    irl_reward_model: IRLRewardModel,
) -> dict[str, float]:
    """Compare IRL-learned reward vs hand-coded reward.

    Returns:
        correlation: Pearson correlation between r_hand and r_irl per step
        rank_agreement: Fraction of pairwise orderings that agree
        expert_gap: Mean(r_irl) for highest-reward trajectories minus mean(r_irl) for lowest
    """
    states, actions, hand_rewards = _extract_sa_pairs(trajectories)

    if len(states) == 0:
        return {"correlation": 0.0, "rank_agreement": 0.0, "expert_gap": 0.0}

    # Compute IRL rewards
    s_t = torch.tensor(states, dtype=torch.float32)
    a_t = F.one_hot(
        torch.tensor(actions, dtype=torch.long), NUM_ACTIONS
    ).float()

    irl_reward_model.eval()
    with torch.no_grad():
        irl_rewards = irl_reward_model(s_t, a_t).squeeze(-1).numpy()

    # Pearson correlation
    if np.std(hand_rewards) > 1e-8 and np.std(irl_rewards) > 1e-8:
        correlation = float(np.corrcoef(hand_rewards, irl_rewards)[0, 1])
    else:
        correlation = 0.0

    # Pairwise rank agreement (sampled for efficiency)
    rng = np.random.default_rng(42)
    n = len(hand_rewards)
    n_pairs = min(10000, n * (n - 1) // 2)
    if n_pairs > 0 and n > 1:
        idx_a = rng.integers(0, n, size=n_pairs)
        idx_b = rng.integers(0, n, size=n_pairs)
        # Avoid self-comparisons
        mask = idx_a != idx_b
        idx_a, idx_b = idx_a[mask], idx_b[mask]

        hand_order = hand_rewards[idx_a] > hand_rewards[idx_b]
        irl_order = irl_rewards[idx_a] > irl_rewards[idx_b]
        rank_agreement = float(np.mean(hand_order == irl_order))
    else:
        rank_agreement = 0.0

    # Expert gap: split by trajectory-level reward
    traj_rewards = [t.total_reward for t in trajectories]
    if traj_rewards:
        median_reward = float(np.median(traj_rewards))
        high_trajs = [t for t in trajectories if t.total_reward >= median_reward]
        low_trajs = [t for t in trajectories if t.total_reward < median_reward]

        def _mean_irl_reward(trajs: list[Trajectory]) -> float:
            s, a, _ = _extract_sa_pairs(trajs)
            if len(s) == 0:
                return 0.0
            with torch.no_grad():
                r = irl_reward_model(
                    torch.tensor(s, dtype=torch.float32),
                    F.one_hot(torch.tensor(a, dtype=torch.long), NUM_ACTIONS).float(),
                )
            return float(r.mean().item())

        expert_gap = _mean_irl_reward(high_trajs) - _mean_irl_reward(low_trajs)
    else:
        expert_gap = 0.0

    return {
        "correlation": round(correlation, 4),
        "rank_agreement": round(rank_agreement, 4),
        "expert_gap": round(expert_gap, 4),
    }
