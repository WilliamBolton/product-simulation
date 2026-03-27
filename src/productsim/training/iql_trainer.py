"""Implicit Q-Learning (IQL) offline RL trainer with multi-head outputs."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from productsim.schemas.training import OfflineRLTransition
from productsim.training.networks import MultiHeadQNetwork, ValueNetwork

logger = logging.getLogger("productsim")


def _expectile_loss(diff: torch.Tensor, expectile: float) -> torch.Tensor:
    """Asymmetric L2 loss for expectile regression."""
    weight = torch.where(diff > 0, expectile, 1.0 - expectile)
    return (weight * diff.pow(2)).mean()


class IQLTrainer:
    def __init__(
        self,
        hidden: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        expectile: float = 0.7,
        lambda_gate: float = 0.5,
        lambda_plan: float = 0.2,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)

        self.q_net = MultiHeadQNetwork(hidden=hidden)
        self.q_target = MultiHeadQNetwork(hidden=hidden)
        self.q_target.load_state_dict(self.q_net.state_dict())
        self.v_net = ValueNetwork(hidden=hidden)

        self.q_optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.v_optimizer = torch.optim.Adam(self.v_net.parameters(), lr=lr)

        self.gamma = gamma
        self.tau = tau
        self.expectile = expectile
        self.lambda_gate = lambda_gate
        self.lambda_plan = lambda_plan
        self.seed = seed
        self.history: list[float] = []

    def train(
        self,
        dataset: list[OfflineRLTransition],
        epochs: int = 50,
        batch_size: int = 64,
    ) -> list[float]:
        states = torch.tensor([t.state_features for t in dataset], dtype=torch.float32)
        actions = torch.tensor([t.action_index for t in dataset], dtype=torch.long)
        rewards = torch.tensor([t.reward for t in dataset], dtype=torch.float32)
        next_states = torch.tensor([t.next_state_features for t in dataset], dtype=torch.float32)
        dones = torch.tensor([float(t.done) for t in dataset], dtype=torch.float32)
        gates = torch.tensor([t.gate_decision_index for t in dataset], dtype=torch.long)
        indications = torch.tensor([t.indication_target_index for t in dataset], dtype=torch.long)
        stage_pivots = torch.tensor([t.stage_pivot_target for t in dataset], dtype=torch.long)
        plan_lengths = torch.tensor([t.future_plan_length for t in dataset], dtype=torch.float32)

        ds = TensorDataset(states, actions, rewards, next_states, dones, gates, indications, stage_pivots, plan_lengths)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )

        self.q_net.train()
        self.v_net.train()
        self.history = []

        for epoch in range(epochs):
            total_loss = 0.0
            n_batches = 0

            for s, a, r, s_next, d, g, ind, sp, p in loader:
                # --- Step 1: Update V with expectile regression ---
                with torch.no_grad():
                    q_target_all, _, _, _, _ = self.q_target(s)
                    q_target_taken = q_target_all.gather(1, a.unsqueeze(1)).squeeze(1)

                v_pred = self.v_net(s)
                v_loss = _expectile_loss(q_target_taken - v_pred, self.expectile)

                self.v_optimizer.zero_grad()
                v_loss.backward()
                self.v_optimizer.step()

                # --- Step 2: Update Q with Bellman backup using V(s') ---
                with torch.no_grad():
                    v_next = self.v_net(s_next)
                    q_backup = r + self.gamma * (1 - d) * v_next

                q_all, gate_logits, plan_pred, indication_logits, stage_pivot_logits = self.q_net(s)
                q_taken = q_all.gather(1, a.unsqueeze(1)).squeeze(1)
                td_loss = F.mse_loss(q_taken, q_backup)

                # Auxiliary supervised losses
                gate_loss = F.cross_entropy(gate_logits, g)
                indication_loss = F.cross_entropy(indication_logits, ind)
                stage_pivot_loss = F.cross_entropy(stage_pivot_logits, sp)
                plan_loss = F.mse_loss(plan_pred, p)

                q_loss = (
                    td_loss
                    + self.lambda_gate * gate_loss
                    + 0.3 * indication_loss
                    + 0.3 * stage_pivot_loss
                    + self.lambda_plan * plan_loss
                )

                self.q_optimizer.zero_grad()
                q_loss.backward()
                self.q_optimizer.step()

                # --- Step 3: Soft update target Q ---
                with torch.no_grad():
                    for param, tp in zip(self.q_net.parameters(), self.q_target.parameters()):
                        tp.data.copy_(self.tau * param.data + (1 - self.tau) * tp.data)

                total_loss += td_loss.item() + v_loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            self.history.append(avg_loss)
            if (epoch + 1) % 10 == 0:
                logger.info(f"IQL epoch {epoch+1}/{epochs} | loss={avg_loss:.4f}")

        return self.history

    def save(self, path: str | Path) -> None:
        """Save only Q-network (V is not needed at inference)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.q_net.state_dict(), path)
        logger.info(f"IQL model saved to {path}")

    def load(self, path: str | Path) -> None:
        self.q_net.load_state_dict(torch.load(path, weights_only=True))
        self.q_net.eval()
