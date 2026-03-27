"""Advantage-Weighted Actor-Critic (AWAC) trainer.

Weights BC loss by exponentiated advantages: good actions get higher weight.
Uses BCNetwork as policy and ValueNetwork as critic (reused from IQL).
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from productsim.schemas.training import OfflineRLTransition
from productsim.training.networks import BCNetwork, ValueNetwork

logger = logging.getLogger("productsim")


class AWACTrainer:
    def __init__(
        self,
        hidden: int = 128,
        lr: float = 3e-4,
        beta: float = 1.0,
        gamma: float = 0.99,
        max_weight: float = 20.0,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.policy = BCNetwork(hidden=hidden)
        self.v_net = ValueNetwork(hidden=hidden)

        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.v_optimizer = torch.optim.Adam(self.v_net.parameters(), lr=lr)

        self.beta = beta
        self.gamma = gamma
        self.max_weight = max_weight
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

        ds = TensorDataset(
            states, actions, rewards, next_states, dones,
            gates, indications, stage_pivots, plan_lengths,
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )

        self.policy.train()
        self.v_net.train()
        self.history = []

        for epoch in range(epochs):
            total_loss = 0.0
            n_batches = 0

            for s, a, r, s_next, d, g, ind, sp, p in loader:
                # --- Step 1: Update V(s) with MSE on TD target ---
                with torch.no_grad():
                    v_next = self.v_net(s_next)
                    v_target = r + self.gamma * (1 - d) * v_next

                v_pred = self.v_net(s)
                v_loss = F.mse_loss(v_pred, v_target)

                self.v_optimizer.zero_grad()
                v_loss.backward()
                self.v_optimizer.step()

                # --- Step 2: Compute advantages and weights ---
                with torch.no_grad():
                    v_s = self.v_net(s)
                    v_s_next = self.v_net(s_next)
                    advantages = r + self.gamma * (1 - d) * v_s_next - v_s
                    weights = torch.clamp(torch.exp(advantages / self.beta), max=self.max_weight)

                # --- Step 3: Weighted policy update (all 5 heads) ---
                template_logits, gate_logits, plan_pred, indication_logits, stage_pivot_logits = self.policy(s)

                # Weighted cross-entropy: per-sample loss * weight
                template_log_probs = F.log_softmax(template_logits, dim=-1)
                template_loss = -(template_log_probs.gather(1, a.unsqueeze(1)).squeeze(1) * weights).mean()

                gate_log_probs = F.log_softmax(gate_logits, dim=-1)
                gate_loss = -(gate_log_probs.gather(1, g.unsqueeze(1)).squeeze(1) * weights).mean()

                ind_log_probs = F.log_softmax(indication_logits, dim=-1)
                ind_loss = -(ind_log_probs.gather(1, ind.unsqueeze(1)).squeeze(1) * weights).mean()

                sp_log_probs = F.log_softmax(stage_pivot_logits, dim=-1)
                sp_loss = -(sp_log_probs.gather(1, sp.unsqueeze(1)).squeeze(1) * weights).mean()

                # MSE plan loss (weighted)
                plan_loss = (weights * (plan_pred - p).pow(2)).mean()

                policy_loss = (
                    1.0 * template_loss
                    + 0.5 * gate_loss
                    + 0.3 * ind_loss
                    + 0.3 * sp_loss
                    + 0.2 * plan_loss
                )

                self.policy_optimizer.zero_grad()
                policy_loss.backward()
                self.policy_optimizer.step()

                total_loss += policy_loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            self.history.append(avg_loss)
            if (epoch + 1) % 10 == 0:
                logger.info(f"AWAC epoch {epoch+1}/{epochs} | loss={avg_loss:.4f}")

        return self.history

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.policy.state_dict(), path)
        logger.info(f"AWAC model saved to {path}")

    def load(self, path: str | Path) -> None:
        self.policy.load_state_dict(torch.load(path, weights_only=True))
        self.policy.eval()
