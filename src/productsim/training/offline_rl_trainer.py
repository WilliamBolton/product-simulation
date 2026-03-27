"""Conservative Q-Learning (CQL) offline RL trainer with multi-head outputs."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from productsim.schemas.training import OfflineRLTransition
from productsim.training.networks import MultiHeadQNetwork

logger = logging.getLogger("productsim")


class CQLTrainer:
    def __init__(
        self,
        hidden: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        alpha_cql: float = 1.0,
        tau: float = 0.005,
        lambda_gate: float = 0.5,
        lambda_plan: float = 0.2,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.q_net = MultiHeadQNetwork(hidden=hidden)
        self.q_target = MultiHeadQNetwork(hidden=hidden)
        self.q_target.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.gamma = gamma
        self.alpha_cql = alpha_cql
        self.tau = tau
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
        self.history = []

        for epoch in range(epochs):
            total_loss = 0.0
            n_batches = 0

            for s, a, r, s_next, d, g, ind, sp, p in loader:
                q_all, gate_logits, plan_pred, indication_logits, stage_pivot_logits = self.q_net(s)
                q_taken = q_all.gather(1, a.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    q_next_all, _, _, _, _ = self.q_target(s_next)
                    q_next_max = q_next_all.max(dim=1).values
                    target = r + self.gamma * (1 - d) * q_next_max

                # Primary CQL loss
                td_loss = F.mse_loss(q_taken, target)
                cql_reg = (torch.logsumexp(q_all, dim=1) - q_taken).mean()

                # Auxiliary supervised losses
                gate_loss = F.cross_entropy(gate_logits, g)
                indication_loss = F.cross_entropy(indication_logits, ind)
                stage_pivot_loss = F.cross_entropy(stage_pivot_logits, sp)
                plan_loss = F.mse_loss(plan_pred, p)

                loss = (
                    td_loss
                    + self.alpha_cql * cql_reg
                    + self.lambda_gate * gate_loss
                    + 0.3 * indication_loss
                    + 0.3 * stage_pivot_loss
                    + self.lambda_plan * plan_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                with torch.no_grad():
                    for param, tp in zip(self.q_net.parameters(), self.q_target.parameters()):
                        tp.data.copy_(self.tau * param.data + (1 - self.tau) * tp.data)

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            self.history.append(avg_loss)
            if (epoch + 1) % 10 == 0:
                logger.info(f"CQL epoch {epoch+1}/{epochs} | loss={avg_loss:.4f}")

        return self.history

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.q_net.state_dict(), path)
        logger.info(f"CQL model saved to {path}")

    def load(self, path: str | Path) -> None:
        self.q_net.load_state_dict(torch.load(path, weights_only=True))
        self.q_net.eval()
