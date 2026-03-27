"""Behavior cloning trainer with multi-head loss."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from productsim.schemas.training import BCExample
from productsim.training.networks import BCNetwork

logger = logging.getLogger("productsim")


class BCTrainer:
    def __init__(
        self,
        hidden: int = 128,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.model = BCNetwork(hidden=hidden)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.template_loss_fn = nn.CrossEntropyLoss()
        self.gate_loss_fn = nn.CrossEntropyLoss()
        self.indication_loss_fn = nn.CrossEntropyLoss()
        self.stage_pivot_loss_fn = nn.CrossEntropyLoss()
        self.plan_loss_fn = nn.MSELoss()
        self.seed = seed
        self.history: list[float] = []

    def train(
        self,
        dataset: list[BCExample],
        epochs: int = 50,
        batch_size: int = 64,
    ) -> list[float]:
        states = torch.tensor([ex.state_features for ex in dataset], dtype=torch.float32)
        actions = torch.tensor([ex.action_index for ex in dataset], dtype=torch.long)
        gates = torch.tensor([ex.gate_decision_index for ex in dataset], dtype=torch.long)
        indications = torch.tensor([ex.indication_target_index for ex in dataset], dtype=torch.long)
        stage_pivots = torch.tensor([ex.stage_pivot_target for ex in dataset], dtype=torch.long)
        plan_lengths = torch.tensor(
            [ex.future_plan_length for ex in dataset], dtype=torch.float32
        )

        ds = TensorDataset(states, actions, gates, indications, stage_pivots, plan_lengths)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )

        self.model.train()
        self.history = []

        for epoch in range(epochs):
            total_loss = 0.0
            n_batches = 0
            for s_batch, a_batch, g_batch, i_batch, sp_batch, p_batch in loader:
                template_logits, gate_logits, plan_pred, indication_logits, stage_pivot_logits = self.model(s_batch)

                loss_template = self.template_loss_fn(template_logits, a_batch)
                loss_gate = self.gate_loss_fn(gate_logits, g_batch)
                loss_indication = self.indication_loss_fn(indication_logits, i_batch)
                loss_stage_pivot = self.stage_pivot_loss_fn(stage_pivot_logits, sp_batch)
                loss_plan = self.plan_loss_fn(plan_pred, p_batch)

                loss = (
                    1.0 * loss_template
                    + 0.5 * loss_gate
                    + 0.3 * loss_indication
                    + 0.3 * loss_stage_pivot
                    + 0.2 * loss_plan
                )

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            self.history.append(avg_loss)
            if (epoch + 1) % 10 == 0:
                logger.info(f"BC epoch {epoch+1}/{epochs} | loss={avg_loss:.4f}")

        return self.history

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info(f"BC model saved to {path}")

    def load(self, path: str | Path) -> None:
        self.model.load_state_dict(torch.load(path, weights_only=True))
        self.model.eval()
