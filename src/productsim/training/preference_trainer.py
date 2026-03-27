"""Preference model trainer using Bradley-Terry loss."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from productsim.schemas.training import PreferencePair
from productsim.sim.action_registry import NUM_ACTIONS
from productsim.training.networks import RewardModel

logger = logging.getLogger("productsim")


class PreferenceTrainer:
    def __init__(
        self,
        hidden: int = 128,
        lr: float = 1e-3,
        seed: int = 42,
        lambda_gate: float = 0.5,
    ) -> None:
        torch.manual_seed(seed)
        self.model = RewardModel(hidden=hidden)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.seed = seed
        self.lambda_gate = lambda_gate
        self.history: list[float] = []

    def train(
        self,
        dataset: list[PreferencePair],
        epochs: int = 50,
        batch_size: int = 64,
    ) -> list[float]:
        states = torch.tensor([p.state_features for p in dataset], dtype=torch.float32)
        a_w = F.one_hot(
            torch.tensor([p.action_w_index for p in dataset], dtype=torch.long),
            NUM_ACTIONS,
        ).float()
        a_l = F.one_hot(
            torch.tensor([p.action_l_index for p in dataset], dtype=torch.long),
            NUM_ACTIONS,
        ).float()
        gate_w = torch.tensor([p.gate_w_index for p in dataset], dtype=torch.long)
        gate_l = torch.tensor([p.gate_l_index for p in dataset], dtype=torch.long)
        ind_w = torch.tensor([p.indication_w_index for p in dataset], dtype=torch.long)
        ind_l = torch.tensor([p.indication_l_index for p in dataset], dtype=torch.long)
        sp_w = torch.tensor([p.stage_pivot_w for p in dataset], dtype=torch.long)
        sp_l = torch.tensor([p.stage_pivot_l for p in dataset], dtype=torch.long)

        ds = TensorDataset(states, a_w, a_l, gate_w, gate_l, ind_w, ind_l, sp_w, sp_l)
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
            for s_batch, aw_batch, al_batch, gw_batch, gl_batch, iw_batch, il_batch, spw_batch, spl_batch in loader:
                r_w, gate_w_logits, ind_w_logits, sp_w_logits = self.model.forward_with_gate(s_batch, aw_batch)
                r_l, gate_l_logits, ind_l_logits, sp_l_logits = self.model.forward_with_gate(s_batch, al_batch)

                # Bradley-Terry preference loss
                bt_loss = -F.logsigmoid(r_w - r_l).mean()

                # Auxiliary gate cross-entropy loss
                gate_loss = (
                    F.cross_entropy(gate_w_logits, gw_batch)
                    + F.cross_entropy(gate_l_logits, gl_batch)
                ) * 0.5

                # Auxiliary indication cross-entropy loss
                indication_loss = (
                    F.cross_entropy(ind_w_logits, iw_batch)
                    + F.cross_entropy(ind_l_logits, il_batch)
                ) * 0.5

                # Auxiliary stage pivot cross-entropy loss
                stage_pivot_loss = (
                    F.cross_entropy(sp_w_logits, spw_batch)
                    + F.cross_entropy(sp_l_logits, spl_batch)
                ) * 0.5

                loss = bt_loss + self.lambda_gate * gate_loss + 0.3 * indication_loss + 0.3 * stage_pivot_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            self.history.append(avg_loss)
            if (epoch + 1) % 10 == 0:
                logger.info(f"Pref epoch {epoch+1}/{epochs} | loss={avg_loss:.4f}")

        return self.history

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info(f"Preference model saved to {path}")

    def load(self, path: str | Path) -> None:
        self.model.load_state_dict(torch.load(path, weights_only=True))
        self.model.eval()
