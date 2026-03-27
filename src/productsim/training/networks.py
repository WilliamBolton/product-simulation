"""Neural network architectures for BC (multi-head), preference, and CQL."""

from __future__ import annotations

import torch
import torch.nn as nn

from productsim.sim.action_registry import NUM_ACTIONS
from productsim.training.features import STATE_DIM

NUM_GATE_DECISIONS = 3
MAX_INDICATIONS = 4
NUM_STAGES = 5  # stages 0-4


class BCNetwork(nn.Module):
    """Multi-head behavior cloning: state -> (template, gate, plan, indication, stage_pivot)."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = NUM_ACTIONS,
        gate_dim: int = NUM_GATE_DECISIONS,
        indication_dim: int = MAX_INDICATIONS,
        stage_dim: int = NUM_STAGES,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Dropout(0.1),
        )
        self.template_head = nn.Linear(hidden, action_dim)
        self.gate_head = nn.Linear(hidden, gate_dim)
        self.plan_head = nn.Linear(hidden, 1)
        self.indication_head = nn.Linear(hidden, indication_dim)
        self.stage_pivot_head = nn.Linear(hidden, stage_dim)

    def forward(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(state)
        template_logits = self.template_head(h)
        gate_logits = self.gate_head(h)
        plan_length = self.plan_head(h).squeeze(-1)
        indication_logits = self.indication_head(h)
        stage_pivot_logits = self.stage_pivot_head(h)
        return template_logits, gate_logits, plan_length, indication_logits, stage_pivot_logits


NUM_PREF_GATE_DECISIONS = 4  # none, go, no_go, pivot


class RewardModel(nn.Module):
    """Bradley-Terry preference model with auxiliary gate, indication, and stage_pivot heads.

    (state, action_onehot) -> scalar reward, and optionally gate/indication/stage_pivot logits.
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = NUM_ACTIONS,
        gate_dim: int = NUM_PREF_GATE_DECISIONS,
        indication_dim: int = MAX_INDICATIONS,
        stage_dim: int = NUM_STAGES,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.action_embed = nn.Linear(action_dim, 32)
        self.trunk = nn.Sequential(
            nn.Linear(state_dim + 32, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
        )
        self.reward_head = nn.Linear(hidden, 1)
        self.gate_head = nn.Linear(hidden, gate_dim)
        self.indication_head = nn.Linear(hidden, indication_dim)
        self.stage_pivot_head = nn.Linear(hidden, stage_dim)

    def forward(self, state: torch.Tensor, action_onehot: torch.Tensor) -> torch.Tensor:
        """Return scalar reward (backward compatible)."""
        a_emb = self.action_embed(action_onehot)
        x = torch.cat([state, a_emb], dim=-1)
        h = self.trunk(x)
        return self.reward_head(h)

    def forward_with_gate(
        self, state: torch.Tensor, action_onehot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (reward_scalar, gate_logits, indication_logits, stage_pivot_logits)."""
        a_emb = self.action_embed(action_onehot)
        x = torch.cat([state, a_emb], dim=-1)
        h = self.trunk(x)
        return self.reward_head(h), self.gate_head(h), self.indication_head(h), self.stage_pivot_head(h)


class CQLNetwork(nn.Module):
    """Conservative Q-Learning (legacy single-head): state -> Q-values only."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = NUM_ACTIONS,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class MultiHeadQNetwork(nn.Module):
    """Q-network with auxiliary gate, plan, indication, and stage_pivot heads (for CQL/IQL/DQN)."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = NUM_ACTIONS,
        gate_dim: int = NUM_GATE_DECISIONS,
        indication_dim: int = MAX_INDICATIONS,
        stage_dim: int = NUM_STAGES,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
        )
        self.q_head = nn.Linear(hidden, action_dim)
        self.gate_head = nn.Linear(hidden, gate_dim)
        self.plan_head = nn.Linear(hidden, 1)
        self.indication_head = nn.Linear(hidden, indication_dim)
        self.stage_pivot_head = nn.Linear(hidden, stage_dim)

    def forward(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(state)
        q_values = self.q_head(h)
        gate_logits = self.gate_head(h)
        plan_length = self.plan_head(h).squeeze(-1)
        indication_logits = self.indication_head(h)
        stage_pivot_logits = self.stage_pivot_head(h)
        return q_values, gate_logits, plan_length, indication_logits, stage_pivot_logits


class ValueNetwork(nn.Module):
    """State value network V(s) for IQL expectile regression."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)
