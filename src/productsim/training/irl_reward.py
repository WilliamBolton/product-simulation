"""IRL reward network: learns reward from expert demonstrations via MaxEnt IRL."""

from __future__ import annotations

import torch
import torch.nn as nn

from productsim.sim.action_registry import NUM_ACTIONS
from productsim.training.features import STATE_DIM


class IRLRewardModel(nn.Module):
    """Reward model trained via Maximum Entropy IRL.

    Same trunk architecture as RewardModel but without auxiliary heads.
    IRL is purely about recovering the scalar reward signal from expert demos.
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = NUM_ACTIONS,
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

    def forward(self, state: torch.Tensor, action_onehot: torch.Tensor) -> torch.Tensor:
        """Return scalar reward r_θ(s, a).

        Args:
            state: (batch, state_dim) featurized state
            action_onehot: (batch, action_dim) one-hot action

        Returns:
            (batch, 1) scalar reward predictions
        """
        a_emb = self.action_embed(action_onehot)
        x = torch.cat([state, a_emb], dim=-1)
        h = self.trunk(x)
        return self.reward_head(h)
