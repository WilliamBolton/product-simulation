"""Decision Transformer: sequence model conditioned on return-to-go.

Predicts action + gate + indication + stage_pivot + plan length at each step,
given (return_to_go, state, action) history.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from productsim.sim.action_registry import NUM_ACTIONS
from productsim.training.features import STATE_DIM
from productsim.training.networks import MAX_INDICATIONS, NUM_GATE_DECISIONS, NUM_STAGES


class DecisionTransformer(nn.Module):
    """Causal transformer over (R, s, a) sequences with multi-head outputs."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = NUM_ACTIONS,
        gate_dim: int = NUM_GATE_DECISIONS,
        indication_dim: int = MAX_INDICATIONS,
        stage_dim: int = NUM_STAGES,
        hidden: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        context_len: int = 20,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.context_len = context_len

        # Embeddings for the 3 token types per timestep
        self.rtg_embed = nn.Linear(1, hidden)
        self.state_embed = nn.Linear(state_dim, hidden)
        self.action_embed = nn.Embedding(action_dim, hidden)

        # Positional encoding: one per timestep (shared across R, s, a)
        self.pos_embed = nn.Embedding(context_len, hidden)

        # Token type embedding (0=rtg, 1=state, 2=action)
        self.token_type_embed = nn.Embedding(3, hidden)

        self.ln = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

        # Transformer blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Multi-head output (predict from state tokens)
        self.action_head = nn.Linear(hidden, action_dim)
        self.gate_head = nn.Linear(hidden, gate_dim)
        self.plan_head = nn.Linear(hidden, 1)
        self.indication_head = nn.Linear(hidden, indication_dim)
        self.stage_pivot_head = nn.Linear(hidden, stage_dim)

    def forward(
        self,
        rtgs: torch.Tensor,       # (B, T)
        states: torch.Tensor,      # (B, T, state_dim)
        actions: torch.Tensor,     # (B, T) long
        timesteps: torch.Tensor,   # (B, T) long
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass. Returns predictions for the action at each timestep.

        The sequence is interleaved as [R_0, s_0, a_0, R_1, s_1, a_1, ...].
        We predict action from the state token position.

        Returns: (action_logits, gate_logits, plan_pred, indication_logits, stage_pivot_logits)
            all of shape (B, T, dim).
        """
        B, T = states.shape[:2]

        # Embed each token type
        rtg_tokens = self.rtg_embed(rtgs.unsqueeze(-1))       # (B, T, H)
        state_tokens = self.state_embed(states)                 # (B, T, H)
        action_tokens = self.action_embed(actions)              # (B, T, H)

        # Add positional embeddings (same pos for all 3 tokens at same timestep)
        pos = self.pos_embed(timesteps)  # (B, T, H)
        rtg_tokens = rtg_tokens + pos + self.token_type_embed(torch.zeros(B, T, dtype=torch.long, device=states.device))
        state_tokens = state_tokens + pos + self.token_type_embed(torch.ones(B, T, dtype=torch.long, device=states.device))
        action_tokens = action_tokens + pos + self.token_type_embed(torch.full((B, T), 2, dtype=torch.long, device=states.device))

        # Interleave: [R_0, s_0, a_0, R_1, s_1, a_1, ...]
        # Shape: (B, 3*T, H)
        seq = torch.stack([rtg_tokens, state_tokens, action_tokens], dim=2).reshape(B, 3 * T, self.hidden)
        seq = self.ln(self.drop(seq))

        # Causal mask: each token can only attend to itself and earlier tokens
        seq_len = 3 * T
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=states.device, dtype=torch.bool),
            diagonal=1,
        )

        out = self.transformer(seq, mask=causal_mask, is_causal=True)

        # Extract state token positions (indices 1, 4, 7, ...) = 3*t + 1
        state_indices = torch.arange(T, device=states.device) * 3 + 1
        state_out = out[:, state_indices]  # (B, T, H)

        # Multi-head predictions
        action_logits = self.action_head(state_out)         # (B, T, action_dim)
        gate_logits = self.gate_head(state_out)             # (B, T, gate_dim)
        plan_pred = self.plan_head(state_out).squeeze(-1)   # (B, T)
        indication_logits = self.indication_head(state_out) # (B, T, indication_dim)
        stage_pivot_logits = self.stage_pivot_head(state_out)  # (B, T, stage_dim)

        return action_logits, gate_logits, plan_pred, indication_logits, stage_pivot_logits
