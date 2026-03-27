"""Decision Transformer trainer: converts trajectories to sequences and trains."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from productsim.schemas.state import Trajectory
from productsim.sim.action_registry import ALL_TEMPLATE_IDS
from productsim.training.decision_transformer import DecisionTransformer
from productsim.training.features import featurize_state

logger = logging.getLogger("productsim")

_GATE_MAP = {"go": 0, "no_go": 1, "pivot": 2}


def _trajectory_to_sequences(
    traj: Trajectory,
    context_len: int,
) -> list[dict[str, np.ndarray]]:
    """Convert a trajectory into training sequences.

    For each trajectory, compute return-to-go at each step and create
    sliding windows of length context_len.
    """
    transitions = traj.transitions
    if not transitions:
        return []

    T = len(transitions)
    rewards = [t.reward for t in transitions]

    # Compute return-to-go: R_t = sum_{t'=t}^{T-1} reward_{t'}
    rtgs = np.zeros(T, dtype=np.float32)
    running = 0.0
    for t in reversed(range(T)):
        running += rewards[t]
        rtgs[t] = running

    # Extract per-step features
    states = np.array([featurize_state(t.state) for t in transitions], dtype=np.float32)

    action_ids = []
    gate_ids = []
    indication_ids = []
    stage_pivot_ids = []
    plan_lens = []

    indication_names = transitions[0].state.brief.indication_names if transitions else []

    for t in transitions:
        # Action index
        tid = t.action.current_step.template_id
        action_ids.append(ALL_TEMPLATE_IDS.index(tid) if tid in ALL_TEMPLATE_IDS else 0)

        # Gate decision index
        if t.action.gate_decision:
            gate_ids.append(_GATE_MAP.get(t.action.gate_decision.decision, 0))
        else:
            gate_ids.append(0)  # "go" as default

        # Indication target index
        ind_idx = 0
        if t.action.gate_decision and t.action.gate_decision.pivot_target_indication:
            pti = t.action.gate_decision.pivot_target_indication
            if pti in indication_names:
                ind_idx = indication_names.index(pti)
        elif t.state.current_indication and t.state.current_indication in indication_names:
            ind_idx = indication_names.index(t.state.current_indication)
        indication_ids.append(ind_idx)

        # Stage pivot target
        sp = 1
        if t.action.gate_decision and t.action.gate_decision.pivot_target_stage is not None:
            sp = max(1, min(4, t.action.gate_decision.pivot_target_stage))
        elif t.action.gate_decision and t.action.gate_decision.decision == "pivot":
            sp = max(1, t.state.program_tree.current_stage - 1)
        stage_pivot_ids.append(sp)

        plan_lens.append(len(t.action.future_plan))

    actions = np.array(action_ids, dtype=np.int64)
    gates = np.array(gate_ids, dtype=np.int64)
    indications = np.array(indication_ids, dtype=np.int64)
    stage_pivots = np.array(stage_pivot_ids, dtype=np.int64)
    plans = np.array(plan_lens, dtype=np.float32)

    # Create sequences (sliding window with padding for short trajectories)
    sequences = []
    for start in range(max(1, T - context_len + 1)):
        end = min(start + context_len, T)
        seq_len = end - start

        # Pad to context_len if needed
        pad_len = context_len - seq_len

        seq_rtgs = np.pad(rtgs[start:end], (pad_len, 0), constant_values=0)
        seq_states = np.pad(states[start:end], ((pad_len, 0), (0, 0)), constant_values=0)
        seq_actions = np.pad(actions[start:end], (pad_len, 0), constant_values=0)
        seq_gates = np.pad(gates[start:end], (pad_len, 0), constant_values=0)
        seq_indications = np.pad(indications[start:end], (pad_len, 0), constant_values=0)
        seq_stage_pivots = np.pad(stage_pivots[start:end], (pad_len, 0), constant_values=1)
        seq_plans = np.pad(plans[start:end], (pad_len, 0), constant_values=0)
        seq_timesteps = np.arange(context_len, dtype=np.int64)
        seq_mask = np.zeros(context_len, dtype=np.float32)
        seq_mask[pad_len:] = 1.0  # 1 for real tokens, 0 for padding

        sequences.append({
            "rtgs": seq_rtgs,
            "states": seq_states,
            "actions": seq_actions,
            "gates": seq_gates,
            "indications": seq_indications,
            "stage_pivots": seq_stage_pivots,
            "plans": seq_plans,
            "timesteps": seq_timesteps,
            "mask": seq_mask,
        })

    return sequences


class DTTrainer:
    """Decision Transformer trainer."""

    def __init__(
        self,
        hidden: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        context_len: int = 20,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.context_len = context_len
        self.model = DecisionTransformer(
            hidden=hidden,
            n_layers=n_layers,
            n_heads=n_heads,
            context_len=context_len,
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay,
        )
        self.seed = seed
        self.history: list[float] = []

    def train(
        self,
        trajectories: list[Trajectory],
        epochs: int = 50,
        batch_size: int = 32,
    ) -> list[float]:
        """Train on trajectory sequences."""
        # Build sequences from all trajectories
        all_sequences: list[dict[str, np.ndarray]] = []
        for traj in trajectories:
            all_sequences.extend(_trajectory_to_sequences(traj, self.context_len))

        if not all_sequences:
            logger.warning("No training sequences generated")
            return []

        logger.info(f"DT training: {len(all_sequences)} sequences from {len(trajectories)} trajectories")

        # Stack into tensors
        rtgs = torch.tensor(np.array([s["rtgs"] for s in all_sequences]), dtype=torch.float32)
        states = torch.tensor(np.array([s["states"] for s in all_sequences]), dtype=torch.float32)
        actions = torch.tensor(np.array([s["actions"] for s in all_sequences]), dtype=torch.long)
        gates = torch.tensor(np.array([s["gates"] for s in all_sequences]), dtype=torch.long)
        indications = torch.tensor(np.array([s["indications"] for s in all_sequences]), dtype=torch.long)
        stage_pivots = torch.tensor(np.array([s["stage_pivots"] for s in all_sequences]), dtype=torch.long)
        plans = torch.tensor(np.array([s["plans"] for s in all_sequences]), dtype=torch.float32)
        timesteps = torch.tensor(np.array([s["timesteps"] for s in all_sequences]), dtype=torch.long)
        masks = torch.tensor(np.array([s["mask"] for s in all_sequences]), dtype=torch.float32)

        ds = torch.utils.data.TensorDataset(
            rtgs, states, actions, gates, indications, stage_pivots, plans, timesteps, masks,
        )
        loader = torch.utils.data.DataLoader(
            ds, batch_size=batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )

        self.model.train()
        self.history = []

        for epoch in range(epochs):
            total_loss = 0.0
            n_batches = 0

            for batch in loader:
                b_rtgs, b_states, b_actions, b_gates, b_ind, b_sp, b_plans, b_ts, b_mask = batch

                action_logits, gate_logits, plan_pred, ind_logits, sp_logits = self.model(
                    b_rtgs, b_states, b_actions, b_ts,
                )

                # Masked losses (only on real tokens)
                mask = b_mask.unsqueeze(-1)  # (B, T, 1) for broadcasting

                # Action CE loss
                action_loss = F.cross_entropy(
                    action_logits.reshape(-1, action_logits.shape[-1]),
                    b_actions.reshape(-1),
                    reduction="none",
                ).reshape(b_mask.shape) * b_mask
                action_loss = action_loss.sum() / b_mask.sum().clamp(min=1)

                # Gate CE loss
                gate_loss = F.cross_entropy(
                    gate_logits.reshape(-1, gate_logits.shape[-1]),
                    b_gates.reshape(-1),
                    reduction="none",
                ).reshape(b_mask.shape) * b_mask
                gate_loss = gate_loss.sum() / b_mask.sum().clamp(min=1)

                # Indication CE loss
                ind_loss = F.cross_entropy(
                    ind_logits.reshape(-1, ind_logits.shape[-1]),
                    b_ind.reshape(-1),
                    reduction="none",
                ).reshape(b_mask.shape) * b_mask
                ind_loss = ind_loss.sum() / b_mask.sum().clamp(min=1)

                # Stage pivot CE loss
                sp_loss = F.cross_entropy(
                    sp_logits.reshape(-1, sp_logits.shape[-1]),
                    b_sp.reshape(-1),
                    reduction="none",
                ).reshape(b_mask.shape) * b_mask
                sp_loss = sp_loss.sum() / b_mask.sum().clamp(min=1)

                # Plan MSE loss
                plan_loss = ((plan_pred - b_plans).pow(2) * b_mask).sum() / b_mask.sum().clamp(min=1)

                loss = (
                    1.0 * action_loss
                    + 0.5 * gate_loss
                    + 0.3 * ind_loss
                    + 0.3 * sp_loss
                    + 0.2 * plan_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            self.history.append(avg_loss)
            if (epoch + 1) % 10 == 0:
                logger.info(f"DT epoch {epoch+1}/{epochs} | loss={avg_loss:.4f}")

        return self.history

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info(f"DT model saved to {path}")

    def load(self, path: str | Path) -> None:
        self.model.load_state_dict(torch.load(path, weights_only=True))
        self.model.eval()
