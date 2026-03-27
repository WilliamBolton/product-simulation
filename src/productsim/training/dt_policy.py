"""Decision Transformer policy: maintains rolling context and predicts actions."""

from __future__ import annotations

import logging
import uuid
from random import Random

import numpy as np
import torch
import torch.nn.functional as F

from productsim.policies.base import BasePolicy
from productsim.schemas.evidence import Citation, Doc
from productsim.schemas.product import ProductHidden
from productsim.schemas.state import (
    PlannedStep,
    StageGateDecision,
    State,
    StopCondition,
    StrategyAction,
)
from productsim.sim.action_registry import ALL_TEMPLATE_IDS, NUM_ACTIONS
from productsim.training.decision_transformer import DecisionTransformer
from productsim.training.features import STATE_DIM, featurize_state
from productsim.training.networks import MAX_INDICATIONS, NUM_STAGES

logger = logging.getLogger("productsim")

_GATE_DECISIONS = ["go", "no_go", "pivot"]


class DTPolicy(BasePolicy):
    """Policy wrapper for Decision Transformer inference."""

    name = "dt"

    def __init__(
        self,
        model_path: str,
        hidden: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        context_len: int = 20,
        target_return: float = 5.0,
        label: str = "dt",
    ) -> None:
        self.context_len = context_len
        self.target_return = target_return
        self._label = label

        self.model = DecisionTransformer(
            hidden=hidden, n_layers=n_layers, n_heads=n_heads, context_len=context_len,
        )
        self.model.load_state_dict(torch.load(model_path, weights_only=True))
        self.model.eval()

        # Rolling context
        self._rtgs: list[float] = []
        self._states: list[np.ndarray] = []
        self._actions: list[int] = []
        self._cumulative_reward: float = 0.0

    @property
    def name(self) -> str:  # type: ignore[override]
        return self._label

    def reset(self) -> None:
        """Reset context for a new episode."""
        self._rtgs = []
        self._states = []
        self._actions = []
        self._cumulative_reward = 0.0

    def select_action(
        self,
        state: State,
        docs: list[Doc],
        rng: Random,
        hidden: ProductHidden | None = None,
    ) -> StrategyAction:
        # Auto-reset at the start of each episode
        if state.step == 0:
            self.reset()

        features = featurize_state(state)

        # Compute return-to-go
        rtg = self.target_return - self._cumulative_reward

        # Add current state to context
        self._rtgs.append(rtg)
        self._states.append(features)

        # If first step, add a dummy previous action
        if len(self._actions) < len(self._states) - 1:
            self._actions.append(0)
        # Pad actions to match states length (predict current action)
        while len(self._actions) < len(self._states):
            self._actions.append(0)

        # Truncate to context_len
        T = min(len(self._states), self.context_len)
        rtgs = self._rtgs[-T:]
        state_list = self._states[-T:]
        action_list = self._actions[-T:]

        # Pad if shorter than context_len
        pad = self.context_len - T
        rtgs_arr = np.pad(np.array(rtgs, dtype=np.float32), (pad, 0), constant_values=0)
        states_arr = np.pad(np.array(state_list, dtype=np.float32), ((pad, 0), (0, 0)), constant_values=0)
        actions_arr = np.pad(np.array(action_list, dtype=np.int64), (pad, 0), constant_values=0)
        timesteps_arr = np.arange(self.context_len, dtype=np.int64)

        with torch.no_grad():
            rtgs_t = torch.tensor(rtgs_arr, dtype=torch.float32).unsqueeze(0)
            states_t = torch.tensor(states_arr, dtype=torch.float32).unsqueeze(0)
            actions_t = torch.tensor(actions_arr, dtype=torch.long).unsqueeze(0)
            timesteps_t = torch.tensor(timesteps_arr, dtype=torch.long).unsqueeze(0)

            action_logits, gate_logits, plan_pred, ind_logits, sp_logits = self.model(
                rtgs_t, states_t, actions_t, timesteps_t,
            )

            # Use predictions from the last real timestep
            last_idx = self.context_len - 1
            al = action_logits[0, last_idx]  # (action_dim,)
            gl = gate_logits[0, last_idx]
            pl = plan_pred[0, last_idx]
            il = ind_logits[0, last_idx]
            sl = sp_logits[0, last_idx]

        # Mask unavailable actions
        available = set(state.program_tree.candidate_next_templates)
        for i, tid in enumerate(ALL_TEMPLATE_IDS):
            if tid not in available:
                al[i] = float("-inf")

        action_idx = int(al.argmax().item())
        template_id = ALL_TEMPLATE_IDS[action_idx]

        # Update context with chosen action
        self._actions[-1] = action_idx

        # Gate decision
        gate_idx = int(gl.argmax().item())
        current_stage = state.program_tree.current_stage
        indication_names = state.brief.indication_names
        num_indications = len(indication_names)

        # Indication index (masked)
        ind_scores = il.clone()
        for i in range(MAX_INDICATIONS):
            if i >= num_indications:
                ind_scores[i] = float("-inf")
        indication_idx = int(ind_scores.argmax().item())

        # Stage pivot (masked)
        sp_scores = sl.clone()
        sp_scores[0] = float("-inf")
        for i in range(NUM_STAGES):
            if i >= current_stage:
                sp_scores[i] = float("-inf")
        if sp_scores.max() == float("-inf"):
            stage_pivot_idx = 1
        else:
            stage_pivot_idx = int(sp_scores.argmax().item())

        plan_len = max(0, min(3, int(round(pl.item()))))

        # Build gate decision
        gate_decision = None
        if gate_idx < len(_GATE_DECISIONS):
            pivot_target_indication = None
            pivot_target_stage = None
            decision = _GATE_DECISIONS[gate_idx]

            if decision == "go" and current_stage == 0 and indication_names:
                if indication_idx < len(indication_names):
                    pivot_target_indication = indication_names[indication_idx]
            elif decision == "pivot" and indication_names:
                if indication_idx < len(indication_names):
                    target_name = indication_names[indication_idx]
                    if target_name != state.current_indication:
                        pivot_target_indication = target_name
                pivot_target_stage = max(1, min(stage_pivot_idx, current_stage - 1)) if current_stage > 1 else 1

            citations = self._make_citations_from_dashboard(docs)
            gate_decision = StageGateDecision(
                gate_id=f"gate_stage_{current_stage}",
                decision=decision,
                rationale="DT gate decision",
                citations=citations[:1] if citations else [],
                pivot_target_indication=pivot_target_indication,
                pivot_target_stage=pivot_target_stage,
            )

        # Future plan from top-k actions
        future_plan: list[PlannedStep] = []
        if plan_len > 0:
            scores = al.clone()
            sorted_indices = torch.argsort(scores, descending=True)
            for fi in range(1, plan_len + 1):
                if fi < len(sorted_indices):
                    idx = int(sorted_indices[fi].item())
                    if scores[idx] > float("-inf"):
                        future_plan.append(PlannedStep(
                            template_id=ALL_TEMPLATE_IDS[idx],
                            rationale="DT planned step",
                        ))

        stop_conditions = self._default_stop_conditions()
        citations = self._make_citations_from_dashboard(docs)

        return StrategyAction(
            action_id=self._make_action_id(),
            current_step=PlannedStep(template_id=template_id, rationale="DT policy selection"),
            gate_decision=gate_decision,
            future_plan=future_plan,
            stop_conditions=stop_conditions,
            citations=citations,
            parameters={},
        )

    def update_reward(self, reward: float) -> None:
        """Call after each step to update cumulative reward for return-to-go."""
        self._cumulative_reward += reward
