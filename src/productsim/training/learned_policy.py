"""Learned policy wrapper: loads a trained model and acts as a BasePolicy."""

from __future__ import annotations

from random import Random
from typing import Literal

import torch
import torch.nn.functional as F

from productsim.policies.base import BasePolicy
from productsim.schemas.evidence import Doc
from productsim.schemas.product import ProductHidden
from productsim.schemas.state import PlannedStep, StageGateDecision, State, StrategyAction
from productsim.sim.action_registry import ALL_TEMPLATE_IDS, NUM_ACTIONS
from productsim.training.features import featurize_state
from productsim.training.networks import BCNetwork, CQLNetwork, MAX_INDICATIONS, MultiHeadQNetwork, NUM_STAGES, RewardModel, NUM_GATE_DECISIONS


_GATE_DECISIONS = ["go", "no_go", "pivot"]


class LearnedPolicy(BasePolicy):
    """Policy backed by a trained neural network."""

    def __init__(
        self,
        model_path: str,
        model_type: Literal["bc", "pref", "cql", "iql", "dqn"],
        hidden: int = 128,
        label: str | None = None,
    ) -> None:
        self.model_type = model_type
        self.name = label or f"learned_{model_type}"

        if model_type == "bc":
            self._model = BCNetwork(hidden=hidden)
        elif model_type in ("cql", "iql", "dqn"):
            self._model = MultiHeadQNetwork(hidden=hidden)
        elif model_type == "pref":
            self._model = RewardModel(hidden=hidden)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        self._model.load_state_dict(torch.load(model_path, weights_only=True))
        self._model.eval()

    def _select_indication_target(
        self,
        indication_logits: torch.Tensor,
        indication_names: list[str],
        current_indication: str,
    ) -> str | None:
        """Select target indication from indication head logits.

        Masks the current indication (pivot means switch) and invalid slots.
        Returns None if no valid alternative exists.
        """
        if len(indication_names) <= 1:
            return None

        scores = indication_logits.clone()

        # Mask invalid indication slots (beyond num_indications)
        for i in range(MAX_INDICATIONS):
            if i >= len(indication_names):
                scores[i] = float("-inf")

        # Mask current indication (pivot = switch to different)
        if current_indication in indication_names:
            current_idx = indication_names.index(current_indication)
            scores[current_idx] = float("-inf")

        best_idx = int(scores.argmax().item())
        if scores[best_idx] == float("-inf"):
            return None

        return indication_names[best_idx]

    def select_action(
        self,
        state: State,
        docs: list[Doc],
        rng: Random,
        hidden: ProductHidden | None = None,
    ) -> StrategyAction:
        features = featurize_state(state)
        available = set(state.program_tree.candidate_next_templates)

        indication_names = state.brief.indication_names
        current_indication = state.current_indication

        current_stage = state.program_tree.current_stage

        with torch.no_grad():
            s_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

            if self.model_type == "bc":
                template_logits, gate_logits, plan_length, indication_logits, stage_pivot_logits = self._model(s_tensor)
                scores = template_logits.squeeze(0)
                gate_idx = int(gate_logits.squeeze(0).argmax().item())
                pred_plan_len = max(0, min(3, int(round(plan_length.item()))))
                ind_logits = indication_logits.squeeze(0)
                sp_logits = stage_pivot_logits.squeeze(0)
            elif self.model_type in ("cql", "iql", "dqn"):
                q_values, gate_logits, plan_length, indication_logits, stage_pivot_logits = self._model(s_tensor)
                scores = q_values.squeeze(0)
                gate_idx = int(gate_logits.squeeze(0).argmax().item())
                pred_plan_len = max(0, min(3, int(round(plan_length.item()))))
                ind_logits = indication_logits.squeeze(0)
                sp_logits = stage_pivot_logits.squeeze(0)
            else:
                # Pref model: score each action, then get gate + indication + stage_pivot from best
                scores = torch.zeros(NUM_ACTIONS)
                for idx in range(NUM_ACTIONS):
                    a_oh = F.one_hot(torch.tensor(idx), NUM_ACTIONS).float().unsqueeze(0)
                    scores[idx] = self._model(s_tensor, a_oh).item()
                # Get gate, indication, stage_pivot logits from the best action
                best_a_oh = F.one_hot(scores.argmax(), NUM_ACTIONS).float().unsqueeze(0)
                _, gate_logits, indication_logits, stage_pivot_logits = self._model.forward_with_gate(s_tensor, best_a_oh)
                # Map 4-class pref gate (none=0, go=1, no_go=2, pivot=3) to 3-class
                pref_gate = int(gate_logits.squeeze(0).argmax().item())
                gate_idx = max(0, pref_gate - 1) if pref_gate > 0 else 0
                pred_plan_len = 0
                ind_logits = indication_logits.squeeze(0)
                sp_logits = stage_pivot_logits.squeeze(0)

        # Mask unavailable actions
        for i, tid in enumerate(ALL_TEMPLATE_IDS):
            if tid not in available:
                scores[i] = float("-inf")

        best_idx = int(scores.argmax().item())
        template_id = ALL_TEMPLATE_IDS[best_idx]

        citations = self._make_citations_from_dashboard(docs)

        gate_decision = None
        if gate_idx < len(_GATE_DECISIONS):
            decision = _GATE_DECISIONS[gate_idx]
            pivot_target_indication = None
            pivot_target_stage = None

            if decision == "go" and current_stage == 0:
                # Stage 0→1: entering an indication — use indication head
                # Don't mask current (there is none at stage 0)
                ind_scores = ind_logits.clone()
                for i in range(MAX_INDICATIONS):
                    if i >= len(indication_names):
                        ind_scores[i] = float("-inf")
                best_ind = int(ind_scores.argmax().item())
                if best_ind < len(indication_names):
                    pivot_target_indication = indication_names[best_ind]

            elif decision == "pivot" and current_stage > 0:
                pivot_target_indication = self._select_indication_target(
                    ind_logits, indication_names, current_indication,
                )
                # Stage pivot: mask stage 0 and stages >= current
                sp_scores = sp_logits.clone()
                sp_scores[0] = float("-inf")
                for i in range(NUM_STAGES):
                    if i >= current_stage:
                        sp_scores[i] = float("-inf")
                if sp_scores.max() > float("-inf"):
                    pivot_target_stage = int(sp_scores.argmax().item())
                else:
                    pivot_target_stage = max(1, current_stage - 1)

            gate_decision = StageGateDecision(
                gate_id=f"gate_stage_{current_stage}",
                decision=decision,  # type: ignore[arg-type]
                rationale=f"Learned {self.model_type} gate decision",
                citations=citations[:1] if citations else [],
                pivot_target_indication=pivot_target_indication,
                pivot_target_stage=pivot_target_stage,
            )

        future_plan = []
        if pred_plan_len > 0:
            sorted_indices = torch.argsort(scores, descending=True)
            for fi in range(1, pred_plan_len + 1):
                if fi < len(sorted_indices):
                    idx = int(sorted_indices[fi].item())
                    if scores[idx] > float("-inf"):
                        future_plan.append(PlannedStep(
                            template_id=ALL_TEMPLATE_IDS[idx],
                            rationale="Learned policy planned step",
                        ))

        stop_conditions = self._default_stop_conditions()

        return StrategyAction(
            action_id=self._make_action_id(),
            current_step=PlannedStep(
                template_id=template_id,
                rationale=f"Learned {self.model_type} policy selection",
            ),
            gate_decision=gate_decision,
            future_plan=future_plan,
            stop_conditions=stop_conditions,
            citations=citations,
            parameters={},
        )
