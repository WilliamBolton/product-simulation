"""Random policy: uniform sampling from available templates with random strategy."""

from __future__ import annotations

from random import Random

from productsim.schemas.evidence import Doc
from productsim.schemas.product import ProductHidden
from productsim.schemas.state import PlannedStep, StageGateDecision, State, StopCondition, StrategyAction
from productsim.policies.base import BasePolicy
from productsim.sim.action_registry import ALL_TEMPLATE_IDS


class RandomPolicy(BasePolicy):
    name = "random"

    def select_action(
        self,
        state: State,
        docs: list[Doc],
        rng: Random,
        hidden: ProductHidden | None = None,
    ) -> StrategyAction:
        available = state.program_tree.candidate_next_templates
        template_id = rng.choice(available)

        citations = self._make_citations_from_dashboard(docs)

        # Random future plan (1-3 steps)
        num_future = rng.randint(1, 3)
        future_plan = [
            PlannedStep(
                template_id=rng.choice(ALL_TEMPLATE_IDS),
                rationale="Random plan",
            )
            for _ in range(num_future)
        ]

        # Random gate decision
        gate_decision = None
        current_stage = state.program_tree.current_stage

        if current_stage == 0:
            # Stage 0: always "go" to enter an indication (random choice)
            target_ind = rng.choice(state.brief.indication_names) if state.brief.indication_names else None
            gate_decision = StageGateDecision(
                gate_id=f"gate_stage_0",
                decision="go",
                rationale="Random: entering indication from stage 0",
                citations=citations[:1] if citations else [],
                pivot_target_indication=target_ind,
            )
        elif rng.random() < 0.3:
            decision = rng.choice(["go", "no_go", "pivot"])
            pivot_target_ind = None
            pivot_target_stage = None
            if decision == "pivot":
                if state.brief.num_indications > 1 and rng.random() < 0.5:
                    other_inds = [n for n in state.brief.indication_names if n != state.current_indication]
                    if other_inds:
                        pivot_target_ind = rng.choice(other_inds)
                # Random stage target: 1 to current_stage-1 (never 0)
                if current_stage > 1:
                    pivot_target_stage = rng.randint(1, current_stage - 1)
                else:
                    pivot_target_stage = 1
            gate_decision = StageGateDecision(
                gate_id=f"gate_stage_{current_stage}",
                decision=decision,
                rationale="Random gate decision",
                citations=citations[:1] if citations else [],
                pivot_target_indication=pivot_target_ind,
                pivot_target_stage=pivot_target_stage,
            )

        # Random stop conditions with metric-aware threshold ranges
        _threshold_ranges: dict[str, tuple[float, float]] = {
            "conversion_rate": (0.3, 0.9),
            "churn_rate": (0.3, 0.9),
            "revenue": (1_000_000, 10_000_000),
            "market_size": (5_000_000, 50_000_000),
            "pop_benefit": (1_000_000, 10_000_000),
            "profit": (1_000_000, 10_000_000),
        }
        metric = rng.choice(list(_threshold_ranges.keys()))
        lo, hi = _threshold_ranges[metric]
        stop_conditions = [
            StopCondition(
                metric=metric,
                operator=rng.choice([">", "<"]),
                threshold=round(rng.uniform(lo, hi), 2),
                action_if_triggered=rng.choice(["stop_program", "pivot_to_retention", "skip"]),
            )
        ]

        return StrategyAction(
            action_id=self._make_action_id(),
            current_step=PlannedStep(
                template_id=template_id,
                rationale="Random selection",
            ),
            gate_decision=gate_decision,
            future_plan=future_plan,
            stop_conditions=stop_conditions,
            citations=citations,
            parameters={},
        )
