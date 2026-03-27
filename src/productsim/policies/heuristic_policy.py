"""Heuristic policy: rule-based strategy with gate decisions and future planning."""

from __future__ import annotations

from random import Random

from productsim.schemas.evidence import Doc
from productsim.schemas.product import ProductHidden
from productsim.schemas.state import PlannedStep, StageGateDecision, State, StrategyAction
from productsim.policies.base import BasePolicy
from productsim.sim.action_registry import TEMPLATE_REGISTRY, ActionCategory


class HeuristicPolicy(BasePolicy):
    name = "heuristic"

    def select_action(
        self,
        state: State,
        docs: list[Doc],
        rng: Random,
        hidden: ProductHidden | None = None,
    ) -> StrategyAction:
        available = state.program_tree.candidate_next_templates
        churn = state.current_kpis.get("churn_rate", 0.0)
        stage = state.program_tree.current_stage

        # Select template
        template_id = self._select_template(state, available, churn, rng)

        # Build citations
        citations = self._make_citations_from_dashboard(docs)

        # Gate decision
        gate_decision = self._make_gate_decision(state, citations)

        # Future plan
        future_plan = self._make_future_plan(state, stage, rng)

        # Stop conditions
        stop_conditions = self._default_stop_conditions()

        return StrategyAction(
            action_id=self._make_action_id(),
            current_step=PlannedStep(
                template_id=template_id,
                rationale=self._rationale(template_id, state),
            ),
            gate_decision=gate_decision,
            future_plan=future_plan,
            stop_conditions=stop_conditions,
            citations=citations,
            parameters={},
        )

    def _select_template(
        self,
        state: State,
        available: list[str],
        churn: float,
        rng: Random,
    ) -> str:
        # Rule: if churn is high, prioritize retention
        if churn > 0.08:
            retention = [
                t for t in available
                if t in TEMPLATE_REGISTRY
                and TEMPLATE_REGISTRY[t].category == ActionCategory.RETENTION
            ]
            if retention:
                return rng.choice(retention)

        # Early stages: research and pilot
        stage = state.program_tree.current_stage
        if stage <= 1:
            early = [
                t for t in available
                if t in TEMPLATE_REGISTRY
                and TEMPLATE_REGISTRY[t].category in (ActionCategory.RESEARCH, ActionCategory.TESTING, ActionCategory.ANALYSIS)
                and t != "skip"
            ]
            if early:
                early.sort(key=lambda t: TEMPLATE_REGISTRY[t].cost)
                return early[0]

        # Mid stages: full tests and pricing
        if stage == 2:
            mid = [
                t for t in available
                if t in TEMPLATE_REGISTRY
                and TEMPLATE_REGISTRY[t].category in (ActionCategory.TESTING, ActionCategory.PRICING)
                and t != "skip"
            ]
            if mid:
                mid.sort(
                    key=lambda t: TEMPLATE_REGISTRY[t].conversion_effect - TEMPLATE_REGISTRY[t].risk * 0.5,
                    reverse=True,
                )
                return mid[0]

        # Late stages: rollout and expansion
        candidates = [
            t for t in available
            if t != "skip" and t in TEMPLATE_REGISTRY
        ]
        if candidates:
            candidates.sort(
                key=lambda t: TEMPLATE_REGISTRY[t].conversion_effect + TEMPLATE_REGISTRY[t].revenue_effect
                - TEMPLATE_REGISTRY[t].risk * 0.5,
                reverse=True,
            )
            return candidates[0]

        return "skip"

    def _make_gate_decision(
        self,
        state: State,
        citations: list,
    ) -> StageGateDecision | None:
        """Make gate decision based on KPI trends.

        No fixed conditions — heuristic uses simple thresholds on observable KPIs.
        Stage 0 is indication-independent: always "go" to enter first indication.
        """
        current_stage = state.program_tree.current_stage

        # Stage 0: always "go" to enter default indication
        if current_stage == 0:
            return StageGateDecision(
                gate_id="gate_stage_0",
                decision="go",
                rationale="Entering first indication from stage 0",
                citations=citations[:1] if citations else [],
                pivot_target_indication=state.brief.indication_names[0] if state.brief.indication_names else None,
            )

        if current_stage >= 4:
            return None

        conv = state.current_kpis.get("conversion_rate", 0.0)
        churn = state.current_kpis.get("churn_rate", 0.0)
        budget_frac = state.budget_remaining / max(state.brief.budget_limit, 1.0)

        # Go: conversion acceptable, churn manageable
        if conv > 0.05 and churn < 0.12:
            return StageGateDecision(
                gate_id=f"gate_stage_{current_stage}_to_{current_stage + 1}",
                decision="go",
                rationale=f"KPIs acceptable (conv={conv:.4f}, churn={churn:.4f})",
                citations=citations[:1] if citations else [],
            )

        # No-go: really bad KPIs and low budget
        if churn > 0.10 and conv < 0.03 and budget_frac < 0.3:
            return StageGateDecision(
                gate_id=f"gate_stage_{current_stage}_to_{current_stage + 1}",
                decision="no_go",
                rationale="Poor KPIs, terminating",
                citations=citations[:1] if citations else [],
            )

        # Pivot: try indication switch if available and outcomes are poor
        pivot_target_ind = None
        if state.brief.num_indications > 1:
            other_inds = [n for n in state.brief.indication_names if n != state.current_indication]
            if other_inds:
                # Pick least-explored alternative indication
                ind_stages = state.program_tree.indication_stages
                other_inds.sort(key=lambda n: ind_stages.get(n, 0))
                pivot_target_ind = other_inds[0]

        if pivot_target_ind:
            return StageGateDecision(
                gate_id=f"gate_stage_{current_stage}_to_{current_stage + 1}",
                decision="pivot",
                rationale=f"Pivoting to indication '{pivot_target_ind}' — current KPIs insufficient",
                citations=citations[:1] if citations else [],
                pivot_target_indication=pivot_target_ind,
                pivot_target_stage=max(1, current_stage - 1),
            )

        pivot_target = max(1, current_stage - 1)
        return StageGateDecision(
            gate_id=f"gate_stage_{current_stage}_to_{current_stage + 1}",
            decision="pivot",
            pivot_target_stage=pivot_target,
            rationale="KPIs not strong enough — pivoting",
            citations=citations[:1] if citations else [],
        )

    def _make_future_plan(
        self,
        state: State,
        current_stage: int,
        rng: Random,
    ) -> list[PlannedStep]:
        """Plan next 2 steps based on stage progression."""
        plan: list[PlannedStep] = []
        stage_progression = {
            0: ["pilot_ab_test", "feature_deep_dive"],
            1: ["full_ab_test", "pricing_experiment"],
            2: ["scaled_rollout", "retention_intervention"],
            3: ["market_expansion", "competitive_response"],
            4: ["compliance_audit", "infrastructure_upgrade"],
        }
        next_templates = stage_progression.get(current_stage, ["skip"])
        for tid in next_templates[:2]:
            if tid in TEMPLATE_REGISTRY:
                plan.append(PlannedStep(
                    template_id=tid,
                    rationale=f"Stage {current_stage} progression",
                    conditions=[f"stage >= {current_stage}"],
                ))
        return plan

    def _rationale(self, template_id: str, state: State) -> str:
        tmpl = TEMPLATE_REGISTRY.get(template_id)
        if not tmpl:
            return "Unknown template"
        stage = state.program_tree.current_stage
        return f"Stage {stage}: {tmpl.name} selected by heuristic rules"
